// High-level upscaling of an in-memory RGB image: model selection, tiled
// inference, multi-pass for scales the model doesn't hit natively, exact
// final resize, and automatic recovery when a GPU runs out of memory.

import sharp from "sharp";
import { log } from "./log.js";
import { ModelRegistry } from "./models.js";
import { PROVIDER_LABELS, Runtime } from "./runtime.js";
import { planAxis, upscaleTiled } from "./tiling.js";
import { CROP, DETECT_SIZE, detectFaces, isPlausibleRestoration, restoreFaces } from "./restore/faces.js";
import { MULTIPLE, midFrame } from "./interpolate.js";

/** Largest image we will produce (matches sharp/libvips' own ceiling, 16383²). */
export const MAX_OUTPUT_PIXELS = 268_000_000;

// Context margin and blend overlap, in input pixels (see tests/tiling.test.js for the evidence behind these).
const MARGIN = 12;
const OVERLAP = 16;
/** Fixed cost of one model call, in window pixels (~10 ms of a GPU that does a 256 px window in ~320 ms). */
const CALL_COST_PX = 2000;

/** Work of tiling a width x height image with fixed size x size windows: pixels the model runs on, plus per call. */
export function tilingCost(width, height, size) {
  const calls = planAxis(width, size, MARGIN, OVERLAP, { fixed: true }).tiles.length * planAxis(height, size, MARGIN, OVERLAP, { fixed: true }).tiles.length;
  return calls * (size * size + CALL_COST_PX);
}

export const SCALES = [2, 3, 4];

/** Number of model passes needed to reach at least `scale` from native scale `n`, and the scale they reach. */
export function planPasses(n, scale) {
  let reached = n;
  let passes = 1;
  while (reached < scale) {
    reached *= n;
    passes++;
  }
  return { passes, reached };
}

export class UpscaleError extends Error {
  constructor(message, code = "upscale_failed") {
    super(message);
    this.name = "UpscaleError";
    this.code = code;
  }
}

export class Upscaler {
  /**
   * @param {{modelsDir?:string, device?:string}} [opts]
   */
  constructor({ modelsDir, device } = {}) {
    this.registry = new ModelRegistry(modelsDir);
    this.runtime = new Runtime({ device });
    this.lastDevice = null;
  }

  listModels() {
    return this.registry.list();
  }

  /** Human-readable description of what will run (or last ran) the models. */
  deviceInfo() {
    const provider = this.lastDevice ?? this.runtime.preferredProvider;
    return { provider, label: PROVIDER_LABELS[provider] ?? provider, verified: this.lastDevice != null };
  }

  /** Check a request fits in memory before spending minutes on it. */
  static assertFits(width, height, scale, nativeScale) {
    const { reached } = planPasses(nativeScale, scale);
    const worst = width * height * reached * reached;
    if (worst > MAX_OUTPUT_PIXELS) {
      const mp = (n) => (n / 1e6).toFixed(0);
      throw new UpscaleError(
        `${width}×${height} at ${scale}× needs a ${mp(worst)} megapixel working image; the limit is ${mp(MAX_OUTPUT_PIXELS)} MP. Choose a smaller scale.`,
        "too_large",
      );
    }
  }

  /**
   * @param {{data:Buffer, width:number, height:number}} img interleaved 8-bit RGB
   * @param {object} opts
   * @param {string} opts.model model id
   * @param {number} opts.scale 2 | 3 | 4
   * @param {AbortSignal} [opts.signal]
   * @param {(p:{fraction:number, message?:string})=>void} [opts.onProgress]
   * @returns {Promise<{data:Buffer, width:number, height:number}>}
   */
  async upscaleRGB(img, { model: modelId, scale, signal, onProgress }) {
    if (!SCALES.includes(scale)) throw new UpscaleError(`scale must be one of ${SCALES.join(", ")}`, "bad_scale");
    const { model, file } = await this.registry.resolve(modelId);
    Upscaler.assertFits(img.width, img.height, scale, model.scale);

    const { passes } = planPasses(model.scale, scale);
    // Weight passes by the pixels they process so overall progress is linear in work.
    const weights = Array.from({ length: passes }, (_, k) => (img.width * img.height) * (model.scale ** (2 * k)));
    const totalWeight = weights.reduce((a, b) => a + b, 0);

    let current = img;
    let doneWeight = 0;
    for (let k = 0; k < passes; k++) {
      current = await this.#pass(current, model, file, {
        signal,
        onTile: (done, total) =>
          onProgress?.({ fraction: (doneWeight + weights[k] * (total ? done / total : 1)) / totalWeight }),
        onRetry: (message) => onProgress?.({ fraction: doneWeight / totalWeight, message }),
      });
      doneWeight += weights[k];
    }

    const targetW = img.width * scale;
    const targetH = img.height * scale;
    if (current.width !== targetW || current.height !== targetH) {
      signal?.throwIfAborted();
      current = await resizeRGB(current, targetW, targetH);
    }
    onProgress?.({ fraction: 1 });
    return current;
  }

  /**
   * JPEG cleanup: one pass of the 1× restoration model. Same size in, same size out.
   * @param {{data:Buffer, width:number, height:number}} img
   * @param {{signal?:AbortSignal, onProgress?:(p:{fraction:number,message?:string})=>void}} [opts]
   */
  async cleanRGB(img, { signal, onProgress } = {}) {
    const { model, file } = await this.registry.resolveTool("dejpeg");
    const out = await this.#pass(img, model, file, {
      signal,
      onTile: (done, total) => onProgress?.({ fraction: total ? done / total : 1 }),
      onRetry: (message) => onProgress?.({ fraction: 0, message }),
    });
    onProgress?.({ fraction: 1 });
    return out;
  }

  /** Faces in an image, with five landmarks each (see restore/faces.js). Runs on CPU: the detector is tiny. */
  async findFaces(img, { signal } = {}) {
    const { model, file } = await this.registry.resolveTool("face-detect");
    const session = await this.runtime.loadStatic(model, file, [1, 3, DETECT_SIZE, DETECT_SIZE], { cpuOnly: true });
    return detectFaces(session, img, { signal });
  }

  /**
   * The face-parsing model as `{mask(chw)}`: a 0/1 map (512×512) of the skin, brows, eyes, ears, nose and lips in an
   * aligned crop. Optional: without it (file missing, will not load) faces are blended through an ellipse instead.
   */
  async #faceParser() {
    try {
      const { model, file } = await this.registry.resolveTool("face-parse");
      const session = await this.runtime.loadStatic(model, file, [1, 3, CROP, CROP], { cpuOnly: true });
      return {
        mask: async (chw) => {
          const out = await session.run({ [session.inputName]: { data: chw, dims: [1, 3, CROP, CROP] } });
          return out[session.outputName].data;
        },
      };
    } catch (err) {
      log.warn(`face parsing unavailable, blending faces through an ellipse: ${String(err.message).split("\n")[0]}`);
      return null;
    }
  }

  /**
   * Frame interpolation for smooth video: `{mid(a, b, w, h)}` returns the frame halfway between two RGB frames (see
   * interpolate.js). Null when the RIFE model is missing or will not load, so video can fall back to ffmpeg's filter.
   */
  async interpolator() {
    try {
      const { model, file } = await this.registry.resolveTool("interpolate");
      const session = await this.runtime.loadStatic(model, file, [1, 7, MULTIPLE, MULTIPLE]);
      return { provider: session.provider, mid: (a, b, w, h) => midFrame(session, a, b, w, h) };
    } catch (err) {
      log.warn(`frame interpolation model unavailable: ${String(err.message).split("\n")[0]}`);
      return null;
    }
  }

  /**
   * Redraw the given faces of an upscaled image in place; returns how many were restored. With `source` (the picture
   * before upscaling) and faces that carry `srcKps`, the restorer works from the original pixels (see faces.js).
   */
  async restoreFaces(img, faces, { strength, source, signal, onFace } = {}) {
    const { model, file } = await this.registry.resolveTool("face-restore");
    const parser = await this.#faceParser();
    for (let attempt = 0; ; attempt++) {
      const session = await this.runtime.loadStatic(model, file, [1, 3, CROP, CROP]);
      this.lastDevice = session.provider;
      // A GPU can return garbage without raising an error; check, and redo the faces on the CPU if it did.
      const checked = {
        infer: async (chw, w, h) => {
          const out = await session.infer(chw, w, h);
          if (session.provider !== "cpu" && !isPlausibleRestoration(chw, out)) throw new Error(`${session.provider} returned an implausible face`);
          return out;
        },
      };
      try {
        return await restoreFaces(img, faces, checked, { strength, source, parser, signal, onFace });
      } catch (err) {
        if (signal?.aborted || err?.name === "AbortError" || session.provider === "cpu" || attempt >= 1) throw err;
        log.warn(`face restoration failed on ${session.provider}: ${err.message}`);
        this.runtime.markFailed(session.provider);
      }
    }
  }

  async #pass(img, model, file, { signal, onTile, onRetry }) {
    let maxSize = Infinity;
    for (let attempt = 0; ; attempt++) {
      const session = await this.runtime.load(model, file, { maxSize, cost: (size) => tilingCost(img.width, img.height, size) });
      this.lastDevice = session.provider;
      try {
        return await upscaleTiled(img, {
          maxSize: session.maxSize,
          fixed: session.fixed,
          scale: model.scale,
          margin: MARGIN,
          overlap: OVERLAP,
          infer: (chw, w, h) => session.infer(chw, w, h),
          onTile,
          signal,
        });
      } catch (err) {
        if (signal?.aborted || err?.name === "AbortError") throw err;
        if (session.provider === "cpu" || attempt >= 3) {
          throw new UpscaleError(`inference failed on ${PROVIDER_LABELS[session.provider]}: ${err.message}`);
        }
        log.warn(`inference failed on ${session.provider} @${session.maxSize}px: ${err.message}`);
        if (session.maxSize > 256) {
          maxSize = 256;
          onRetry?.("Graphics memory ran short — retrying with smaller tiles…");
        } else {
          this.runtime.markFailed(session.provider);
          maxSize = Infinity;
          onRetry?.("GPU failed — continuing on CPU…");
        }
      }
    }
  }

  async dispose() {
    await this.runtime.dispose();
  }
}

/** Lanczos resize of an interleaved RGB buffer. */
export async function resizeRGB(img, width, height) {
  const { data, info } = await sharp(img.data, {
    raw: { width: img.width, height: img.height, channels: 3 },
    limitInputPixels: false,
  })
    .resize(width, height, { kernel: "lanczos3", fastShrinkOnLoad: false })
    .raw()
    .toBuffer({ resolveWithObject: true });
  return { data, width: info.width, height: info.height };
}
