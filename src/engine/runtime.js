// ONNX Runtime session management: picks the best execution provider that
// actually works on this machine and falls back (GPU → smaller tile → CPU)
// instead of failing the job.

import os from "node:os";
import { InferenceSession, Tensor, env } from "onnxruntime-node";
import { log } from "./log.js";
import { SelfCheckCache } from "./selfcheck-cache.js";

// A missing GPU provider is expected and handled (we fall back); don't let ORT print it as an error.
env.logLevel = "fatal";

export const PROVIDER_LABELS = {
  dml: "GPU (DirectML)",
  cuda: "NVIDIA GPU (CUDA)",
  coreml: "Apple GPU (CoreML)",
  cpu: "CPU",
};

/** Largest window edge on CPU. Per-pixel cost is flat with tile size; this bounds cancel latency and memory. */
export const CPU_MAX_TILE = 256;

/** Provider preference order for this platform. `LUCIDFRAME_DEVICE` (auto|cpu|dml|cuda|coreml) overrides. */
export function candidateProviders(preferred = process.env.LUCIDFRAME_DEVICE || "auto") {
  if (preferred !== "auto") {
    if (!(preferred in PROVIDER_LABELS)) throw new Error(`unknown device "${preferred}" (use auto, cpu, dml, cuda or coreml)`);
    return preferred === "cpu" ? ["cpu"] : [preferred, "cpu"];
  }
  if (process.platform === "win32") return ["dml", "cpu"];
  if (process.platform === "darwin") return ["coreml", "cpu"];
  if (process.platform === "linux" && process.arch === "x64") return ["cuda", "cpu"];
  return ["cpu"];
}

/**
 * Fixed window sizes to try on a provider, largest first. GPUs amortise call overhead with big windows; 192 and 128
 * are last resorts before the CPU (even at 128 px a GPU runs the 4x models ~5x faster than a CPU).
 *
 * Not every wrong result is caught by the self-check below: DirectML returned systematically wrong DySample output
 * (Photo, Anime) above 256 px windows, the same on every run and moving with the content, because a single
 * GridSample output over ~256 MB comes out wrong. tools/convert_models.py now exports DySample with one GridSample per
 * group, exact at every size; tests/gpu.test.js (LUCIDFRAME_TEST_GPU=1) compares every model with the CPU at every
 * size listed here.
 */
export function windowSizes(provider, maxSize = Infinity) {
  return (provider === "cpu" ? [CPU_MAX_TILE] : [512, 448, 384, 320, 256, 192, 128]).filter((s) => s <= maxSize);
}

/** Reopening a session at another window size costs about this much work (~0.5 s, in window pixels at ~5 us/px). */
const SWITCH_COST_PX = 100_000;

// GPU self-check. Some GPU drivers compile a model into a graph that returns wrong pixels at particular window sizes:
// DirectML on an AMD RX 9060 XT corrupted two bands of rows in every 256 px window of the Photo model (up to 0.2 off),
// while 512 px was exact. A wrong result looks like a valid one, so each GPU session proves itself before use. The
// check needs no CPU reference: a model made of convolutions moves its output with its input, so the probe is run
// on a pattern and on the same pattern shifted by SHIFT pixels, and the overlapping outputs must agree. They never
// agree exactly (large-kernel models drift by up to ~0.02 everywhere at 512 px), but a driver fault is local: a few
// rows or columns far worse than the rest. So the check measures the worst row or column mean above the median one:
// at most 0.005 for every shipped model on the CPU at 256-512 px, about 0.05 for one corrupted band.
const SHIFT = 16;
const SHIFT_BORDER = 32;
export const SHIFT_TOLERANCE = 0.02;

/** Deterministic planar-RGB test pattern (edges, gradients, texture) of size×size, sampled from (d, d) onwards. */
export function probePattern(size, d = 0) {
  const plane = size * size;
  const out = new Float32Array(3 * plane);
  for (let yy = 0; yy < size; yy++) {
    const y = yy + d;
    for (let xx = 0; xx < size; xx++) {
      const x = xx + d;
      const i = yy * size + xx;
      const check = (Math.floor(x / 13) + Math.floor(y / 17)) % 2 ? 0.05 : -0.05;
      out[i] = Math.min(1, Math.max(0, 0.5 + 0.25 * Math.sin(x / 7.3 + y / 11.1) + 0.15 * Math.sin((x * y) / 900) + check));
      out[i + plane] = 0.5 + 0.3 * Math.cos(x / 5.1 - y / 9.7);
      out[i + 2 * plane] = 0.5 + 0.3 * Math.sin((x + y) / 13);
    }
  }
  return out;
}

/**
 * How far the worst row or column stands out: its mean difference minus the median row's (or column's), between two
 * outputs whose inputs were shifted by `d` pixels diagonally, over the region both cover, away from the borders.
 * `a` comes from the unshifted pattern.
 */
export function shiftDrift(a, b, size, scale, d = SHIFT, border = SHIFT_BORDER) {
  const S = size * scale;
  const plane = S * S;
  const lo = border * scale;
  const hi = (size - d - border) * scale;
  const off = d * scale;
  const n = hi - lo;
  const rows = new Float64Array(n);
  const cols = new Float64Array(n);
  for (let c = 0; c < 3; c++) {
    for (let y = lo; y < hi; y++) {
      const rb = c * plane + y * S;
      const ra = c * plane + (y + off) * S + off;
      for (let x = lo; x < hi; x++) {
        const e = Math.abs(b[rb + x] - a[ra + x]);
        rows[y - lo] += e;
        cols[x - lo] += e;
      }
    }
  }
  const spike = (v) => {
    const sorted = Float64Array.from(v).sort();
    return (sorted[n - 1] - sorted[n >> 1]) / (3 * n);
  };
  return Math.max(spike(rows), spike(cols));
}

/** DirectML adapter index. ORT orders adapters high-performance first, so 0 is right for most machines. */
function dmlDeviceId() {
  const n = Number(process.env.LUCIDFRAME_DML_DEVICE ?? 0);
  return Number.isInteger(n) && n >= 0 ? n : 0;
}

function sessionOptions(provider, model, size) {
  const fixedShape = size == null; // model files with static shapes (face detector / restorer)
  const opts = {
    executionProviders: [provider === "dml" ? { name: "dml", deviceId: dmlDeviceId() } : provider],
    graphOptimizationLevel: "all",
    logSeverityLevel: 3,
  };
  if (provider === "cpu") {
    opts.intraOpNumThreads = Math.max(1, os.availableParallelism());
    // Dynamic shapes: the planner sizes tiles to the image, so no tile is wasted.
  } else if (!fixedShape) {
    // GPUs: fixed window ⇒ static shapes ⇒ better memory planning and kernel selection.
    opts.freeDimensionOverrides = { h: size, w: size, oh: size * model.scale, ow: size * model.scale };
  }
  if (provider === "dml") {
    // DirectML requirements.
    opts.enableMemPattern = false;
    opts.executionMode = "sequential";
  }
  return opts;
}

/** A loaded model bound to one provider (and, on GPUs, one window size). */
export class ModelSession {
  constructor(session, { provider, size, fixed, model }) {
    this.session = session;
    this.provider = provider;
    /** Largest window edge this session accepts. */
    this.maxSize = size;
    /** True when the graph only accepts exactly maxSize×maxSize windows. */
    this.fixed = fixed;
    this.model = model;
    this.inputName = session.inputNames[0];
    this.outputName = session.outputNames[0];
  }

  /** @param {Float32Array} chw planar RGB 3×h×w in [0,1] @returns {Promise<Float32Array>} 3×(h·n)×(w·n) */
  async infer(chw, w, h) {
    const input = new Tensor("float32", chw.length === 3 * w * h ? chw : chw.subarray(0, 3 * w * h), [1, 3, h, w]);
    const out = await this.session.run({ [this.inputName]: input });
    return out[this.outputName].data;
  }

  /** Run with explicit named inputs; returns every output as `{data, dims}` (used by the face detector). */
  async run(feeds) {
    const inputs = {};
    for (const [name, { data, dims }] of Object.entries(feeds)) inputs[name] = new Tensor("float32", data, dims);
    const out = await this.session.run(inputs);
    return Object.fromEntries(Object.entries(out).map(([k, t]) => [k, { data: t.data, dims: t.dims }]));
  }

  async release() {
    try {
      await this.session.release();
    } catch {
      /* already gone */
    }
  }
}

async function open(model, modelPath, provider, size, verdicts) {
  const t0 = performance.now();
  let session;
  try {
    session = await InferenceSession.create(modelPath, sessionOptions(provider, model, size));
  } catch (err) {
    // The provider itself can't start (missing driver/library): a smaller tile won't help.
    err.providerUnavailable = true;
    throw err;
  }
  const ms = new ModelSession(session, { provider, size, fixed: provider !== "cpu", model });
  if (provider !== "cpu") {
    // Prove the GPU path works end to end now, and returns the right pixels: a broken driver surfaces here, not
    // halfway through a job (or, worse, as quietly wrong output).
    // Skipped when this model already passed on this GPU, driver and window size (see selfcheck-cache.js): the two
    // probes cost two full inferences, and should the driver fail anyway, the job's own retry (smaller windows, then
    // the CPU) takes over.
    const key = verdicts?.key(model, provider, dmlDeviceId(), size);
    if (verdicts?.get(key) !== "ok") {
      try {
        const expected = 3 * (size * model.scale) ** 2;
        const a = await ms.infer(probePattern(size), size, size);
        if (a.length !== expected) throw new Error(`unexpected output size ${a.length} (expected ${expected})`);
        const b = await ms.infer(probePattern(size, SHIFT), size, size);
        const drift = shiftDrift(a, b, size, model.scale);
        if (!(drift <= SHIFT_TOLERANCE)) {
          verdicts?.set(key, "wrong");
          const err = new Error(`wrong output at ${size}px (self-check spike ${drift.toFixed(3)}; a GPU driver issue)`);
          err.wrongOutput = true;
          throw err;
        }
        verdicts?.set(key, "ok");
      } catch (err) {
        await ms.release();
        throw err;
      }
    }
  }
  log.info(`loaded ${model.id} on ${provider}${ms.fixed ? ` @${size}px` : ""} in ${(performance.now() - t0).toFixed(0)}ms`);
  return ms;
}

/**
 * Open the best working session for a model. Walks providers in order and, per
 * provider, window sizes from large to small. Providers that fail are remembered
 * so later loads skip them.
 */
/** Tiled models kept open at once (upscaler + cleanup stage). */
const MAX_RESIDENT = 2;

export class Runtime {
  #failed = new Set();
  #wrong = new Set(); // `${model}:${provider}:${size}` windows that failed the GPU self-check (not retried)
  #cache = new Map(); // model id → ModelSession, least recently used first (at most MAX_RESIDENT tiled models)
  #verdicts;

  /** @param {{device?:string, verdicts?:SelfCheckCache|null}} [opts] verdicts: null disables the self-check cache */
  constructor({ device, verdicts = new SelfCheckCache() } = {}) {
    this.device = device;
    this.#verdicts = verdicts;
  }

  get providers() {
    return candidateProviders(this.device).filter((p) => !this.#failed.has(p));
  }

  /** Name of the provider the next load will try first. */
  get preferredProvider() {
    return this.providers[0] ?? "cpu";
  }

  markFailed(provider) {
    if (provider !== "cpu") {
      log.warn(`disabling ${provider} for this session`);
      this.#failed.add(provider);
    }
    for (const [k, v] of this.#cache) {
      if (v.provider === provider) {
        this.#cache.delete(k);
        v.release();
      }
    }
  }

  /**
   * @param {object} model manifest entry
   * @param {string} modelPath absolute path to the .onnx
   * @param {{maxSize?:number, cost?:(size:number)=>number}} [opts] maxSize caps the window size (used after an
   *   out-of-memory retry); cost estimates the work of the coming job at a GPU window size, and the cheapest working
   *   size is used (fixed windows waste work on padding and overlap: a 1200x800 photo needs 24% less at 448 px than at 512)
   */
  async load(model, modelPath, { maxSize = Infinity, cost } = {}) {
    const cached = this.#cache.get(model.id);
    const usable = (provider, size) => !this.#wrong.has(`${model.id}:${provider}:${size}`) && this.#verdicts?.get(this.#verdicts.key(model, provider, dmlDeviceId(), size)) !== "wrong";
    const order = (provider) => {
      const sizes = windowSizes(provider, maxSize);
      return cost && provider !== "cpu" ? sizes.sort((a, b) => cost(a) - cost(b) || b - a) : sizes;
    };
    const worthKeeping = (s) => {
      if (!cost || s.provider === "cpu") return true;
      const best = order(s.provider).find((size) => usable(s.provider, size)) ?? s.maxSize;
      return cost(s.maxSize) - cost(best) <= SWITCH_COST_PX;
    };
    if (cached && cached.maxSize <= maxSize && !this.#failed.has(cached.provider) && worthKeeping(cached)) {
      this.#cache.delete(model.id); // now the most recently used
      this.#cache.set(model.id, cached);
      return cached;
    }
    if (cached) {
      this.#cache.delete(model.id);
      await cached.release();
    }
    // Keep the cleanup stage and the upscaler both resident: they alternate on every image, and reopening a GPU
    // session (compile + self-check) costs seconds. After an out-of-memory retry (a maxSize cap) free everything else.
    const keep = Number.isFinite(maxSize) ? 0 : MAX_RESIDENT - 1;
    const others = [...this.#cache].filter(([k]) => !k.startsWith("static:"));
    for (const [k, v] of others.slice(0, Math.max(0, others.length - keep))) {
      this.#cache.delete(k);
      await v.release();
    }

    const errors = [];
    for (const provider of this.providers) {
      let onlyWrongOutput = true; // the provider works, just not for this model: keep it for the others
      for (const size of order(provider)) {
        const key = `${model.id}:${provider}:${size}`;
        if (this.#wrong.has(key)) continue;
        if (provider !== "cpu" && this.#verdicts?.get(this.#verdicts.key(model, provider, dmlDeviceId(), size)) === "wrong") {
          log.info(`${model.id} on ${provider} @${size}px skipped: failed the GPU self-check before on this driver`);
          this.#wrong.add(key);
          continue;
        }
        try {
          const ms = await open(model, modelPath, provider, size, this.#verdicts);
          this.#cache.set(model.id, ms);
          return ms;
        } catch (err) {
          const reason = String(err.message).split("\n")[0];
          log.warn(`${model.id} on ${provider}${provider === "cpu" ? "" : ` @${size}px`} unavailable: ${reason}`);
          errors.push(`${provider}: ${reason}`);
          if (err.wrongOutput) {
            this.#wrong.add(key);
            continue;
          }
          onlyWrongOutput = false;
          if (err.providerUnavailable) break;
        }
      }
      if (provider !== "cpu" && !onlyWrongOutput) this.#failed.add(provider);
    }
    throw new Error(`could not load ${model.id} on any device:\n${errors.join("\n")}`);
  }

  /**
   * Open a model whose input shape is fixed in the file (face detector, face restorer). These are small
   * and used alongside the tiled upscalers, so they live in their own cache.
   * @param {{id:string}} model manifest entry
   * @param {string} modelPath
   * @param {number[]} probeDims input shape used to prove the device works, e.g. [1,3,512,512]
   * @param {{cpuOnly?:boolean}} [opts] tiny models run on CPU: a GPU round trip would cost more than it saves
   */
  async loadStatic(model, modelPath, probeDims, { cpuOnly = false } = {}) {
    const key = `static:${model.id}`;
    const cached = this.#cache.get(key);
    if (cached && !this.#failed.has(cached.provider)) return cached;

    const errors = [];
    for (const provider of cpuOnly ? ["cpu"] : this.providers) {
      const t0 = performance.now();
      try {
        const session = await InferenceSession.create(modelPath, sessionOptions(provider, model, null));
        const ms = new ModelSession(session, { provider, size: 0, fixed: true, model });
        if (provider !== "cpu") {
          try {
            await ms.run({ [ms.inputName]: { data: new Float32Array(probeDims.reduce((a, b) => a * b, 1)).fill(0.5), dims: probeDims } });
          } catch (err) {
            await ms.release();
            throw err;
          }
        }
        log.info(`loaded ${model.id} on ${provider} in ${(performance.now() - t0).toFixed(0)}ms`);
        this.#cache.set(key, ms);
        return ms;
      } catch (err) {
        const reason = String(err.message).split("\n")[0];
        log.warn(`${model.id} on ${provider} unavailable: ${reason}`);
        errors.push(`${provider}: ${reason}`);
        if (provider !== "cpu" && !cpuOnly) this.#failed.add(provider);
      }
    }
    throw new Error(`could not load ${model.id} on any device:\n${errors.join("\n")}`);
  }

  async dispose() {
    for (const [k, v] of this.#cache) {
      this.#cache.delete(k);
      await v.release();
    }
  }
}
