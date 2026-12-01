// Frame interpolation for "smooth" video: RIFE builds the frame halfway between two source frames.
//
// It replaced ffmpeg's minterpolate (motion-compensated block matching). On the Middlebury interpolation set
// (tools/bench/bench_interp.py) RIFE v4.26 had the lower perceptual error on 20 of 20 cases, at both normal and
// doubled motion (LPIPS 0.025 vs 0.064), and no block artefacts on moving edges.

/** RIFE's pyramid needs frame sides that are multiples of this; frames are padded by repeating their edge. */
export const MULTIPLE = 64;

/**
 * Mean absolute luma difference (0..1) between two frames, sampled on a coarse grid. Real neighbouring frames,
 * even at twice the usual motion, stay below 0.09; unrelated pictures sit above 0.12 (see bench_interp.py).
 */
export const SCENE_CUT = 0.11;

export function lumaDifference(a, b, width, height, step = 4) {
  let sum = 0;
  let n = 0;
  for (let y = 0; y < height; y += step) {
    for (let x = 0; x < width; x += step) {
      const i = (y * width + x) * 3;
      const la = 0.299 * a[i] + 0.587 * a[i + 1] + 0.114 * a[i + 2];
      const lb = 0.299 * b[i] + 0.587 * b[i + 1] + 0.114 * b[i + 2];
      sum += Math.abs(la - lb);
      n++;
    }
  }
  return n ? sum / n / 255 : 0;
}

/** Model input: frame a, frame b (planar RGB in [0,1], edge-padded to pw×ph) and the timestep plane. */
export function packPair(a, b, width, height, t = 0.5) {
  const pw = Math.ceil(width / MULTIPLE) * MULTIPLE;
  const ph = Math.ceil(height / MULTIPLE) * MULTIPLE;
  const plane = pw * ph;
  const data = new Float32Array(7 * plane);
  for (const [frame, base] of [[a, 0], [b, 3 * plane]]) {
    for (let y = 0; y < ph; y++) {
      const row = Math.min(y, height - 1) * width;
      for (let x = 0; x < pw; x++) {
        const i = (row + Math.min(x, width - 1)) * 3;
        const o = base + y * pw + x;
        data[o] = frame[i] / 255;
        data[o + plane] = frame[i + 1] / 255;
        data[o + 2 * plane] = frame[i + 2] / 255;
      }
    }
  }
  data.fill(t, 6 * plane);
  return { data, dims: [1, 7, ph, pw], pw, ph };
}

/** Planar float output (3×ph×pw) → interleaved 8-bit RGB of the original size. */
export function unpack(out, width, height, pw, ph) {
  const plane = pw * ph;
  const rgb = Buffer.allocUnsafe(width * height * 3);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const s = y * pw + x;
      const d = (y * width + x) * 3;
      for (let c = 0; c < 3; c++) {
        const v = out[s + c * plane] * 255 + 0.5;
        rgb[d + c] = v <= 0 ? 0 : v >= 255 ? 255 : v;
      }
    }
  }
  return rgb;
}

/**
 * The frame halfway between `a` and `b` (interleaved 8-bit RGB, same size). Across a scene cut there is no motion to
 * follow, so `{data: null, cut: true}` tells the caller to repeat the earlier frame instead of inventing a cross-fade.
 * @param {{run:(feeds:object)=>Promise<object>, inputName:string, outputName:string}} session RIFE (7-channel input)
 * @returns {Promise<{data:Buffer|null, cut:boolean}>}
 */
export async function midFrame(session, a, b, width, height) {
  if (lumaDifference(a, b, width, height) > SCENE_CUT) return { data: null, cut: true };
  const { data, dims, pw, ph } = packPair(a, b, width, height);
  const out = await session.run({ [session.inputName]: { data, dims } });
  return { data: unpack(out[session.outputName].data, width, height, pw, ph), cut: false };
}
