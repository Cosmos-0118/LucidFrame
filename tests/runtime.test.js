import assert from "node:assert/strict";
import path from "node:path";
import { describe, it } from "node:test";
import { InferenceSession, Tensor } from "onnxruntime-node";
import { defaultModelsDir } from "../src/engine/models.js";
import { SHIFT_TOLERANCE, probePattern, shiftDrift, windowSizes } from "../src/engine/runtime.js";

process.env.LUCIDFRAME_LOG_LEVEL = "error";

/** Nearest-neighbour "model": exactly shift-equivariant, like a correct convolutional upscaler. */
function nearest(chw, size, scale) {
  const S = size * scale;
  const out = new Float32Array(3 * S * S);
  for (let c = 0; c < 3; c++) {
    for (let y = 0; y < S; y++) {
      for (let x = 0; x < S; x++) out[c * S * S + y * S + x] = chw[c * size * size + Math.floor(y / scale) * size + Math.floor(x / scale)];
    }
  }
  return out;
}

describe("window sizes", () => {
  it("tries big GPU windows first, down to 128 px, and honours an out-of-memory cap", () => {
    assert.deepEqual(windowSizes("dml"), [512, 448, 384, 320, 256, 192, 128]);
    assert.deepEqual(windowSizes("dml", 384), [384, 320, 256, 192, 128]);
    assert.equal(windowSizes("cpu").length, 1);
  });
});

describe("GPU self-check (shift consistency)", () => {
  const size = 256;
  const scale = 2;

  it("passes a model whose output moves with its input", () => {
    const a = nearest(probePattern(size), size, scale);
    const b = nearest(probePattern(size, 16), size, scale);
    assert.ok(shiftDrift(a, b, size, scale) < 1e-6);
  });

  it("fails output with corrupted rows at a fixed place, like the DirectML driver bug", () => {
    const a = nearest(probePattern(size), size, scale);
    const b = nearest(probePattern(size, 16), size, scale);
    // two input rows (124-125 of 256, as observed) corrupted in the second run only
    const S = size * scale;
    for (let c = 0; c < 3; c++) {
      for (let y = 124 * scale; y < 126 * scale; y++) {
        for (let x = 0; x < S; x += 2) b[c * S * S + y * S + x] += 0.1;
      }
    }
    assert.ok(shiftDrift(a, b, size, scale) > SHIFT_TOLERANCE);
  });

  it("fails corrupted columns too", () => {
    const a = nearest(probePattern(size), size, scale);
    const b = nearest(probePattern(size, 16), size, scale);
    const S = size * scale;
    for (let c = 0; c < 3; c++) {
      for (let y = 0; y < S; y += 2) for (let x = 200; x < 204; x++) b[c * S * S + y * S + x] = 1 - b[c * S * S + y * S + x];
    }
    assert.ok(shiftDrift(a, b, size, scale) > SHIFT_TOLERANCE);
  });

  for (const [id, n] of [["photo", 4], ["anime", 4], ["dejpeg", 1], ["fast", 2]]) {
    it(`passes the real ${id} model on the CPU`, async () => {
      const s = await InferenceSession.create(path.join(defaultModelsDir(), `${id}.onnx`));
      for (const px of n === 2 ? [256, 512] : [256]) { // 512 px for the big models is covered by tools/bench calibration
        const run = async (d) => (await s.run({ [s.inputNames[0]]: new Tensor("float32", probePattern(px, d), [1, 3, px, px]) }))[s.outputNames[0]].data;
        const drift = shiftDrift(await run(0), await run(16), px, n);
        assert.ok(drift < SHIFT_TOLERANCE / 3, `${id} @${px}: spike ${drift.toFixed(4)}`);
      }
      await s.release();
    });
  }
});
