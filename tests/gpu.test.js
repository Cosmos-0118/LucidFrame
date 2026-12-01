// Opt-in (LUCIDFRAME_TEST_GPU=1, Windows with a DirectML GPU): every shipped tiled model, at every window size the
// runtime may use on the GPU, must match the CPU on a real photo. This is what found that DirectML got the DySample
// models (Photo, Anime) wrong above 256 px windows (see windowSizes in src/engine/runtime.js), an error the
// load-time self-check cannot see. Slow (a CPU reference per size), so it is not part of the default run.

import assert from "node:assert/strict";
import path from "node:path";
import { describe, it } from "node:test";
import { InferenceSession, Tensor } from "onnxruntime-node";
import sharp from "sharp";
import { ModelRegistry, defaultModelsDir } from "../src/engine/models.js";
import { windowSizes } from "../src/engine/runtime.js";

const enabled = process.env.LUCIDFRAME_TEST_GPU === "1" && process.platform === "win32";
const fixture = path.join(import.meta.dirname, "fixtures", "portrait.jpg");
/** Mean absolute difference allowed between GPU and CPU (0..1 scale): float noise is ~1e-5, the DySample fault 0.01+. */
const TOLERANCE = 0.002;

async function crop(size) {
  const { data } = await sharp(fixture).resize(size, size, { fit: "cover" }).removeAlpha().raw().toBuffer({ resolveWithObject: true });
  const out = new Float32Array(3 * size * size);
  for (let i = 0; i < size * size; i++) for (let c = 0; c < 3; c++) out[c * size * size + i] = data[i * 3 + c] / 255;
  return out;
}

const infer = async (s, x, size) => (await s.run({ [s.inputNames[0]]: new Tensor("float32", x, [1, 3, size, size]) }))[s.outputNames[0]].data;

describe("GPU output matches the CPU at every window size the runtime uses", { skip: !enabled && "set LUCIDFRAME_TEST_GPU=1 (Windows, DirectML)" }, () => {
  const registry = enabled ? new ModelRegistry(defaultModelsDir()) : null;
  const entries = enabled ? [...registry.models, ...registry.tools.filter((t) => t.id === "dejpeg")] : [];
  for (const model of entries) {
    it(`${model.id} (${windowSizes("dml").join(", ")} px)`, async () => {
      const file = path.join(defaultModelsDir(), model.file);
      const cpu = await InferenceSession.create(file);
      for (const size of windowSizes("dml")) {
        // the runtime's GPU session options (src/engine/runtime.js sessionOptions)
        const gpu = await InferenceSession.create(file, {
          executionProviders: [{ name: "dml", deviceId: Number(process.env.LUCIDFRAME_DML_DEVICE ?? 0) }],
          graphOptimizationLevel: "all",
          logSeverityLevel: 3,
          enableMemPattern: false,
          executionMode: "sequential",
          freeDimensionOverrides: { h: size, w: size, oh: size * model.scale, ow: size * model.scale },
        });
        const x = await crop(size);
        const ref = await infer(cpu, x, size);
        for (let run = 0; run < 2; run++) {
          const got = await infer(gpu, x, size);
          let sum = 0;
          for (let i = 0; i < ref.length; i++) sum += Math.abs(got[i] - ref[i]);
          const mad = sum / ref.length;
          assert.ok(mad < TOLERANCE, `${model.id} @${size}px run ${run + 1}: mean |gpu - cpu| ${mad.toFixed(4)}`);
        }
        await gpu.release();
      }
      await cpu.release();
    });
  }
});
