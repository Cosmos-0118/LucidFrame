// The Restore pipeline's "auto" cleanup decision for each image, exactly as the app makes it (blockiness and
// softness measured on the source, then cleanupStrength). bench_tweaks.py uses it to score the shipped Auto mode.
//
//   node tools/bench/auto_cleanup.mjs a.png ...   ->   {"a.png": {"strength": 0.62, "blockiness": 1.31, "edgeWidth": 7}, ...}

import sharp from "sharp";
import { measureBlockiness } from "../../src/engine/restore/blockiness.js";
import { cleanupStrength, CLEANUP_THRESHOLD, SOFT_EDGE_WIDTH } from "../../src/engine/restore/pipeline.js";
import { measureSoftness } from "../../src/engine/restore/softness.js";

const out = {};
for (const file of process.argv.slice(2)) {
  const { data, info } = await sharp(file).removeAlpha().raw().toBuffer({ resolveWithObject: true });
  const img = { data, width: info.width, height: info.height };
  const blockiness = measureBlockiness(img).score;
  const { edgeWidth } = measureSoftness(img);
  const triggered = blockiness >= CLEANUP_THRESHOLD || (edgeWidth != null && edgeWidth >= SOFT_EDGE_WIDTH);
  const strength = triggered ? cleanupStrength({ blockiness: Math.round(blockiness * 100) / 100, edgeWidth }, "auto") : 0;
  out[file] = { strength, blockiness, edgeWidth };
}
process.stdout.write(JSON.stringify(out));
