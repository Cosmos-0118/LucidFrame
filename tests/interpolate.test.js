import assert from "node:assert/strict";
import { after, before, describe, it } from "node:test";
import { MULTIPLE, SCENE_CUT, lumaDifference, packPair, unpack } from "../src/engine/interpolate.js";
import { Upscaler } from "../src/engine/upscaler.js";

process.env.LUCIDFRAME_LOG_LEVEL = "error";

/** Smooth diagonal stripes, shifted `dx` pixels to the right: real motion RIFE can follow. */
function stripes(width, height, dx) {
  const buf = Buffer.alloc(width * height * 3);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const v = 128 + 100 * Math.sin(((x - dx) + 0.5 * y) / 9);
      const i = (y * width + x) * 3;
      buf[i] = v;
      buf[i + 1] = 255 - v;
      buf[i + 2] = 128;
    }
  }
  return buf;
}

const mad = (a, b) => {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += Math.abs(a[i] - b[i]);
  return s / a.length;
};

describe("frame interpolation helpers", () => {
  it("packs two frames edge-padded to a multiple of 64 and unpacks back exactly", () => {
    const [w, h] = [70, 33];
    const a = stripes(w, h, 0);
    const b = stripes(w, h, 5);
    const { data, dims, pw, ph } = packPair(a, b, w, h);
    assert.deepEqual(dims, [1, 7, 64, 128]);
    assert.equal(pw % MULTIPLE + ph % MULTIPLE, 0);
    assert.deepEqual(unpack(data, w, h, pw, ph), a);
    assert.deepEqual(unpack(data.subarray(3 * pw * ph), w, h, pw, ph), b);
    assert.equal(data[6 * pw * ph], 0.5);
    // padding repeats the last row/column
    assert.equal(data[(ph - 1) * pw + (pw - 1)], data[(h - 1) * pw + (w - 1)]);
  });

  it("tells neighbouring frames from scene cuts", () => {
    const [w, h] = [96, 64];
    assert.equal(lumaDifference(stripes(w, h, 0), stripes(w, h, 0), w, h), 0);
    assert.ok(lumaDifference(stripes(w, h, 0), stripes(w, h, 3), w, h) < SCENE_CUT);
    const black = Buffer.alloc(w * h * 3);
    assert.ok(lumaDifference(stripes(w, h, 0), black, w, h) > SCENE_CUT);
  });
});

describe("RIFE (real model)", () => {
  let upscaler;
  let interp;
  before(async () => {
    upscaler = new Upscaler({ device: "cpu" });
    interp = await upscaler.interpolator();
  });
  after(() => upscaler.dispose());

  it("builds the frame halfway along the motion, not a cross-fade", async () => {
    assert.ok(interp, "interpolation model should load");
    const [w, h] = [128, 96];
    const a = stripes(w, h, 0);
    const b = stripes(w, h, 8);
    const truth = stripes(w, h, 4);
    const { data, cut } = await interp.mid(a, b, w, h);
    assert.equal(cut, false);
    assert.equal(data.length, w * h * 3);
    const blend = Buffer.from(a.map((v, i) => (v + b[i]) / 2));
    const err = mad(data, truth);
    assert.ok(err < 4, `mean error ${err.toFixed(2)} against the true middle frame`);
    assert.ok(err < mad(blend, truth) / 3, "should beat a cross-fade by far");
  });

  it("holds the previous frame across a scene cut", async () => {
    const [w, h] = [64, 64];
    const { data, cut } = await interp.mid(stripes(w, h, 0), Buffer.alloc(w * h * 3), w, h);
    assert.equal(cut, true);
    assert.equal(data, null);
  });
});
