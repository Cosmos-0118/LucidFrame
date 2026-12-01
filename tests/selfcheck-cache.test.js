import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { describe, it } from "node:test";
import { SelfCheckCache, gpuDriverId } from "../src/engine/selfcheck-cache.js";

const tmp = () => fs.mkdtempSync(path.join(os.tmpdir(), "lf-selfcheck-"));
const model = { id: "photo", sha256: "a".repeat(64) };

describe("GPU self-check cache", () => {
  it("remembers verdicts across instances, per model, provider, adapter and window size", (t) => {
    if (!gpuDriverId()) return t.skip("display drivers cannot be identified here");
    const dir = tmp();
    const a = new SelfCheckCache(dir);
    a.set(a.key(model, "dml", 0, 512), "ok");
    a.set(a.key(model, "dml", 0, 384), "wrong");
    const b = new SelfCheckCache(dir);
    assert.equal(b.get(b.key(model, "dml", 0, 512)), "ok");
    assert.equal(b.get(b.key(model, "dml", 0, 384)), "wrong");
    assert.equal(b.get(b.key(model, "dml", 1, 512)), undefined, "another adapter");
    assert.equal(b.get(b.key({ ...model, sha256: "b".repeat(64) }, "dml", 0, 512)), undefined, "another model file");
  });

  it("never caches without a model hash, and survives a corrupt file", () => {
    const dir = tmp();
    const c = new SelfCheckCache(dir);
    assert.equal(c.key({ id: "x" }, "dml", 0, 512), null);
    c.set(null, "ok");
    assert.equal(c.get(null), undefined);
    fs.writeFileSync(path.join(dir, "gpu-selfcheck.json"), "{not json");
    assert.equal(new SelfCheckCache(dir).get("anything"), undefined);
  });
});
