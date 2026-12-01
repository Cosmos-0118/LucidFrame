"""Tune the pipeline around an upscaler: what we add on top of the raw model, measured the same way as bench_upscalers.

    python tools/bench/bench_tweaks.py --n 15 --configs base tta2 tta8 dj50 dj100 ...
    python tools/bench/bench_tweaks.py --summary

Each config is a recipe of steps applied to the low-resolution input (see RECIPES). Results go to
.bench/sr/tweaks/rows.jsonl (resumable) and a summary table with paired win rates against the first config.

Tweaks measured:
  ttaN       self-ensemble: average the model over N flips/rotations of the input (N = 2 or 8)
  djS        JPEG/blur cleanup (the 1x dejpeg model) before upscaling, blended in at S percent
  auto       the app's Auto cleanup: strength per image from the real JS measures (tools/bench/auto_cleanup.mjs)
  mixA       pixel blend: A percent of the GAN model + the rest from its fidelity twin
  netA       network interpolation: the twin's weights blended at A percent GAN (one model, no extra cost)
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper
from PIL import Image

from bench_upscalers import MODELS, ROOT, SR, Metrics, W, crops, degrade, pick_session, ram_guard, run_tiled

OUT = SR / "tweaks"


def net_interp(gan: str, fid: str, alpha: float) -> str:
    """ONNX whose float weights are alpha*gan + (1-alpha)*fid (graphs must be identical). Returns its file name."""
    name = f"{Path(gan).stem}__net{int(alpha * 100)}.onnx"
    out = W / name
    if out.exists():
        return name
    a, b = onnx.load(str(W / gan)), onnx.load(str(W / fid))
    fb = {t.name: t for t in b.graph.initializer}
    assert [n.op_type for n in a.graph.node] == [n.op_type for n in b.graph.node], "different graphs"
    for t in a.graph.initializer:
        x, y = numpy_helper.to_array(t), numpy_helper.to_array(fb[t.name])
        if x.dtype.kind == "f" and x.shape == y.shape:
            t.CopyFrom(numpy_helper.from_array((alpha * x + (1 - alpha) * y).astype(x.dtype), t.name))
    onnx.save(a, str(out))
    return name


class Runner:
    def __init__(self, provider: str):
        self.provider = provider
        self.cache = {}

    def model(self, file: str, scale: int):
        if file not in self.cache:
            self.cache[file] = pick_session(file, scale, self.provider)
        return self.cache[file]

    def up(self, file: str, scale: int, lr: np.ndarray, tta: int = 1) -> np.ndarray:
        sess, tile = self.model(file, scale)
        outs = []
        for k in range(tta):
            x = np.rot90(lr, k % 4) if tta == 8 else lr
            if (tta == 2 and k == 1) or (tta == 8 and k >= 4):
                x = x[:, ::-1]
            y, _ = run_tiled(sess, np.ascontiguousarray(x), scale, tile)
            if (tta == 2 and k == 1) or (tta == 8 and k >= 4):
                y = y[:, ::-1]
            outs.append(np.rot90(y, -(k % 4)) if tta == 8 else y)
        return np.mean(outs, 0)

    def clean(self, lr: np.ndarray, strength: float) -> np.ndarray:
        if strength <= 0:
            return lr
        c = self.up("dejpeg.onnx", 1, lr)
        return lr + strength * (c - lr)


def recipe(spec: str, model: str, twin: str | None):
    """`spec` like "base", "tta2", "dj50", "auto+tta2", "mix70", "net70", "net70+dj50"."""
    parts = spec.split("+")
    auto = "auto" in parts
    fixed = next((int(p[2:]) / 100 for p in parts if p.startswith("dj")), 0.0)
    tta = next((int(p[3:]) for p in parts if p.startswith("tta")), 1)
    mix = next((int(p[3:]) / 100 for p in parts if p.startswith("mix")), None)
    net = next((int(p[3:]) / 100 for p in parts if p.startswith("net")), None)
    file, scale, _ = MODELS[model]

    def run(r: Runner, lr: np.ndarray, auto_strength: float) -> np.ndarray:
        x = r.clean(lr, auto_strength if auto else fixed)
        if net is not None:
            return r.up(net_interp(file, MODELS[twin][0], net), scale, x, tta)
        y = r.up(file, scale, x, tta)
        if mix is not None:
            y = mix * y + (1 - mix) * r.up(MODELS[twin][0], scale, x, tta)
        return y

    return run, scale


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="photo (shipped)")
    ap.add_argument("--twin", help="fidelity twin of --model for mix/net recipes")
    ap.add_argument("--configs", nargs="*", default=["base"])
    ap.add_argument("--n", type=int, default=15)
    ap.add_argument("--provider", choices=["dml", "cpu"], default="dml")
    ap.add_argument("--summary", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rows_path = OUT / "rows.jsonl"
    if not args.summary:
        done = {(r["config"], r["image"], r["regime"]) for r in map(json.loads, rows_path.read_text().splitlines())} if rows_path.exists() else set()
        data = crops(args.n)
        strengths = auto_strengths(data, MODELS[args.model][1])
        metrics = Metrics()
        runner = Runner(args.provider)
        with rows_path.open("a") as fh:
            for spec in args.configs:
                name = f"{args.model} :: {spec}"
                run, scale = recipe(spec, args.model, args.twin)
                for i, (stem, gt) in enumerate(data):
                    g = np.asarray(gt, np.float32) / 255
                    for regime in ("clean", "web", "rough"):
                        if (name, stem, regime) in done:
                            continue
                        ram_guard(f"{name} {stem}")
                        lr = np.asarray(degrade(gt, scale, regime, seed=i), np.float32) / 255
                        m = strengths[(stem, regime)]
                        sr = np.clip(run(runner, lr, m["strength"]), 0, 1)
                        fh.write(json.dumps({"config": name, "image": stem, "regime": regime, "auto": m, **metrics(sr, g, border=scale)}) + "\n")
                        fh.flush()
                        if i < 3:
                            d = OUT / "img" / regime
                            d.mkdir(parents=True, exist_ok=True)
                            Image.fromarray((sr * 255 + 0.5).astype(np.uint8)).save(d / f"{stem}__{name.replace(' :: ', '__').replace(' ', '_')}.png")
                print(f"done {name}", flush=True)
    summarize(rows_path)


def auto_strengths(data, scale: int) -> dict:
    """(image, regime) -> {strength, blockiness, edgeWidth}: what the app's Auto mode measures and picks for that input."""
    d = OUT / "lr"
    d.mkdir(parents=True, exist_ok=True)
    files = {}
    for i, (stem, gt) in enumerate(data):
        for regime in ("clean", "web", "rough"):
            f = d / f"{stem}__{regime}__x{scale}.png"
            if not f.exists():
                degrade(gt, scale, regime, seed=i).save(f)
            files[(stem, regime)] = str(f)
    node = shutil.which("node") or str(Path.home() / "scoop/apps/nodejs-lts/current/node.exe")
    res = {}
    items = list(files.items())
    for k in range(0, len(items), 40):  # keep the command line short
        chunk = items[k:k + 40]
        out = subprocess.run([node, str(ROOT / "tools/bench/auto_cleanup.mjs"), *[f for _, f in chunk]],
                             cwd=ROOT, capture_output=True, text=True, check=True).stdout
        js = json.loads(out)
        res.update({key: js[f] for key, f in chunk})
    for regime in ("clean", "web", "rough"):
        v = [m["strength"] for (_, r), m in res.items() if r == regime]
        print(f"auto cleanup on {regime}: applied to {np.mean([s > 0 for s in v]):.0%}, mean strength {np.mean(v):.2f}")
    return res


def summarize(rows_path: Path):
    rows = [json.loads(l) for l in rows_path.read_text().splitlines()]
    configs = list(dict.fromkeys(r["config"] for r in rows))
    lines = []
    for regime in ("clean", "web", "rough", "all"):
        sel = [r for r in rows if regime == "all" or r["regime"] == regime]
        base = {(r["image"], r["regime"]): r for r in sel if r["config"] == configs[0]}
        lines.append(f"\n### {regime} (wins vs `{configs[0]}`)\n\n| Config | n | PSNR-Y | SSIM-Y | LPIPS | DISTS | LPIPS / DISTS wins |\n| --- | --- | --- | --- | --- | --- | --- |")
        for c in configs:
            rs = [r for r in sel if r["config"] == c and (r["image"], r["regime"]) in base]
            if not rs:
                continue
            m = {k: np.mean([r[k] for r in rs]) for k in ("psnr", "ssim", "lpips", "dists")}
            win = "—" if c == configs[0] else f"{np.mean([r['lpips'] < base[(r['image'], r['regime'])]['lpips'] for r in rs]):.0%} / {np.mean([r['dists'] < base[(r['image'], r['regime'])]['dists'] for r in rs]):.0%}"
            lines.append(f"| {c} | {len(rs)} | {m['psnr']:.2f} | {m['ssim']:.4f} | {m['lpips']:.4f} | {m['dists']:.4f} | {win} |")
    text = "\n".join(lines)
    (rows_path.parent / "summary.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
