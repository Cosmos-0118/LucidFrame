"""Before/after figures for the README, from real output, at typical (median) improvement rather than the best cases.

    python tools/bench/make_compare_figures.py upscale --node <node.exe>   # docs/upscale-compare.jpg
    python tools/bench/make_compare_figures.py interp                      # docs/interp-compare.jpg

upscale: the benchmark's low-resolution inputs (bench_tweaks.py, .bench/sr/tweaks/lr) are upscaled 4x by the app's
CLI with default options twice: with the previous Photo model (a models folder holding the old manifest and
photo.onnx, via LUCIDFRAME_MODELS) and with the current one. One image per degradation, the one at the median LPIPS
gain between the two in bench_tweaks.py's rows. The crop is the most detailed part of the original (chosen from the
original alone, not from either result).

interp: Middlebury pairs two frames apart (bench_interp.py's 2x-motion regime), middle frame by ffmpeg minterpolate
(the previous Smooth motion) and by the shipped RIFE model. Rows at the 50th and 75th percentile of LPIPS gain; the
crop is where the two input frames differ most (where the motion is).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
SR = ROOT / ".bench" / "sr"
BEFORE_MODELS = ROOT / ".bench" / "models-before"
REGIME_LABEL = {"clean": "clean", "web": "web JPEG (q75)", "rough": "blur + noise + JPEG (q55)"}


def label_sheet(labels: list[str], tile: int, strips: list[np.ndarray]) -> np.ndarray:
    head = np.full((34, tile * len(labels), 3), 255, np.uint8)
    for i, text in enumerate(labels):
        cv2.putText(head, text, (i * tile + 10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (30, 30, 30), 1, cv2.LINE_AA)
    return np.concatenate([head] + strips, axis=0)


def tag(img: np.ndarray, text: str) -> np.ndarray:
    img = img.copy()
    (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
    cv2.rectangle(img, (0, img.shape[0] - h - 12), (w + 12, img.shape[0]), (255, 255, 255), -1)
    cv2.putText(img, text, (6, img.shape[0] - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (30, 30, 30), 1, cv2.LINE_AA)
    return img


def read_rgb(p: Path) -> np.ndarray:
    return np.ascontiguousarray(cv2.imread(str(p), cv2.IMREAD_COLOR)[:, :, ::-1])


def save(sheet: np.ndarray, out: Path):
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), sheet[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])
    print("wrote", out, sheet.shape)


# ───────────────────────────── upscale ─────────────────────────────

def before_models():
    """A models folder that is the current one with Photo swapped back to the previous model and manifest."""
    old = SR / "weights" / "photo.onnx"  # kept by the benchmark: 4xNomosWebPhoto_RealPLKSR
    BEFORE_MODELS.mkdir(parents=True, exist_ok=True)
    manifest = subprocess.run(["git", "show", "HEAD:models/manifest.json"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    (BEFORE_MODELS / "manifest.json").write_text(manifest, newline="\n")
    for f in json.loads(manifest)["models"] + json.loads(manifest)["tools"]:
        dst = BEFORE_MODELS / f["file"]
        if not dst.exists():
            shutil.copyfile(old if f["id"] == "photo" else ROOT / "models" / f["file"], dst)


def cli(node: str, src: Path, out_dir: Path, models: Path | None) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "LUCIDFRAME_LOG_LEVEL": "error"}
    if models:
        env["LUCIDFRAME_MODELS"] = str(models)
    cmd = [node, str(ROOT / "bin" / "lucidframe.js"), str(src), "-m", "photo", "-s", "4", "--format", "png", "--out-dir", str(out_dir)]
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, env=env)
    if r.returncode:
        raise SystemExit(f"{' '.join(cmd)}\n{r.stdout}\n{r.stderr}")
    return next(out_dir.glob(f"{src.stem}_lucid_4x*.png"))


def detailed_crop(gt: np.ndarray, size: int) -> tuple[int, int]:
    """Top-left of the size x size window of the original with the most gradient energy (texture, edges)."""
    g = cv2.cvtColor(gt, cv2.COLOR_RGB2GRAY).astype(np.float32)
    e = np.abs(cv2.Sobel(g, cv2.CV_32F, 1, 0)) + np.abs(cv2.Sobel(g, cv2.CV_32F, 0, 1))
    s = cv2.boxFilter(e, -1, (size, size), normalize=True)
    h = size // 2
    s = s[h:-h, h:-h]  # window fully inside
    y, x = np.unravel_index(int(np.argmax(s)), s.shape)
    return int(y), int(x)


def upscale(args):
    from bench_upscalers import crops

    rows = [json.loads(l) for l in (SR / "tweaks" / "rows.jsonl").read_text().splitlines()]
    by = {(r["config"], r["image"], r["regime"]): r for r in rows}
    data = dict(crops(args.n))
    before_models()
    crop, zoom = 144, 2
    tile = crop * zoom
    strips = []
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for regime in ("clean", "web", "rough"):
            stems = sorted({r["image"] for r in rows if r["regime"] == regime and (args.before, r["image"], regime) in by and (args.after, r["image"], regime) in by})
            gain = lambda s: by[(args.before, s, regime)]["lpips"] - by[(args.after, s, regime)]["lpips"]  # noqa: E731
            stems.sort(key=gain)
            stem = stems[len(stems) // 2]
            print(f"{regime}: {stem}  LPIPS {by[(args.before, stem, regime)]['lpips']:.3f} -> {by[(args.after, stem, regime)]['lpips']:.3f} (median gain {gain(stem):+.3f})")
            src = SR / "tweaks" / "lr" / f"{stem}__{regime}__x4.png"
            gt = np.asarray(data[stem])
            outs = [read_rgb(cli(args.node, src, tmp / k / regime, m)) for k, m in (("before", BEFORE_MODELS), ("after", None))]
            lr = read_rgb(src)
            up = cv2.resize(lr, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_CUBIC)
            y, x = detailed_crop(gt, crop)
            cut = lambda im: cv2.resize(im[y:y + crop, x:x + crop], (tile, tile), interpolation=cv2.INTER_NEAREST)  # noqa: E731
            tiles = [tag(cut(up), REGIME_LABEL[regime]), *[cut(o) for o in outs], cut(gt)]
            strips.append(np.concatenate(tiles, axis=1))
    save(label_sheet(["Input (enlarged 4x)", "Previous Photo", "Photo now", "Original"], tile, strips), ROOT / "docs" / "upscale-compare.jpg")


# ───────────────────────────── interp ─────────────────────────────

def interp(args):
    import lpips
    import torch
    from bench_interp import V, Rife, load, minterpolate_pair

    lp = lpips.LPIPS(net="alex", verbose=False).eval()
    t = lambda a: torch.from_numpy(a.transpose(2, 0, 1)[None].copy()) * 2 - 1  # noqa: E731
    rife = Rife(ROOT / "models" / "interpolate.onnx", provider="cpu")
    cases = []
    for gtp in sorted((V / "data" / "other-gt-interp").glob("*/frame10i11.png")):
        seq = V / "data" / "other-data" / gtp.parent.name
        if not (seq / "frame07.png").exists():
            continue
        a, b, gt = load(seq / "frame09.png"), load(seq / "frame11.png"), load(seq / "frame10.png")
        mi, ri = minterpolate_pair(seq, 9, 11), rife(a, b)
        with torch.no_grad():
            g = float(lp(t(mi), t(gt))) - float(lp(t(ri), t(gt)))
        cases.append((g, seq.name, a, mi, ri, gt))
        print(f"{seq.name}: LPIPS gain {g:+.3f}")
    cases.sort(key=lambda c: c[0])
    size, tile = 200, 260
    strips = []
    for q in (0.75, 0.5):
        g, name, a, mi, ri, gt = cases[int(q * (len(cases) - 1))]
        print(f"percentile {q:.0%}: {name} ({g:+.3f})")
        diff = cv2.boxFilter(np.abs(a - load(V / "data" / "other-data" / name / "frame11.png")).mean(2), -1, (size, size))
        h = size // 2
        cy, cx = np.unravel_index(int(np.argmax(diff[h:-h, h:-h])), diff[h:-h, h:-h].shape)
        cut = lambda im: cv2.resize((np.clip(im[cy:cy + size, cx:cx + size], 0, 1) * 255 + 0.5).astype(np.uint8), (tile, tile), interpolation=cv2.INTER_CUBIC)  # noqa: E731
        strips.append(np.concatenate([tag(cut(a), name), cut(mi), cut(ri), cut(gt)], axis=1))
    save(label_sheet(["Frame before", "Previous (ffmpeg)", "RIFE now", "Real middle frame"], tile, strips), ROOT / "docs" / "interp-compare.jpg")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="mode", required=True)
    u = sub.add_parser("upscale")
    u.add_argument("--node", required=True)
    u.add_argument("--n", type=int, default=30)
    u.add_argument("--before", default="photo (shipped) :: auto", help="bench_tweaks config of the previous app")
    u.add_argument("--after", required=True, help="bench_tweaks config of the current app")
    sub.add_parser("interp")
    args = ap.parse_args()
    upscale(args) if args.mode == "upscale" else interp(args)


if __name__ == "__main__":
    main()
