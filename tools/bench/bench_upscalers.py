"""Benchmark the shipped upscalers against newer candidates on real photos with known ground truth.

    python tools/bench/convert_sr_candidates.py          # once: .safetensors/.pth -> .onnx
    python tools/bench/bench_upscalers.py --n 40 --out .bench/sr/out
    python tools/bench/bench_upscalers.py --speed        # ms per input megapixel, DirectML and CPU

Ground truth: 1024 px centre crops of DIV2K validation images (+ the NASA scenes). Each crop is downscaled by the
model's scale and degraded three ways (clean bicubic, web JPEG, rough = blur + noise + strong JPEG), upscaled through
fixed 256 px tiles with mirrored context (as the app does), and compared with the crop: PSNR-Y and SSIM-Y (fidelity),
LPIPS and DISTS (perceptual, lower is better).
"""
from __future__ import annotations

import argparse
import gc
import io
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import psutil
from PIL import Image, ImageFilter

ROOT = Path(__file__).resolve().parent.parent.parent
SR = ROOT / ".bench" / "sr"
W = SR / "weights"
ort.set_default_logger_severity(4)

# name -> (onnx file, scale, optional 1x pre-stage). "shipped" marks what the app used when this benchmark was
# written; weights/photo.onnx keeps that model (4xNomosWebPhoto_RealPLKSR) after Photo moved to bhi_realplksr_real.
# Files are looked up in .bench/sr/weights first, then models/.
MODELS = {
    "photo (shipped)": ("photo.onnx", 4, None),
    "photo+dejpeg (shipped Auto)": ("photo.onnx", 4, "dejpeg.onnx"),
    "nomos2_realplksr": ("nomos2_realplksr.onnx", 4, None),
    "bhi_realplksr_real": ("bhi_realplksr_real.onnx", 4, None),
    "bhi_dat2_real": ("bhi_dat2_real.onnx", 4, None),
    "realesrgan_x4plus": ("realesrgan_x4plus.onnx", 4, None),
    "nerve_4x_otf_gan": ("nerve_4x_otf_gan.onnx", 4, None),
    "nerve_4x_otf_fidelity": ("nerve_4x_otf_fidelity.onnx", 4, None),
    "heart_4x_otf_gan": ("heart_4x_otf_gan.onnx", 4, None),
    "heart_4x_otf_v2": ("heart_4x_otf_v2.onnx", 4, None),
    "fast (shipped)": ("fast.onnx", 2, None),
    "nerve_2x_otf_gan": ("nerve_2x_otf_gan.onnx", 2, None),
    "pulse_2x": ("pulse_2x.onnx", 2, None),
    "pulse_2x_fast": ("pulse_2x_fast.onnx", 2, None),
}
TILE, CTX = 256, 16
CROP = 1024
TILES = (128, 192, 256, 384, 512)  # tried smallest first per model, see pick_session
TDR_SAFE = 1.0  # seconds: Windows resets a GPU whose single dispatch runs ~2 s, so keep well under it
MIN_FREE_GB = 5.0  # pause (then stop) rather than push the machine into swapping or the OOM killer


def ram_guard(what: str, wait_s: int = 600):
    """Block until at least MIN_FREE_GB of RAM is available; exit cleanly (rows so far are kept) if it never is."""
    t0 = time.time()
    while (free := psutil.virtual_memory().available / 2**30) < MIN_FREE_GB:
        if time.time() - t0 > wait_s:
            sys.exit(f"stopping before {what}: only {free:.1f} GB RAM free for {wait_s} s (rows so far are saved, rerun resumes)")
        print(f"  waiting for RAM before {what}: {free:.1f} GB free", flush=True)
        time.sleep(15)


def session(file: str, provider: str) -> ort.InferenceSession:
    path = W / file if (W / file).exists() else ROOT / "models" / file
    so = ort.SessionOptions()
    if provider == "dml":
        so.enable_mem_pattern = False
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        return ort.InferenceSession(str(path), so, providers=[("DmlExecutionProvider", {"device_id": 0})])
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])


def probe_tile(file: str) -> int | None:
    """Largest tile size at which `file` runs correctly and quickly enough on the GPU, or None.

    Each size is checked against the CPU on real content, three runs (a DirectML driver bug on some GPUs corrupts rows
    only from the second run, and only at some sizes), and must run in under TDR_SAFE seconds. Sizes go smallest first
    and stop once the next one is projected (quadratic in the side) to run too long: a big attention model at 512 px
    needs ~2 s per dispatch and ~10 GB of RAM for its CPU reference, which hung the GPU and ran the machine out of
    memory in earlier runs. Probing stops at the first corrupted size. Run it in a child process (pick_session does):
    after a corrupted dispatch the process's other DirectML sessions crashed with a segfault."""
    img = np.asarray(Image.open(sorted((SR / "data" / "DIV2K_valid_HR").glob("*.png"))[0]).convert("RGB"), np.float32) / 255
    cpu = session(file, "cpu")
    best, last = None, None
    for tile in TILES:
        if last and last[1] * (tile / last[0]) ** 2 > 0.8 * TDR_SAFE:
            print(f"  {file} @{tile}: skipped, projected {last[1] * (tile / last[0]) ** 2 * 1000:.0f} ms", file=sys.stderr)
            break
        ram_guard(f"checking {file} @{tile}")
        x = np.ascontiguousarray(img[200:200 + tile, 300:300 + tile].transpose(2, 0, 1)[None])
        try:
            gpu = session(file, "dml")
            name = gpu.get_inputs()[0].name
            gpu.run(None, {name: x})  # warm-up: first DML run includes compilation
            t0 = time.perf_counter()
            outs = [gpu.run(None, {name: x})[0] for _ in range(2)]
            dt = (time.perf_counter() - t0) / 2
            del gpu
        except Exception as e:  # static graph of another size, or out of memory
            print(f"  {file} @{tile}: {str(e).splitlines()[0][:80]}", file=sys.stderr)
            continue
        ref = cpu.run(None, {cpu.get_inputs()[0].name: x})[0]
        err = max(float(np.abs(o - ref).max()) for o in outs)
        print(f"  {file} @{tile}: {dt * 1000:.0f} ms, max |dml - cpu| {err:.1e}", file=sys.stderr, flush=True)
        last = (tile, dt)
        if err >= 5e-3:
            break
        if dt < TDR_SAFE:
            best = tile
        gc.collect()
    return best


def pick_session(file: str, scale: int, provider: str) -> tuple[ort.InferenceSession, int]:
    """A session plus the tile size to feed it: the GPU at the size probe_tile found safe (probed in a child process),
    else the CPU."""
    if provider == "cpu":
        return session(file, "cpu"), TILE
    r = subprocess.run([sys.executable, __file__, "--probe", file], capture_output=True, text=True)
    sys.stderr.write(r.stderr)
    tile = int(r.stdout.strip().splitlines()[-1]) if r.returncode == 0 and r.stdout.strip() and r.stdout.strip().splitlines()[-1].isdigit() else None
    if tile:
        print(f"  {file}: GPU @{tile}", flush=True)
        return session(file, "dml"), tile
    print(f"  {file}: no safe GPU tile (probe exit {r.returncode}), using CPU", flush=True)
    return session(file, "cpu"), TILE


def run_tiled(sess: ort.InferenceSession, img: np.ndarray, scale: int, tile: int = TILE) -> tuple[np.ndarray, float]:
    """img float32 HxWx3 in [0,1] -> (upscaled, seconds of inference). Fixed `tile` inputs, CTX mirrored context."""
    TILE = tile
    h, w = img.shape[:2]
    core = TILE - 2 * CTX
    ph, pw = -h % core, -w % core
    pad = np.pad(img, ((CTX, CTX + ph), (CTX, CTX + pw), (0, 0)), mode="reflect")
    out = np.zeros(((h + ph) * scale, (w + pw) * scale, 3), np.float32)
    name = sess.get_inputs()[0].name
    spent = 0.0
    for y in range(0, h + ph, core):
        for x in range(0, w + pw, core):
            t = pad[y:y + TILE, x:x + TILE].transpose(2, 0, 1)[None]
            t0 = time.perf_counter()
            r = sess.run(None, {name: np.ascontiguousarray(t)})[0][0]
            spent += time.perf_counter() - t0
            c = CTX * scale
            out[y * scale:(y + core) * scale, x * scale:(x + core) * scale] = r[:, c:c + core * scale, c:c + core * scale].transpose(1, 2, 0)
    return np.clip(out[:h * scale, :w * scale], 0, 1), spent


# ───────────────────────────── data ─────────────────────────────

def crops(n: int) -> list[tuple[str, Image.Image]]:
    files = sorted((SR / "data" / "DIV2K_valid_HR").glob("*.png"))[:n] + sorted((ROOT / ".bench" / "data" / "scenes").glob("*.jpg"))
    out = []
    for f in files:
        im = Image.open(f).convert("RGB")
        s = min(CROP, *im.size) // 8 * 8
        l, t = (im.width - s) // 2, (im.height - s) // 2
        out.append((f.stem, im.crop((l, t, l + s, t + s))))
    return out


def jpeg(im: Image.Image, q: int) -> Image.Image:
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=q)
    return Image.open(io.BytesIO(buf.getvalue())).convert("RGB")


def degrade(gt: Image.Image, scale: int, regime: str, seed: int) -> Image.Image:
    lr = gt.resize((gt.width // scale, gt.height // scale), Image.BICUBIC)
    if regime == "web":
        lr = jpeg(lr, 75)
    elif regime == "rough":
        lr = lr.filter(ImageFilter.GaussianBlur(0.8))
        a = np.asarray(lr, np.float32) + np.random.default_rng(seed).normal(0, 4, (lr.height, lr.width, 3))
        lr = jpeg(Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)), 55)
    return lr


# ───────────────────────────── metrics ─────────────────────────────

class Metrics:
    def __init__(self):
        import lpips
        import piq
        import torch

        self.torch, self.piq = torch, piq
        self.lpips = lpips.LPIPS(net="alex", verbose=False).eval()
        self.dists = piq.DISTS().eval()

    @staticmethod
    def y(a: np.ndarray) -> np.ndarray:
        return 16 + 65.481 * a[..., 0] + 128.553 * a[..., 1] + 24.966 * a[..., 2]

    def __call__(self, out: np.ndarray, gt: np.ndarray, border: int) -> dict:
        from skimage.metrics import structural_similarity

        yo, yg = self.y(out)[border:-border, border:-border], self.y(gt)[border:-border, border:-border]
        mse = float(np.mean((yo - yg) ** 2))
        t = lambda a: self.torch.from_numpy(a.transpose(2, 0, 1)[None].copy())  # noqa: E731
        with self.torch.no_grad():
            lp = float(self.lpips(t(out) * 2 - 1, t(gt) * 2 - 1))
            ds = float(self.dists(t(out), t(gt)))
        return {
            "psnr": 10 * np.log10(255.0**2 / mse),
            "ssim": float(structural_similarity(yo, yg, data_range=255)),
            "lpips": lp,
            "dists": ds,
        }


# ───────────────────────────── modes ─────────────────────────────

def quality(args):
    args.out.mkdir(parents=True, exist_ok=True)
    names = [args.model] if args.model else [m for m in MODELS if not args.only or any(k in m for k in args.only)]
    if len(names) > 1:  # one process per model, so nothing (sessions, allocator arenas) outlives its model
        for name in names:
            cmd = [sys.executable, __file__, "--model", name, "--n", str(args.n), "--out", str(args.out),
                   "--provider", args.provider, "--save", str(args.save)]
            if subprocess.run(cmd).returncode:
                sys.exit(f"{name} failed; stopping (rerun resumes)")
        summarize(args.out / "rows.jsonl")
        return
    data = crops(args.n)
    metrics = Metrics()
    rows_path = args.out / "rows.jsonl"
    done = set()
    if rows_path.exists():
        for line in rows_path.read_text().splitlines():
            r = json.loads(line)
            done.add((r["model"], r["image"], r["regime"]))
    with rows_path.open("a") as fh:
        for name in names:
            file, scale, pre = MODELS[name]
            if not (W / file).exists() and not (ROOT / "models" / file).exists():
                print(f"skip {name}: {file} missing")
                continue
            (sess, tile) = pick_session(file, scale, args.provider)
            pre_sess, pre_tile = pick_session(pre, 1, args.provider) if pre else (None, TILE)
            t_inf, px = 0.0, 0
            for i, (stem, gt) in enumerate(data):
                g = np.asarray(gt, np.float32) / 255
                for regime in ("clean", "web", "rough"):
                    if (name, stem, regime) in done:
                        continue
                    ram_guard(f"{name} {stem}")
                    lr = np.asarray(degrade(gt, scale, regime, seed=i), np.float32) / 255
                    if pre_sess is not None:
                        lr, _ = run_tiled(pre_sess, lr, 1, pre_tile)
                    sr, spent = run_tiled(sess, lr, scale, tile)
                    t_inf += spent
                    px += lr.shape[0] * lr.shape[1]
                    row = {"model": name, "image": stem, "regime": regime, **metrics(sr, g, border=scale)}
                    fh.write(json.dumps(row) + "\n")
                    fh.flush()
                    if i < args.save:
                        d = args.out / "img" / regime
                        d.mkdir(parents=True, exist_ok=True)
                        Image.fromarray((sr * 255 + 0.5).astype(np.uint8)).save(d / f"{stem}__{name.split(' ')[0]}.png")
                        if name == names[0] or not (d / f"{stem}__gt.png").exists():
                            gt.save(d / f"{stem}__gt.png")
                            Image.fromarray((lr * 255 + 0.5).astype(np.uint8)).save(d / f"{stem}__lr{scale}x.png")
            if px:
                print(f"{name}: {t_inf / px * 1e9:.0f} ms/MP input ({args.provider}, tile {tile})", flush=True)
    if not args.model:
        summarize(rows_path)


def summarize(rows_path: Path):
    rows = [json.loads(l) for l in rows_path.read_text().splitlines()]
    out = []
    for regime in ("clean", "web", "rough"):
        out.append(f"\n### {regime}\n\n| Model | PSNR-Y | SSIM-Y | LPIPS | DISTS | beats shipped on LPIPS / DISTS |\n| --- | --- | --- | --- | --- | --- |")
        for name in MODELS:
            rs = [r for r in rows if r["model"] == name and r["regime"] == regime]
            if not rs:
                continue
            base_name = "photo (shipped)" if MODELS[name][1] == 4 else "fast (shipped)"
            base = {r["image"]: r for r in rows if r["model"] == base_name and r["regime"] == regime}
            m = {k: np.mean([r[k] for r in rs]) for k in ("psnr", "ssim", "lpips", "dists")}
            paired = [r for r in rs if r["image"] in base]
            win = (f"{np.mean([r['lpips'] < base[r['image']]['lpips'] for r in paired]):.0%} / "
                   f"{np.mean([r['dists'] < base[r['image']]['dists'] for r in paired]):.0%}") if name != base_name and paired else "—"
            out.append(f"| {name} (n={len(rs)}) | {m['psnr']:.2f} | {m['ssim']:.4f} | {m['lpips']:.4f} | {m['dists']:.4f} | {win} |")
    text = "\n".join(out)
    (rows_path.parent / "summary.md").write_text(text)
    print(text)


def speed(args):
    rng = np.random.default_rng(0)
    img = rng.random((TILE, TILE, 3), dtype=np.float32)
    x = np.ascontiguousarray(img.transpose(2, 0, 1)[None])
    print("| Model | params file MB | DirectML ms / 256² tile | CPU ms / 256² tile | DML vs CPU max diff |\n| --- | --- | --- | --- | --- |")
    for name, (file, scale, pre) in MODELS.items():
        if pre or (args.only and not any(k in name for k in args.only)):
            continue
        path = W / file if (W / file).exists() else ROOT / "models" / file
        if not path.exists():
            continue
        res = {}
        for prov, reps in (("dml", 10), ("cpu", args.cpu_reps)):
            s = session(file, prov)
            n = s.get_inputs()[0].name
            ref = s.run(None, {n: x})[0]
            t0 = time.perf_counter()
            for _ in range(reps):
                s.run(None, {n: x})
            res[prov] = ((time.perf_counter() - t0) / reps * 1000, ref)
        diff = float(np.abs(res["dml"][1] - res["cpu"][1]).max())
        print(f"| {name} | {path.stat().st_size / 1e6:.1f} | {res['dml'][0]:.0f} | {res['cpu'][0]:.0f} | {diff:.1e} |", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40, help="DIV2K validation images (NASA scenes are always added)")
    ap.add_argument("--out", type=Path, default=SR / "out")
    ap.add_argument("--provider", choices=["dml", "cpu"], default="dml")
    ap.add_argument("--only", nargs="*", help="substrings of model names to run")
    ap.add_argument("--model", help="exact model name (used for the one-process-per-model runs)")
    ap.add_argument("--save", type=int, default=6, help="save outputs of the first N images")
    ap.add_argument("--speed", action="store_true")
    ap.add_argument("--cpu-reps", type=int, default=3)
    ap.add_argument("--summary", action="store_true", help="only re-print the summary")
    ap.add_argument("--probe", metavar="FILE", help="internal: print the safe GPU tile size for FILE (see probe_tile)")
    args = ap.parse_args()
    if args.probe:
        print(probe_tile(args.probe) or "none")
    elif args.summary:
        summarize(args.out / "rows.jsonl")
    elif args.speed:
        speed(args)
    else:
        quality(args)


if __name__ == "__main__":
    main()
