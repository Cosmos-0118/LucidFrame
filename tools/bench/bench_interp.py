"""Is ffmpeg's minterpolate (the app's "smooth" video option) still the right frame interpolator, or is RIFE better?

    python tools/bench/bench_interp.py

Data: Middlebury optical-flow "other" sequences (frames 07-14) and their ground-truth middle frame frame10i11
(.bench/vfi/data). RIFE ONNX models: vs-mlrt `external-models` release, `rife_v2/` layout (input = img0, img1,
timestep; RGB in [0,1]) in .bench/vfi/models. Prints PSNR / SSIM / LPIPS per method and RIFE speed at 1080p.
"""
from __future__ import annotations

import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent.parent
V = ROOT / ".bench" / "vfi"
FFMPEG = ROOT / "node_modules" / "ffmpeg-static" / "ffmpeg.exe"
# The exact filter src/engine/video.js uses for "smooth".
MINTERP = "minterpolate=fps=2:mi_mode=mci:mc_mode=aobmc:me_mode=bidir:vsbmc=1"
ort.set_default_logger_severity(4)


def load(p: Path) -> np.ndarray:
    return np.asarray(Image.open(p).convert("RGB"), np.float32) / 255


def minterpolate_pair(seq: Path, i: int, j: int) -> np.ndarray:
    """What minterpolate puts halfway between frames i and j of a video holding every (j - i)th frame of the sequence."""
    with tempfile.TemporaryDirectory() as d:
        frames = [f for f in range(i - 2 * (j - i), 15, j - i) if (seq / f"frame{f:02d}.png").exists()]
        lst = Path(d) / "in.txt"
        lst.write_text("".join(f"file '{(seq / f'frame{f:02d}.png').as_posix()}'\nduration 1\n" for f in frames))
        subprocess.run([str(FFMPEG), "-v", "error", "-f", "concat", "-safe", "0", "-i", str(lst), "-vf", f"fps=1,tpad=stop_mode=clone:stop_duration=3,{MINTERP}",
                        "-start_number", "0", str(Path(d) / "o%03d.png")], check=True)
        k = frames.index(i)
        assert np.abs(load(Path(d) / f"o{2 * k:03d}.png") - load(seq / f"frame{i:02d}.png")).max() < 0.02, "frame alignment"
        return load(Path(d) / f"o{2 * k + 1:03d}.png")


class Rife:
    def __init__(self, path: Path, provider: str = "dml"):
        prov = [("DmlExecutionProvider", {"device_id": 0})] if provider == "dml" else ["CPUExecutionProvider"]
        so = ort.SessionOptions()
        so.enable_mem_pattern = False
        self.s = ort.InferenceSession(str(path), so, providers=prov)

    def __call__(self, a: np.ndarray, b: np.ndarray, t: float = 0.5) -> np.ndarray:
        h, w = a.shape[:2]
        ph, pw = -h % 64, -w % 64
        pad = lambda x: np.pad(x, ((0, ph), (0, pw), (0, 0)), mode="edge").transpose(2, 0, 1)  # noqa: E731
        ts = np.full((1, h + ph, w + pw), t, np.float32)
        x = np.concatenate([pad(a), pad(b), ts])[None].astype(np.float32)
        return np.clip(self.s.run(None, {"input": x})[0][0].transpose(1, 2, 0)[:h, :w], 0, 1)


def main():
    import lpips
    import torch
    from skimage.metrics import structural_similarity

    lp = lpips.LPIPS(net="alex", verbose=False).eval()
    t = lambda a: torch.from_numpy(a.transpose(2, 0, 1)[None].copy()) * 2 - 1  # noqa: E731

    def score(out, gt):
        mse = float(np.mean((out - gt) ** 2))
        with torch.no_grad():
            l = float(lp(t(out), t(gt)))
        return 10 * np.log10(1 / mse), structural_similarity(out, gt, channel_axis=2, data_range=1), l

    rifes = {p.stem: Rife(p) for p in sorted((V / "models" / "rife_v2").glob("*.onnx"))}
    methods = ["duplicate", "blend", "minterpolate (shipped)", *rifes, *(f"{k}+flip" for k in rifes)]
    res = {m: [] for m in methods}
    cases = []
    for gtp in sorted((V / "data" / "other-gt-interp").glob("*/frame10i11.png")):
        seq = V / "data" / "other-data" / gtp.parent.name
        if (seq / "frame07.png").exists():  # two-frame sequences: minterpolate needs neighbouring frames, as in a video
            cases.append((f"{seq.name} 10|11", seq, 1, gtp))
    # larger motion: rebuild the real frame10 from frames 09 and 11
    cases += [(f"{c[1].name} 09|11 (2x motion)", c[1], 2, c[1] / "frame10.png") for c in list(cases)]
    regime = {}
    for label, seq, step, gtp in cases:
        a0 = 10 if step == 1 else 9
        a, b, gt = load(seq / f"frame{a0:02d}.png"), load(seq / f"frame{a0 + step:02d}.png"), load(gtp)
        mi = minterpolate_pair(seq, a0, a0 + step)
        outs = {"duplicate": a, "blend": (a + b) / 2, "minterpolate (shipped)": mi}
        outs.update({k: r(a, b) for k, r in rifes.items()})
        for k, r in rifes.items():  # test-time augmentation: average with the horizontally flipped pass
            outs[f"{k}+flip"] = (outs[k] + r(a[:, ::-1], b[:, ::-1])[:, ::-1]) / 2
        for m in methods:
            res[m].append(score(outs[m], gt))
        print(gtp.parent.name, " ".join(f"{m}={res[m][-1][0]:.2f}" for m in methods), flush=True)

    print(f"\n| Method (n={len(res['blend'])}) | PSNR | SSIM | LPIPS | beats minterpolate on LPIPS |\n| --- | --- | --- | --- | --- |")
    base = res["minterpolate (shipped)"]
    for m in methods:
        r = np.array(res[m])
        win = "—" if m == "minterpolate (shipped)" else f"{np.mean(r[:, 2] < np.array(base)[:, 2]):.0%}"
        print(f"| {m} | {r[:, 0].mean():.2f} | {r[:, 1].mean():.4f} | {r[:, 2].mean():.4f} | {win} |")

    # speed at 1080p (what a 2x upscale of 540p, or a 1080p source, costs per interpolated frame)
    a = np.random.default_rng(0).random((1080, 1920, 3), dtype=np.float32)
    for k, r in rifes.items():
        r(a, a)
        t0 = time.perf_counter()
        for _ in range(5):
            r(a, a)
        print(f"{k}: {(time.perf_counter() - t0) / 5 * 1000:.0f} ms per 1080p frame (DirectML)")


if __name__ == "__main__":
    main()
