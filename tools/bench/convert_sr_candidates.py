"""Export candidate upscaler checkpoints (.safetensors / .pth) in .bench/sr/weights to ONNX next to them.

    python tools/bench/convert_sr_candidates.py [--static 256]

Candidates that already ship as ONNX upstream are used as they are. Each export is checked against PyTorch.
Architectures whose tracing freezes the input size (window attention) are exported at a fixed tile size instead
(`--static`); bench_upscalers.py feeds fixed-size tiles anyway.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from spandrel import ModelLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from convert_models import _patch_dysample  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent.parent
WEIGHTS = ROOT / ".bench" / "sr" / "weights"


def export(src: Path, static: int) -> None:
    out = src.with_suffix(".onnx")
    if out.exists():
        print(f"{out.name}: exists")
        return
    desc = ModelLoader().load_from_file(str(src))
    model = desc.model.eval()
    scale = int(desc.scale)
    arch = desc.architecture.name
    print(f"{src.name}: {arch} x{scale} {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M params")
    dynamic = arch not in {"DAT", "HAT", "ATD", "DRCT", "SwinIR"}
    size = 64 if dynamic else static
    rng = np.random.default_rng(0)
    shapes = [(64, 64), (96, 80)] if dynamic else [(static, static)]
    probes = [rng.random((1, 3, h, w), dtype=np.float32) for h, w in shapes]
    with torch.no_grad():
        ref = [model(torch.from_numpy(x)).numpy() for x in probes]
    _patch_dysample(model)
    torch.onnx.export(
        model, torch.rand(1, 3, size, size), str(out),
        input_names=["input"], output_names=["output"],
        dynamic_axes={"input": {2: "h", 3: "w"}, "output": {2: "oh", 3: "ow"}} if dynamic else None,
        opset_version=18, dynamo=False,
    )
    m = onnx.load(str(out), load_external_data=True)
    onnx.save(m, str(out), save_as_external_data=False)
    sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    worst = max(float(np.abs(r - sess.run(None, {"input": x})[0]).max()) for r, x in zip(ref, probes))
    print(f"  -> {out.name} ({'dynamic' if dynamic else f'static {static}'}), max |onnx - torch| = {worst:.2e}")
    if worst > 1e-3:
        out.unlink()
        sys.exit(f"{src.name}: ONNX diverges from PyTorch")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--static", type=int, default=256)
    args = ap.parse_args()
    for src in sorted([*WEIGHTS.glob("*.safetensors"), *WEIGHTS.glob("*.pth")]):
        export(src, args.static)


if __name__ == "__main__":
    main()
