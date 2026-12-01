#!/usr/bin/env python3
"""Developer tool: build models/interpolate.onnx (RIFE v4.26 frame interpolation) from the upstream MIT weights.

    python tools/convert_interp.py --zip <path to the Practical-RIFE 4.26 zip> [--check <reference .onnx>]

The zip is the v4.26 download linked from https://github.com/hzwer/Practical-RIFE (Google Drive, "4.26 - 2024.09.21"),
pinned by SHA-256 below. Only `train_log/flownet.pkl` is read, with `torch.load(weights_only=True)`; the network is
re-declared here (same layers as upstream `IFNet_HDv3.py`, MIT) with an ONNX-friendly warp whose sampling grid follows
the input size instead of being frozen at export time.

The ONNX takes one tensor 1x7xHxW: frame 0 (RGB, [0, 1]), frame 1, and a plane holding the timestep (0.5 = halfway);
H and W must be multiples of 64. It returns the interpolated frame 1x3xHxW. Every export is checked against the PyTorch
network on sizes other than the export size, and optionally against a reference ONNX (e.g. vs-mlrt's rife_v4.26).
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
ZIP_SHA256 = "c2452dd2b244947d4be580156bbead60d6b72af5736860f7d6b3f99648c9c4cc"
WEIGHTS_SHA256 = "45c7f74156704769dc9f85cfcaf8552e1e926f9399dcfa3a553dee88fac6f53f"
SCALES = (16, 8, 4, 2, 1)  # Practical-RIFE's scale_list for 4.25+ at scale 1.0


def conv(i, o, k=3, s=1, p=1):
    return nn.Sequential(nn.Conv2d(i, o, k, s, p, bias=True), nn.LeakyReLU(0.2, True))


class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.cnn0 = nn.Conv2d(3, 16, 3, 2, 1)
        self.cnn1 = nn.Conv2d(16, 16, 3, 1, 1)
        self.cnn2 = nn.Conv2d(16, 16, 3, 1, 1)
        self.cnn3 = nn.ConvTranspose2d(16, 4, 4, 2, 1)
        self.relu = nn.LeakyReLU(0.2, True)

    def forward(self, x):
        x = self.relu(self.cnn0(x))
        x = self.relu(self.cnn1(x))
        x = self.relu(self.cnn2(x))
        return self.cnn3(x)


class ResConv(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.conv = nn.Conv2d(c, c, 3, 1, 1)
        self.beta = nn.Parameter(torch.ones((1, c, 1, 1)))
        self.relu = nn.LeakyReLU(0.2, True)

    def forward(self, x):
        return self.relu(self.conv(x) * self.beta + x)


class IFBlock(nn.Module):
    def __init__(self, in_planes, c):
        super().__init__()
        self.conv0 = nn.Sequential(conv(in_planes, c // 2, 3, 2, 1), conv(c // 2, c, 3, 2, 1))
        self.convblock = nn.Sequential(*[ResConv(c) for _ in range(8)])
        self.lastconv = nn.Sequential(nn.ConvTranspose2d(c, 4 * 13, 4, 2, 1), nn.PixelShuffle(2))

    def forward(self, x, flow, scale):
        x = F.interpolate(x, scale_factor=1.0 / scale, mode="bilinear", align_corners=False)
        if flow is not None:
            flow = F.interpolate(flow, scale_factor=1.0 / scale, mode="bilinear", align_corners=False) / scale
            x = torch.cat((x, flow), 1)
        tmp = self.lastconv(self.convblock(self.conv0(x)))
        tmp = F.interpolate(tmp, scale_factor=scale, mode="bilinear", align_corners=False)
        return tmp[:, :4] * scale, tmp[:, 4:5], tmp[:, 5:]


def warp(x: torch.Tensor, flow: torch.Tensor) -> torch.Tensor:
    """Upstream warplayer.warp (backward warp, border padding, align_corners=True) with a shape-following grid."""
    ones_row = torch.ones_like(flow[:1, :1, :, :1])  # 1x1xHx1
    ones_col = torch.ones_like(flow[:1, :1, :1, :])  # 1x1x1xW
    h = ones_row.sum()
    w = ones_col.sum()
    gx = (torch.cumsum(ones_col, 3) - 1) / (w - 1) * 2 - 1 + flow[:, :1] * 0  # linspace(-1, 1, W), broadcast to H
    gy = (torch.cumsum(ones_row, 2) - 1) / (h - 1) * 2 - 1 + flow[:, :1] * 0
    gx = gx + flow[:, 0:1] / ((w - 1) / 2)
    gy = gy + flow[:, 1:2] / ((h - 1) / 2)
    grid = torch.cat((gx, gy), 1).permute(0, 2, 3, 1)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=True)


class IFNet(nn.Module):
    """RIFE v4.26 inference path (fastmode, no ensemble), input 1x7xHxW -> 1x3xHxW."""

    def __init__(self):
        super().__init__()
        self.block0 = IFBlock(7 + 8, c=192)
        self.block1 = IFBlock(8 + 4 + 8 + 8, c=128)
        self.block2 = IFBlock(8 + 4 + 8 + 8, c=96)
        self.block3 = IFBlock(8 + 4 + 8 + 8, c=64)
        self.block4 = IFBlock(8 + 4 + 8 + 8, c=32)
        self.encode = Head()

    def forward(self, x):
        img0, img1, t = x[:, :3], x[:, 3:6], x[:, 6:7]
        f0, f1 = self.encode(img0), self.encode(img1)
        blocks = [self.block0, self.block1, self.block2, self.block3, self.block4]
        flow = mask = feat = None
        w0, w1 = img0, img1
        for block, scale in zip(blocks, SCALES):
            if flow is None:
                flow, mask, feat = block(torch.cat((img0, img1, f0, f1, t), 1), None, scale)
            else:
                wf0, wf1 = warp(f0, flow[:, :2]), warp(f1, flow[:, 2:4])
                fd, mask, feat = block(torch.cat((w0, w1, wf0, wf1, t, mask, feat), 1), flow, scale)
                flow = flow + fd
            w0, w1 = warp(img0, flow[:, :2]), warp(img1, flow[:, 2:4])
        m = torch.sigmoid(mask)
        return torch.clamp(w0 * m + w1 * (1 - m), 0, 1)


def sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=ROOT / "models" / "interpolate.onnx")
    ap.add_argument("--check", type=Path, help="reference ONNX with the same 7-channel layout to compare against")
    ap.add_argument("--manifest", action="store_true", help="write the entry into models/manifest.json")
    args = ap.parse_args()

    raw = args.zip.read_bytes()
    if sha256(raw) != ZIP_SHA256:
        sys.exit(f"{args.zip}: unexpected SHA-256 {sha256(raw)}")
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        pkl = z.read("train_log/flownet.pkl")
    assert sha256(pkl) == WEIGHTS_SHA256
    state = torch.load(io.BytesIO(pkl), map_location="cpu", weights_only=True)
    state = {k.replace("module.", ""): v for k, v in state.items() if "teacher" not in k and "caltime" not in k}
    net = IFNet().eval()
    missing, unexpected = net.load_state_dict(state, strict=False)
    if missing or unexpected:
        sys.exit(f"weights do not fit: missing {missing}, unexpected {unexpected}")
    print(f"RIFE v4.26: {sum(p.numel() for p in net.parameters()) / 1e6:.2f}M params")

    torch.onnx.export(net, torch.rand(1, 7, 128, 192), str(args.out), input_names=["input"], output_names=["output"],
                      dynamic_axes={"input": {2: "h", 3: "w"}, "output": {2: "h", 3: "w"}}, opset_version=18, dynamo=False)
    model = onnx.load(str(args.out), load_external_data=True)
    onnx.checker.check_model(model)
    onnx.save(model, str(args.out), save_as_external_data=False)

    rng = np.random.default_rng(0)
    sess = ort.InferenceSession(str(args.out), providers=["CPUExecutionProvider"])
    ref = ort.InferenceSession(str(args.check), providers=["CPUExecutionProvider"]) if args.check else None
    for h, w in ((64, 64), (192, 320), (256, 128)):
        # smooth content (pixel noise would make any sub-pixel flow difference look huge) with real motion
        a = F.interpolate(torch.from_numpy(rng.random((1, 3, h // 16, w // 16), dtype=np.float32)), size=(h, w),
                          mode="bicubic", align_corners=False).clamp(0, 1).numpy()
        b = np.roll(a, (5, -7), (2, 3))
        x = np.concatenate([a, b, np.full((1, 1, h, w), 0.5, np.float32)], 1)
        with torch.no_grad():
            want = net(torch.from_numpy(x)).numpy()
        got = sess.run(None, {"input": x})[0]
        line = f"{h}x{w}: max |onnx - torch| = {np.abs(got - want).max():.2e}"
        if ref is not None:
            line += f", max |onnx - reference| = {np.abs(got - ref.run(None, {'input': x})[0]).max():.2e}"
        print(line)
        if np.abs(got - want).max() > 1e-3:
            sys.exit("ONNX output diverges from PyTorch")

    data = args.out.read_bytes()
    entry = {
        "id": "interpolate",
        "name": "Frame interpolation",
        "role": "interpolate",
        "description": "RIFE v4.26 estimates the motion between two video frames and builds the frame halfway between "
                       "them, for Smooth motion (2× frame rate).",
        "scale": 1,
        "file": args.out.name,
        "size": len(data),
        "sha256": sha256(data),
        "license": "MIT",
        "author": "Zhewei Huang et al. (RIFE, Practical-RIFE)",
        "source": {
            "url": "https://github.com/hzwer/Practical-RIFE",
            "revision": "v4.26 (2024-09-21)",
            "sha256": ZIP_SHA256,
        },
    }
    print(json.dumps(entry, indent=2))
    if args.manifest:
        path = ROOT / "models" / "manifest.json"
        manifest = json.loads(path.read_text())
        manifest["tools"] = [t for t in manifest["tools"] if t["id"] != "interpolate"] + [entry]
        path.write_text(json.dumps(manifest, indent=2) + "\n", newline="\n")  # LF on Windows too
        print(f"updated {path}")


if __name__ == "__main__":
    main()
