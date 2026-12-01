"""Run VMamba-S + UPerNet (State Space Model, ADE20K semantic segmentation) and save outputs to output/vmamba_s/."""

from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import contextlib
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision  # import before stubbing triton
from PIL import Image
from torchvision import transforms

# Stub triton so VMamba's csm_triton/mamba2 imports cleanly on macOS without CUDA/Triton
class _StubObj:
    def __getattr__(self, name):
        return _StubObj()

    def __call__(self, *args, **kwargs):
        if len(args) == 1 and callable(args[0]) and not kwargs:
            return args[0]
        return lambda f: f


class _StubMod(types.ModuleType):
    def __getattr__(self, name):
        return _StubObj()


if "triton" not in sys.modules:
    _triton = _StubMod("triton")
    _triton.__version__ = "2.1.0"
    _triton.Config = lambda *a, **kw: None
    _triton_lang = _StubMod("triton.language")
    _triton_lang.dtype = object
    _triton_lang.tensor = object
    _triton_lang.constexpr = object
    _triton.language = _triton_lang
    sys.modules["triton"] = _triton
    sys.modules["triton.language"] = _triton_lang

# Allow csm_triton's `with torch.cuda.device(x.device):` to run on MPS/CPU
torch.cuda.device = lambda *_a, **_kw: contextlib.nullcontext()

BASE_DIR = Path(__file__).parent
sys.path.insert(0, str(BASE_DIR / "third_party" / "VMamba" / "classification"))

from models.vmamba import Backbone_VSSM  # noqa: E402

from common_eval import get_device, run_benchmark, sync_device  # noqa: E402

MODEL_KEY = "vmamba_s"
MODEL_TITLE = "VMamba-S (State Space Model)"
CKPT_PATH = BASE_DIR / "third_party" / "checkpoints" / "vmamba_s_ade20k.pth"
INPUT_RESOLUTION = (512, 512)

# ADE20K class indices from checkpoint meta: 12 = person, 126 = animal
ADE20K_PERSON_IDX = 12
ADE20K_ANIMAL_IDX = 126


class ConvBNReLU(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, k: int, padding: int = 0) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, k, padding=padding, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))


class UPerHead(nn.Module):
    def __init__(
        self,
        in_channels: tuple[int, ...] = (96, 192, 384, 768),
        channels: int = 512,
        num_classes: int = 150,
        pool_scales: tuple[int, ...] = (1, 2, 3, 6),
    ) -> None:
        super().__init__()
        self.psp_modules = nn.ModuleList([
            nn.Sequential(nn.AdaptiveAvgPool2d(s), ConvBNReLU(in_channels[-1], channels, 1))
            for s in pool_scales
        ])
        self.bottleneck = ConvBNReLU(in_channels[-1] + len(pool_scales) * channels, channels, 3, padding=1)
        self.lateral_convs = nn.ModuleList([ConvBNReLU(c, channels, 1) for c in in_channels[:-1]])
        self.fpn_convs = nn.ModuleList([ConvBNReLU(channels, channels, 3, padding=1) for _ in in_channels[:-1]])
        self.fpn_bottleneck = ConvBNReLU(len(in_channels) * channels, channels, 3, padding=1)
        self.conv_seg = nn.Conv2d(channels, num_classes, 1)

    def forward(self, inputs: list[torch.Tensor]) -> torch.Tensor:
        laterals = [lat(inputs[i]) for i, lat in enumerate(self.lateral_convs)]
        last = inputs[-1]
        psp_outs = [last]
        for m in self.psp_modules:
            pooled = m[0](last.cpu()).to(last.device) if last.device.type == "mps" else m[0](last)
            psp_outs.append(F.interpolate(m[1](pooled), size=last.shape[2:], mode="bilinear", align_corners=False))
        laterals.append(self.bottleneck(torch.cat(psp_outs, dim=1)))
        for i in range(len(laterals) - 1, 0, -1):
            laterals[i - 1] = laterals[i - 1] + F.interpolate(
                laterals[i], size=laterals[i - 1].shape[2:], mode="bilinear", align_corners=False
            )
        fpn_outs = [self.fpn_convs[i](laterals[i]) for i in range(len(laterals) - 1)] + [laterals[-1]]
        target = fpn_outs[0].shape[2:]
        for i in range(1, len(fpn_outs)):
            fpn_outs[i] = F.interpolate(fpn_outs[i], size=target, mode="bilinear", align_corners=False)
        out = self.fpn_bottleneck(torch.cat(fpn_outs, dim=1))
        return self.conv_seg(out)


class VMambaSeg(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.backbone = Backbone_VSSM(
            out_indices=(0, 1, 2, 3),
            pretrained=None,
            dims=96,
            depths=(2, 2, 15, 2),
            ssm_d_state=1,
            ssm_dt_rank="auto",
            ssm_ratio=2.0,
            ssm_conv=3,
            ssm_conv_bias=False,
            forward_type="v05_noz",
            mlp_ratio=4.0,
            downsample_version="v3",
            patchembed_version="v2",
            drop_path_rate=0.0,
            norm_layer="ln2d",
        )
        self.decode_head = UPerHead()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decode_head(self.backbone(x))


def build_predictor():
    """Load VMamba-S (ADE20K UPerNet), warm up MPS/CUDA, and return (model_key, model_title, predict_fn)."""
    device = get_device()
    print(f"Loading VMamba-S (ADE20K UPerNet) on device={device}...")
    model = VMambaSeg()
    ckpt = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)["state_dict"]
    filtered = {k: v for k, v in ckpt.items() if not k.startswith("auxiliary_head.")}
    model.load_state_dict(filtered, strict=True)
    model.to(device).eval()

    preprocess = transforms.Compose([
        transforms.Resize(INPUT_RESOLUTION),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    with torch.no_grad():
        dummy = torch.zeros(1, 3, *INPUT_RESOLUTION, device=device)
        _ = model(dummy)
        sync_device(device)

    def predict(pil_img: Image.Image, orig_rgb: np.ndarray) -> tuple[np.ndarray, float]:
        orig_h, orig_w = orig_rgb.shape[:2]
        inp = preprocess(pil_img).unsqueeze(0).to(device)
        sync_device(device)
        t0 = time.perf_counter()
        with torch.no_grad():
            logits = model(inp)
            logits_full = F.interpolate(logits, size=(orig_h, orig_w), mode="bilinear", align_corners=False)
            pred_cls = logits_full.argmax(dim=1)[0]
            target_mask = ((pred_cls == ADE20K_ANIMAL_IDX) | (pred_cls == ADE20K_PERSON_IDX)).float()
            sync_device(device)
            prob_full = target_mask.detach().cpu().numpy()
        t1 = time.perf_counter()
        return prob_full.astype(np.float32), t1 - t0

    return MODEL_KEY, MODEL_TITLE, predict


def main() -> None:
    model_key, model_title, predict = build_predictor()
    run_benchmark(model_key, model_title, predict, threshold=0.5)


if __name__ == "__main__":
    main()
