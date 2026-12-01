"""Run CamoDiffusion (Conditional DDPM COD specialist) and save outputs to output/camodiffusion/."""

from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import sys
import time
import types
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms

BASE_DIR = Path(__file__).parent

# Lightweight mmcv.cnn.ConvModule shim matching CamoDiffusion's checkpoint keys
if "mmcv" not in sys.modules:
    mmcv = types.ModuleType("mmcv")
    mmcv_cnn = types.ModuleType("mmcv.cnn")

    class ConvModule(nn.Module):
        def __init__(self, in_channels, out_channels, kernel_size, padding=0, stride=1, norm_cfg=None, **kwargs):
            super().__init__()
            self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=False)
            self.bn = nn.BatchNorm2d(out_channels)
            self.activate = nn.ReLU(inplace=True)

        def forward(self, x):
            return self.activate(self.bn(self.conv(x)))

    mmcv_cnn.ConvModule = ConvModule
    mmcv.cnn = mmcv_cnn
    sys.modules["mmcv"] = mmcv
    sys.modules["mmcv.cnn"] = mmcv_cnn

sys.path.insert(0, str(BASE_DIR / "third_party" / "CamoDiffusion"))
sys.path.insert(0, str(BASE_DIR / "third_party" / "CamoDiffusion" / "denoising-diffusion-pytorch"))

from model.SimpleDiffSef import CondGaussianDiffusion  # noqa: E402
from model.net import net  # noqa: E402

from common_eval import get_device, run_benchmark, sync_device  # noqa: E402

MODEL_KEY = "camodiffusion"
MODEL_TITLE = "CamoDiffusion (Diffusion)"
CKPT_PATH = BASE_DIR / "third_party" / "checkpoints" / "camodiffusion" / "model-best.pt"
INPUT_SIZE = 352


def build_predictor():
    """Load CamoDiffusion, warm up MPS/CUDA, and return (model_key, model_title, predict_fn)."""
    device = get_device()
    print(f"Loading CamoDiffusion on device={device}...")
    net._init_weights = lambda self: None
    base_net = net(class_num=1, mask_chans=1)
    diffusion = CondGaussianDiffusion(
        model=base_net,
        image_size=INPUT_SIZE,
        channels=1,
        cond_channels=3,
        noise_d=64,
        num_sample_steps=10,
        clip_sample_denoised=True,
        pred_objective="x0",
    )
    ckpt = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
    diffusion.load_state_dict(ckpt["model"], strict=False)
    diffusion.to(device).eval()

    preprocess = transforms.Compose([
        transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    torch.manual_seed(7)
    with torch.inference_mode():
        dummy = torch.zeros(1, 3, INPUT_SIZE, INPUT_SIZE, device=device)
        _ = diffusion.sample(dummy, verbose=False)
        sync_device(device)

    def predict(pil_img: Image.Image, orig_rgb: np.ndarray) -> tuple[np.ndarray, float]:
        orig_h, orig_w = orig_rgb.shape[:2]
        inp = preprocess(pil_img).unsqueeze(0).to(device)
        sync_device(device)
        t0 = time.perf_counter()
        with torch.inference_mode():
            pred = diffusion.sample(inp, verbose=False)
            sync_device(device)
            prob_small = pred[0, 0].detach().cpu().numpy()
        prob_full = cv2.resize(prob_small, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
        t1 = time.perf_counter()
        return np.clip(prob_full, 0.0, 1.0).astype(np.float32), t1 - t0

    return MODEL_KEY, MODEL_TITLE, predict


def main() -> None:
    model_key, model_title, predict = build_predictor()
    run_benchmark(model_key, model_title, predict, threshold=0.5)


if __name__ == "__main__":
    main()
