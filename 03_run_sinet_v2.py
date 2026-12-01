"""Run SINet-V2 (CNN COD specialist) and save outputs to output/sinet_v2/."""

from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

BASE_DIR = Path(__file__).parent
sys.path.insert(0, str(BASE_DIR / "third_party" / "SINet-V2"))

from lib.Network_Res2Net_GRA_NCD import Network  # noqa: E402

from common_eval import get_device, run_benchmark, sync_device  # noqa: E402

MODEL_KEY = "sinet_v2"
MODEL_TITLE = "SINet-V2 (CNN)"
CKPT_PATH = BASE_DIR / "third_party" / "checkpoints" / "sinet_v2_best.pth"
INPUT_RESOLUTION = (352, 352)


def build_predictor():
    """Load SINet-V2, warm up MPS/CUDA, and return (model_key, model_title, predict_fn)."""
    device = get_device()
    print(f"Loading SINet-V2 on device={device}...")
    model = Network(imagenet_pretrained=False)
    state = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
    model.load_state_dict(state)
    model.to(device).eval()

    preprocess = transforms.Compose([
        transforms.Resize(INPUT_RESOLUTION),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    with torch.no_grad():
        dummy = torch.zeros(1, 3, *INPUT_RESOLUTION, device=device)
        _ = model(dummy)[-1]
        sync_device(device)

    def predict(pil_img: Image.Image, orig_rgb: np.ndarray) -> tuple[np.ndarray, float]:
        orig_h, orig_w = orig_rgb.shape[:2]
        inp = preprocess(pil_img).unsqueeze(0).to(device)
        sync_device(device)
        t0 = time.perf_counter()
        with torch.no_grad():
            _, _, _, res2 = model(inp)
            prob_t = F.interpolate(res2, size=(orig_h, orig_w), mode="bilinear", align_corners=False)
            sync_device(device)
            prob_full = prob_t.sigmoid()[0, 0].detach().cpu().numpy()
        t1 = time.perf_counter()
        return prob_full.astype(np.float32), t1 - t0

    return MODEL_KEY, MODEL_TITLE, predict


def main() -> None:
    model_key, model_title, predict = build_predictor()
    run_benchmark(model_key, model_title, predict, threshold=0.5)


if __name__ == "__main__":
    main()
