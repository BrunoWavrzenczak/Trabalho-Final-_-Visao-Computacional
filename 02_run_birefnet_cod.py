"""Run BiRefNet-COD (Transformer COD specialist) and save outputs to output/birefnet_cod/."""

from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import time

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import transforms
from transformers import AutoModelForImageSegmentation

from common_eval import get_device, run_benchmark, sync_device

MODEL_KEY = "birefnet_cod"
MODEL_TITLE = "BiRefNet-COD (Transformer)"
MODEL_ID = "ZhengPeng7/BiRefNet-COD"
INPUT_RESOLUTION = (1024, 1024)


def build_predictor():
    """Load BiRefNet-COD, warm up MPS/CUDA, and return (model_key, model_title, predict_fn)."""
    device = get_device()
    print(f"Loading {MODEL_ID} on device={device}...")
    model = AutoModelForImageSegmentation.from_pretrained(MODEL_ID, trust_remote_code=True)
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
            preds = model(inp)[-1].sigmoid()
            sync_device(device)
            prob_small = preds[0, 0].detach().cpu().numpy()
        prob_full = cv2.resize(prob_small, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
        t1 = time.perf_counter()
        return prob_full, t1 - t0

    return MODEL_KEY, MODEL_TITLE, predict


def main() -> None:
    model_key, model_title, predict = build_predictor()
    run_benchmark(model_key, model_title, predict, threshold=0.5)


if __name__ == "__main__":
    main()
