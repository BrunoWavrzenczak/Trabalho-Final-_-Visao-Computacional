"""Run SAM 2.1 (Generalist Foundation Model, zero-shot mask generation) and save outputs to output/sam2/."""

from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import gc
import time

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import pipeline

from common_eval import get_device, run_benchmark, sync_device

MODEL_KEY = "sam2"
MODEL_TITLE = "SAM 2.1 (Foundation ViT)"
MODEL_ID = "facebook/sam2.1-hiera-small"
MAX_MASK_SIDE = 1280  # Avoid MPS OOM during filter_masks on multi-megapixel images (encoder is 1024x1024)


def select_foreground_mask(masks: list[np.ndarray], scores: list[float], orig_rgb: np.ndarray) -> np.ndarray:
    """Select the most plausible foreground object mask without using ground truth."""
    h, w = orig_rgb.shape[:2]
    total_px = float(h * w)
    best_mask = np.zeros((h, w), dtype=np.float32)
    best_score = -1.0

    for mask_raw, score in zip(masks, scores):
        mask = np.asarray(mask_raw, dtype=bool)
        area_pct = float(mask.sum()) / total_px
        if area_pct < 0.001 or area_pct > 0.35:
            continue

        # Reject solid black letterbox regions
        region = orig_rgb[mask]
        if region.mean() < 15.0 and region.std() < 10.0:
            continue

        # Reject background masks spanning >= 3 borders
        borders_touched = int(mask[0, :].any()) + int(mask[-1, :].any()) + int(mask[:, 0].any()) + int(mask[:, -1].any())
        if borders_touched >= 3:
            continue

        if float(score) > best_score:
            best_score = float(score)
            best_mask = mask.astype(np.float32)

    return best_mask


def build_predictor():
    """Load SAM 2.1, warm up MPS/CUDA, and return (model_key, model_title, predict_fn)."""
    device = get_device()
    print(f"Loading {MODEL_ID} on device={device}...")
    generator = pipeline("mask-generation", model=MODEL_ID, device=device)

    # Warmup
    dummy_img = Image.new("RGB", (256, 256), (128, 128, 128))
    _ = generator(dummy_img, points_per_batch=32)
    sync_device(device)

    def predict(pil_img: Image.Image, orig_rgb: np.ndarray) -> tuple[np.ndarray, float]:
        orig_h, orig_w = orig_rgb.shape[:2]
        work_pil = pil_img
        work_rgb = orig_rgb
        if max(orig_h, orig_w) > MAX_MASK_SIDE:
            scale = MAX_MASK_SIDE / float(max(orig_h, orig_w))
            new_w = max(1, int(round(orig_w * scale)))
            new_h = max(1, int(round(orig_h * scale)))
            work_pil = pil_img.resize((new_w, new_h), Image.BILINEAR)
            work_rgb = np.asarray(work_pil)

        sync_device(device)
        t0 = time.perf_counter()
        out = generator(work_pil, points_per_batch=64)
        sync_device(device)
        t1 = time.perf_counter()

        masks = out.get("masks", [])
        scores = [float(s) for s in out.get("scores", [])]
        prob_work = select_foreground_mask(masks, scores, work_rgb)
        if work_rgb is not orig_rgb:
            prob_full = cv2.resize(prob_work, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)
        else:
            prob_full = prob_work
        del out, masks
        if device == "mps":
            torch.mps.empty_cache()
        gc.collect()
        return prob_full, t1 - t0

    return MODEL_KEY, MODEL_TITLE, predict


def main() -> None:
    model_key, model_title, predict = build_predictor()
    run_benchmark(model_key, model_title, predict, threshold=0.5)


if __name__ == "__main__":
    main()
