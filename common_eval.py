"""Shared evaluation, overlay rendering, and CSV export helpers for COD models."""

from __future__ import annotations

import csv
import shutil
from pathlib import Path
from typing import Callable

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image


BASE_DIR = Path(__file__).parent
IMG_DIR = BASE_DIR / "data" / "sample" / "images"
MASK_DIR = BASE_DIR / "data" / "sample" / "masks"
OUTPUT_ROOT = BASE_DIR / "output"

ANIMALS_PT: dict[str, str] = {
    "jubba_022": "Coiote",
    "jubba_090": "Perereca / Rã-de-árvore",
    "jubba_091": "Leopardo-das-neves",
    "jubba_092": "Pika",
    "jubba_094": "Bacurau / Noitibó",
    "jubba_098": "Mariposa",
    "cod10k_0139": "Peixe-agulha",
    "cod10k_0786": "Pessoa camuflada (Soldado)",
}


def get_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def sync_device(device: str) -> None:
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def postprocess_mask(prob_mask: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    """Binarize probability map and remove tiny spurious connected components (<0.05% of image)."""
    binary = (prob_mask >= threshold).astype(np.uint8)
    h, w = binary.shape
    min_area = max(32, int(0.0005 * h * w))
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)

    clean_mask = np.zeros_like(binary)
    kept = False
    for label_id in range(1, num_labels):
        area = int(stats[label_id, cv2.CC_STAT_AREA])
        if area >= min_area:
            clean_mask[labels == label_id] = 1
            kept = True

    if not kept and binary.any():
        clean_mask = binary
    return clean_mask


def compute_mask_metrics(pred_bin: np.ndarray, gt_bin: np.ndarray) -> tuple[float, float]:
    """Return (IoU, Dice) between two uint8 binary masks."""
    inter = int((pred_bin & gt_bin).sum())
    union = int((pred_bin | gt_bin).sum())
    iou = inter / union if union > 0 else 1.0
    denom = int(pred_bin.sum() + gt_bin.sum())
    dice = (2.0 * inter / denom) if denom > 0 else 1.0
    return iou, dice


def render_detection_overlay(
    image_rgb: np.ndarray,
    prob_mask: np.ndarray,
    threshold: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Highlight detected camouflaged animal with dimmed background and green contour (no bounding boxes)."""
    clean_mask = postprocess_mask(prob_mask, threshold=threshold)
    h, w = clean_mask.shape

    overlay = image_rgb.astype(np.float32).copy()
    overlay[clean_mask == 0] *= 0.58

    tint = np.array([0.0, 230.0, 140.0], dtype=np.float32)
    fg_mask = clean_mask == 1
    overlay[fg_mask] = 0.72 * overlay[fg_mask] + 0.28 * tint
    vis = np.clip(overlay, 0, 255).astype(np.uint8)

    contours, _ = cv2.findContours(clean_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    thickness = max(2, int(round(min(h, w) / 260)))
    cv2.drawContours(vis, contours, -1, (0, 255, 140), thickness=thickness)

    return vis, clean_mask


def save_side_by_side(
    orig_rgb: np.ndarray,
    det_rgb: np.ndarray,
    elapsed_s: float,
    model_title: str,
    out_path: Path,
) -> None:
    """Save original vs detected comparison image with detection time banner on top."""
    h, w, _ = orig_rgb.shape
    aspect = w / h
    fig_w = 11.5
    fig_h = max(3.6, (fig_w / 2.0) / aspect + 1.0)

    fig, axes = plt.subplots(1, 2, figsize=(fig_w, fig_h), dpi=180)
    fig.patch.set_facecolor("white")

    axes[0].imshow(orig_rgb)
    axes[0].set_title("Imagem Original", fontsize=11, fontweight="bold", pad=6)
    axes[0].axis("off")

    axes[1].imshow(det_rgb)
    axes[1].set_title(f"Detectada ({model_title})", fontsize=11, fontweight="bold", pad=6)
    axes[1].axis("off")

    fig.suptitle(
        f"{model_title} — Tempo de detecção: {elapsed_s:.2f} s",
        fontsize=13,
        fontweight="bold",
        color="#0B5345",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, bbox_inches="tight", dpi=150, pil_kwargs={"quality": 90})
    plt.close(fig)


def run_benchmark(
    model_key: str,
    model_title: str,
    predict_fn: Callable[[Image.Image, np.ndarray], tuple[np.ndarray, float]],
    threshold: float = 0.5,
) -> Path:
    """Run inference across all sample images and save outputs under output/<model_key>/."""
    model_dir = OUTPUT_ROOT / model_key
    detected_dir = model_dir / "detected"
    compare_dir = model_dir / "comparisons"
    mask_dir = model_dir / "masks"
    csv_path = model_dir / "results.csv"

    for d in (detected_dir, compare_dir, mask_dir):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)

    image_paths = sorted(IMG_DIR.glob("*.jpg"))
    if not image_paths:
        raise FileNotFoundError(f"No sample images found in {IMG_DIR}. Run 01_extract_samples.py first.")

    rows: list[dict[str, object]] = []
    for img_path in image_paths:
        pil_img = Image.open(img_path).convert("RGB")
        orig_rgb = np.asarray(pil_img)
        orig_h, orig_w = orig_rgb.shape[:2]

        prob_full, elapsed_s = predict_fn(pil_img, orig_rgb)
        if prob_full.shape != (orig_h, orig_w):
            prob_full = cv2.resize(prob_full.astype(np.float32), (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)

        det_rgb, pred_bin = render_detection_overlay(orig_rgb, prob_full, threshold=threshold)

        stem = img_path.stem
        Image.fromarray(det_rgb).save(detected_dir / f"{stem}_detected.jpg", quality=92)
        Image.fromarray((pred_bin * 255).astype(np.uint8)).save(mask_dir / f"{stem}.png")
        save_side_by_side(orig_rgb, det_rgb, elapsed_s, model_title, compare_dir / f"{stem}_compare.jpg")

        gt_path = MASK_DIR / f"{stem}.png"
        iou = float("nan")
        dice = float("nan")
        gt_area_pct = float("nan")
        if gt_path.exists():
            gt_bin = (np.asarray(Image.open(gt_path).convert("L")) > 127).astype(np.uint8)
            iou, dice = compute_mask_metrics(pred_bin, gt_bin)
            gt_area_pct = 100.0 * float(gt_bin.mean())

        pred_area_pct = 100.0 * float(pred_bin.mean())
        rows.append({
            "model": model_key,
            "image": img_path.name,
            "stem": stem,
            "animal": ANIMALS_PT.get(stem, stem),
            "width": orig_w,
            "height": orig_h,
            "inference_time_s": round(elapsed_s, 4),
            "gt_area_pct": round(gt_area_pct, 2),
            "pred_area_pct": round(pred_area_pct, 2),
            "iou": round(iou, 4),
            "dice": round(dice, 4),
        })
        print(
            f"[{model_key}] {stem}: time={elapsed_s:.2f}s | pred_area={pred_area_pct:.2f}% | "
            f"IoU={iou:.3f} | Dice={dice:.3f}"
        )

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    mean_time = float(np.mean([r["inference_time_s"] for r in rows]))
    mean_iou = float(np.nanmean([r["iou"] for r in rows]))
    print(f"\n[{model_key}] Processed {len(rows)} images | Mean time: {mean_time:.2f}s | Mean IoU: {mean_iou:.3f}")
    print(f"Saved results to {csv_path}")
    return csv_path
