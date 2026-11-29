"""Extract the hardest camouflaged animal images from COD10K test shard using objective camouflage metrics."""

from __future__ import annotations

import io
import shutil
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq
from PIL import Image


PARQUET_PATH = Path(__file__).parent / "data" / "cod10k_test_0.parquet"
OUT_IMG_DIR = Path(__file__).parent / "data" / "sample" / "images"
OUT_MASK_DIR = Path(__file__).parent / "data" / "sample" / "masks"


def compute_local_lab_contrast(img_rgb: np.ndarray, mask_bin: np.ndarray) -> float:
    """Compute CIELAB color distance between the animal and its immediate surrounding ring."""
    lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))
    dilated = cv2.dilate(mask_bin, kernel, iterations=1)
    ring = (dilated > 0) & (mask_bin == 0)
    fg = mask_bin > 0
    if not fg.any() or not ring.any():
        return 999.0
    fg_mean = lab[fg].mean(axis=0)
    bg_mean = lab[ring].mean(axis=0)
    return float(np.linalg.norm(fg_mean - bg_mean))


def main(target_count: int = 12) -> None:
    if OUT_IMG_DIR.exists():
        shutil.rmtree(OUT_IMG_DIR)
    if OUT_MASK_DIR.exists():
        shutil.rmtree(OUT_MASK_DIR)
    OUT_IMG_DIR.mkdir(parents=True, exist_ok=True)
    OUT_MASK_DIR.mkdir(parents=True, exist_ok=True)

    table = pq.read_table(PARQUET_PATH)
    n_rows = table.num_rows
    img_col = table["image"]
    mask_col = table["mask"]

    candidates: list[tuple[float, int, Image.Image, Image.Image, float, float]] = []

    for idx in range(n_rows):
        img_bytes = img_col[idx].as_py()["bytes"]
        mask_bytes = mask_col[idx].as_py()["bytes"]

        img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        mask = Image.open(io.BytesIO(mask_bytes)).convert("L")

        w, h = img.size
        if min(w, h) < 400:
            continue

        mask_bin = (np.asarray(mask) > 127).astype(np.uint8)
        area_pct = 100.0 * float(mask_bin.mean())

        # Focus on small-to-medium targets (0.4% to 4.5% of image) that hide in large scenes
        if not (0.4 <= area_pct <= 4.5):
            continue

        img_rgb = np.asarray(img)
        lab_dist = compute_local_lab_contrast(img_rgb, mask_bin)
        # Difficulty score: lower CIELAB contrast + smaller area = harder for humans
        score = lab_dist + 2.5 * area_pct
        candidates.append((score, idx, img, mask, area_pct, lab_dist))

    candidates.sort(key=lambda x: x[0])
    selected = candidates[:target_count]

    for score, idx, img, mask, area_pct, lab_dist in selected:
        stem = f"cod10k_{idx:04d}"
        img.save(OUT_IMG_DIR / f"{stem}.jpg", quality=95)
        mask.save(OUT_MASK_DIR / f"{stem}.png")
        print(
            f"Saved {stem} ({img.size[0]}x{img.size[1]}, "
            f"gt_area={area_pct:.2f}%, lab_contrast={lab_dist:.1f}, score={score:.1f})"
        )

    print(f"Done. Extracted {len(selected)} hardest images to {OUT_IMG_DIR}")


if __name__ == "__main__":
    main()
