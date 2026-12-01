"""Evaluate all 6 segmentation models on 100 deterministic COD10K test images from data/cod10k_test_0.parquet."""

from __future__ import annotations

import argparse
import csv
import importlib
import io
import random
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq
from PIL import Image

from common_eval import BASE_DIR, OUTPUT_ROOT, compute_mask_metrics, postprocess_mask

PARQUET_PATH = BASE_DIR / "data" / "cod10k_test_0.parquet"
OUT_DIR = OUTPUT_ROOT / "cod10k_100"
SUMMARY_PATH = OUTPUT_ROOT / "cod10k_100_summary.csv"

SEED = 42
SAMPLE_SIZE = 100

MODEL_MODULES: dict[str, str] = {
    "birefnet_cod": "02_run_birefnet_cod",
    "camodiffusion": "04_run_camodiffusion",
    "sinet_v2": "03_run_sinet_v2",
    "rmbg_isnet": "06_run_rmbg_isnet",
    "vmamba_s": "07_run_vmamba_s",
    "sam2": "05_run_sam2",
}


def sample_cod10k_indices(total_rows: int, n: int = SAMPLE_SIZE, seed: int = SEED) -> list[int]:
    """Return deterministic sorted sample of parquet row indices."""
    rng = random.Random(seed)
    return sorted(rng.sample(range(total_rows), min(n, total_rows)))


def eval_single_model(model_key: str) -> Path:
    """Load one model via its script's build_predictor() and evaluate on 100 COD10K images."""
    if model_key not in MODEL_MODULES:
        raise ValueError(f"Unknown model key: {model_key}. Valid: {list(MODEL_MODULES)}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    mod = importlib.import_module(MODEL_MODULES[model_key])
    key, _title, predict_fn = mod.build_predictor()

    table = pq.read_table(PARQUET_PATH)
    indices = sample_cod10k_indices(table.num_rows)
    img_col = table["image"]
    mask_col = table["mask"]

    rows: list[dict[str, object]] = []
    for step, idx in enumerate(indices, start=1):
        img_bytes = img_col[idx].as_py()["bytes"]
        mask_bytes = mask_col[idx].as_py()["bytes"]

        pil_img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        orig_rgb = np.asarray(pil_img)
        orig_h, orig_w = orig_rgb.shape[:2]

        gt_pil = Image.open(io.BytesIO(mask_bytes)).convert("L")
        gt_bin = (np.asarray(gt_pil) > 127).astype(np.uint8)
        if gt_bin.shape != (orig_h, orig_w):
            gt_bin = (cv2.resize(gt_bin, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST) > 0).astype(np.uint8)

        prob_full, elapsed_s = predict_fn(pil_img, orig_rgb)
        if prob_full.shape != (orig_h, orig_w):
            prob_full = cv2.resize(prob_full.astype(np.float32), (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)

        pred_bin = postprocess_mask(prob_full, threshold=0.5)
        iou, dice = compute_mask_metrics(pred_bin, gt_bin)

        rows.append({
            "model": key,
            "parquet_idx": idx,
            "width": orig_w,
            "height": orig_h,
            "inference_time_s": round(elapsed_s, 4),
            "gt_area_pct": round(100.0 * float(gt_bin.mean()), 2),
            "pred_area_pct": round(100.0 * float(pred_bin.mean()), 2),
            "iou": round(iou, 4),
            "dice": round(dice, 4),
        })

        if step % 10 == 0 or step == len(indices):
            csv_path = OUT_DIR / f"{key}.csv"
            with csv_path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                writer.writeheader()
                writer.writerows(rows)
            mean_t = float(np.mean([r["inference_time_s"] for r in rows]))
            mean_iou = float(np.mean([r["iou"] for r in rows]))
            mean_dice = float(np.mean([r["dice"] for r in rows]))
            print(
                f"[{key}] {step:3d}/{len(indices)} | "
                f"mean_time={mean_t:.3f}s | mean_IoU={mean_iou:.4f} | mean_Dice={mean_dice:.4f}",
                flush=True,
            )

    csv_path = OUT_DIR / f"{key}.csv"
    print(f"[{key}] Saved {len(rows)} rows to {csv_path}", flush=True)
    return csv_path


def write_summary() -> None:
    """Aggregate available per-model CSVs under output/cod10k_100/ into summary CSV."""
    summary_rows: list[dict[str, object]] = []
    for model_key in MODEL_MODULES:
        csv_path = OUT_DIR / f"{model_key}.csv"
        if not csv_path.exists():
            continue
        with csv_path.open("r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        if not rows:
            continue
        times = [float(r["inference_time_s"]) for r in rows]
        ious = [float(r["iou"]) for r in rows]
        dices = [float(r["dice"]) for r in rows]
        det_cnt = sum(1 for r in rows if float(r["pred_area_pct"]) > 0.0)
        summary_rows.append({
            "model": model_key,
            "num_images": len(rows),
            "mean_time_s": f"{np.mean(times):.3f}",
            "mean_iou": f"{np.mean(ious):.4f}",
            "mean_dice": f"{np.mean(dices):.4f}",
            "detected_count": f"{det_cnt}/{len(rows)}",
        })

    if not summary_rows:
        return

    with SUMMARY_PATH.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)
    print(f"\nSaved summary to {SUMMARY_PATH}")
    for r in summary_rows:
        print(
            f"  {r['model']:15s} | n={r['num_images']} | time={r['mean_time_s']}s | "
            f"IoU={r['mean_iou']} | Dice={r['mean_dice']} | det={r['detected_count']}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark 6 models on 100 COD10K images.")
    parser.add_argument("--single-model", type=str, default=None, help="Run only one model in this process.")
    parser.add_argument(
        "--models",
        type=str,
        default=",".join(MODEL_MODULES.keys()),
        help="Comma-separated model keys to run sequentially in isolated subprocesses.",
    )
    args = parser.parse_args()

    if args.single_model:
        eval_single_model(args.single_model)
        write_summary()
        return

    selected = [m.strip() for m in args.models.split(",") if m.strip()]
    for model_key in selected:
        if model_key not in MODEL_MODULES:
            raise ValueError(f"Unknown model key: {model_key}. Valid: {list(MODEL_MODULES)}")
        print(f"\n=== Running {model_key} on {SAMPLE_SIZE} COD10K images ===", flush=True)
        subprocess.run([sys.executable, __file__, "--single-model", model_key], check=True)

    write_summary()


if __name__ == "__main__":
    main()
