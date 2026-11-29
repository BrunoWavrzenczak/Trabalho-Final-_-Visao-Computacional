"""Build 2x4 visual comparison panels (Original + 6 models) and summary CSV from output/<model>/."""

from __future__ import annotations

import csv

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from common_eval import ANIMALS_PT, IMG_DIR, OUTPUT_ROOT

MODELS: list[tuple[str, str]] = [
    ("birefnet_cod", "BiRefNet-COD\n(Transformer COD)"),
    ("camodiffusion", "CamoDiffusion\n(Diffusion COD)"),
    ("sinet_v2", "SINet-V2\n(CNN COD)"),
    ("rmbg_isnet", "RMBG-1.4 / IS-Net\n(CNN Saliente)"),
    ("vmamba_s", "VMamba-S\n(SSM / ADE20K)"),
    ("sam2", "SAM 2.1\n(Foundation ViT)"),
]

IMAGE_ORDER = [
    "jubba_022",
    "jubba_090",
    "jubba_091",
    "jubba_092",
    "jubba_094",
    "jubba_098",
    "cod10k_0139",
    "cod10k_0786",
]


def load_model_metrics() -> dict[tuple[str, str], dict[str, str]]:
    metrics: dict[tuple[str, str], dict[str, str]] = {}
    for model_key, _ in MODELS:
        csv_path = OUTPUT_ROOT / model_key / "results.csv"
        with csv_path.open("r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                metrics[(model_key, row["stem"])] = row
    return metrics


def main() -> None:
    metrics = load_model_metrics()
    panel_dir = OUTPUT_ROOT / "panels"
    panel_dir.mkdir(parents=True, exist_ok=True)

    for stem in IMAGE_ORDER:
        orig_img = np.asarray(Image.open(IMG_DIR / f"{stem}.jpg").convert("RGB"))
        h, w = orig_img.shape[:2]
        aspect = w / h

        fig_w = 16.0
        cell_h = (fig_w / 4.0) / aspect
        fig_h = max(6.2, cell_h * 2.0 + 1.4)

        fig, axes = plt.subplots(2, 4, figsize=(fig_w, fig_h), dpi=170)
        fig.patch.set_facecolor("white")

        axes[0, 0].imshow(orig_img)
        axes[0, 0].set_title(f"Original\n{ANIMALS_PT.get(stem, stem)} ({stem})", fontsize=10, fontweight="bold", pad=5)
        axes[0, 0].axis("off")

        positions = [(0, 1), (0, 2), (0, 3), (1, 0), (1, 1), (1, 2)]
        for (r, c), (model_key, label) in zip(positions, MODELS):
            det_path = OUTPUT_ROOT / model_key / "detected" / f"{stem}_detected.jpg"
            det_img = np.asarray(Image.open(det_path).convert("RGB"))
            row = metrics[(model_key, stem)]
            t_s = float(row["inference_time_s"])
            area_pct = float(row["pred_area_pct"])
            iou_str = row["iou"]
            subtitle = f"Tempo: {t_s:.2f} s | Área: {area_pct:.1f}%"
            if iou_str not in ("nan", "NaN", ""):
                subtitle += f" | IoU: {float(iou_str):.2f}"

            axes[r, c].imshow(det_img)
            axes[r, c].set_title(f"{label}\n{subtitle}", fontsize=9.5, fontweight="bold", color="#0B5345", pad=5)
            axes[r, c].axis("off")

        # Leave bottom-right cell blank cleanly
        axes[1, 3].axis("off")

        plt.tight_layout(pad=1.0)
        out_path = panel_dir / f"{stem}_panel.jpg"
        fig.savefig(out_path, bbox_inches="tight", dpi=150, pil_kwargs={"quality": 90})
        plt.close(fig)
        print(f"Saved panel: {out_path}")

    summary_path = OUTPUT_ROOT / "summary_6models.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["model", "mean_time_s", "cod10k_mean_iou", "cod10k_mean_dice", "detected_count"])
        for model_key, _ in MODELS:
            rows = [metrics[(model_key, s)] for s in IMAGE_ORDER]
            mean_t = float(np.mean([float(r["inference_time_s"]) for r in rows]))
            ious = [float(r["iou"]) for r in rows if r["iou"] not in ("nan", "NaN", "")]
            dices = [float(r["dice"]) for r in rows if r["dice"] not in ("nan", "NaN", "")]
            det_cnt = sum(1 for r in rows if float(r["pred_area_pct"]) > 0.0)
            writer.writerow([
                model_key,
                f"{mean_t:.3f}",
                f"{np.mean(ious):.4f}" if ious else "nan",
                f"{np.mean(dices):.4f}" if dices else "nan",
                f"{det_cnt}/{len(rows)}",
            ])
    print(f"Saved summary: {summary_path}")


if __name__ == "__main__":
    main()
