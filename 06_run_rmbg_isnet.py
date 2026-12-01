"""Run BRIA RMBG-1.4 / IS-Net (Salient Object CNN) and save outputs to output/rmbg_isnet/."""

from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import importlib.util
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from PIL import Image
from safetensors.torch import load_file
from torchvision.transforms.functional import normalize

from common_eval import get_device, run_benchmark, sync_device

MODEL_KEY = "rmbg_isnet"
MODEL_TITLE = "IS-Net / RMBG-1.4 (CNN Saliente)"
MODEL_ID = "briaai/RMBG-1.4"
INPUT_RESOLUTION = (1024, 1024)


def load_bria_rmbg() -> torch.nn.Module:
    cfg_path = Path(hf_hub_download(MODEL_ID, "MyConfig.py"))
    py_path = Path(hf_hub_download(MODEL_ID, "briarmbg.py"))
    weights_path = Path(hf_hub_download(MODEL_ID, "model.safetensors"))

    pkg_name = "bria_rmbg_pkg"
    pkg = types.ModuleType(pkg_name)
    pkg.__path__ = [str(py_path.parent)]
    sys.modules[pkg_name] = pkg

    for mod_name, path in ((f"{pkg_name}.MyConfig", cfg_path), (f"{pkg_name}.briarmbg", py_path)):
        spec = importlib.util.spec_from_file_location(mod_name, path)
        mod = importlib.util.module_from_spec(spec)
        mod.__package__ = pkg_name
        sys.modules[mod_name] = mod
        spec.loader.exec_module(mod)

    briarmbg_mod = sys.modules[f"{pkg_name}.briarmbg"]
    model = briarmbg_mod.BriaRMBG()
    model.load_state_dict(load_file(str(weights_path)))
    return model


def build_predictor():
    """Load RMBG-1.4, warm up MPS/CUDA, and return (model_key, model_title, predict_fn)."""
    device = get_device()
    print(f"Loading {MODEL_ID} on device={device}...")
    model = load_bria_rmbg()
    model.to(device).eval()

    with torch.no_grad():
        dummy = torch.zeros(1, 3, *INPUT_RESOLUTION, device=device)
        _ = model(dummy)
        sync_device(device)

    def predict(_pil_img: Image.Image, orig_rgb: np.ndarray) -> tuple[np.ndarray, float]:
        orig_h, orig_w = orig_rgb.shape[:2]
        im_t = torch.tensor(orig_rgb, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0)
        im_t = F.interpolate(im_t, size=list(INPUT_RESOLUTION), mode="bilinear", align_corners=False)
        inp = normalize(im_t / 255.0, [0.5, 0.5, 0.5], [1.0, 1.0, 1.0]).to(device)

        sync_device(device)
        t0 = time.perf_counter()
        with torch.no_grad():
            preds, _ = model(inp)
            res = F.interpolate(preds[0], size=(orig_h, orig_w), mode="bilinear", align_corners=False)
            sync_device(device)
            res_np = res[0, 0].detach().cpu().numpy()
        t1 = time.perf_counter()

        rmin, rmax = float(res_np.min()), float(res_np.max())
        prob_full = (res_np - rmin) / (rmax - rmin + 1e-8)
        return prob_full.astype(np.float32), t1 - t0

    return MODEL_KEY, MODEL_TITLE, predict


def main() -> None:
    model_key, model_title, predict = build_predictor()
    run_benchmark(model_key, model_title, predict, threshold=0.5)


if __name__ == "__main__":
    main()
