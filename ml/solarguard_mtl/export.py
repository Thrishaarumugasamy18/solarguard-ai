"""Export the trained shared-backbone model to the SolarGuard AI website.

The website's classifier has ONE defect head per loaded model, so the unified 13-way head is sliced
down to the classes that exist for one modality (EL: Normal + EL-Defective; IR: Normal + 11 anomalies).
Backbone and severity head are copied unchanged. Slicing only drops logits that were masked to -inf
for that modality anyway, so predictions are identical to the notebook's.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from . import labels as L
from .head_slicing import slice_linear, website_config

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def export_for_website(model, modality: int, name: str, project_root: Path = PROJECT_ROOT, ir_severity_note: bool = True) -> dict:
    tag = L.MODALITY_NAMES[modality].lower()
    ckpt_rel = f"model/checkpoints/solar_multitask_{tag}.pth"
    cfg_rel = f"model/model_config.{tag}.json"
    (project_root / "model" / "checkpoints").mkdir(parents=True, exist_ok=True)

    sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    w, b = slice_linear(sd["defect_head.weight"].numpy(), sd["defect_head.bias"].numpy(), L.VALID_CLASSES[modality])
    out = {k: v for k, v in sd.items() if k.startswith("backbone.") or k.startswith("severity_head.")}
    out["defect_head.weight"], out["defect_head.bias"] = torch.from_numpy(w), torch.from_numpy(b)
    torch.save(out, project_root / ckpt_rel)

    cfg = website_config(modality, ckpt_rel, f"{name} ({L.MODALITY_NAMES[modality]})", ir_severity_note=ir_severity_note)
    (project_root / cfg_rel).write_text(json.dumps(cfg, indent=2))
    return {"checkpoint": ckpt_rel, "config": cfg_rel, "n_defect_classes": len(L.VALID_CLASSES[modality])}


def verify_with_website_backend(export: dict, notebook_probs: np.ndarray, image_path: str, project_root: Path = PROJECT_ROOT, atol: float = 0.03) -> dict:
    """Load the export with the website's OWN ModelService and compare its defect probabilities with the notebook's
    (masked softmax restricted to this modality's classes). Raises AssertionError on mismatch."""
    import sys
    sys.path.insert(0, str(project_root / "backend"))
    from PIL import Image
    from app.services.model_service import ModelService
    from app.utils.images import make_display_image
    svc = ModelService(project_root / export["config"])
    svc.load()
    assert svc.ready, f"website backend could not load the export: {svc.message}"
    img = Image.open(image_path)
    res = svc.infer(img, np.asarray(make_display_image(img)))
    web = np.array([p["probability"] for p in res.heads["defect"].probabilities])
    diff = float(np.abs(web - notebook_probs).max())
    assert diff <= atol, f"website and notebook probabilities differ by {diff:.4f} (> {atol})"
    return {"max_abs_diff": diff, "web_prediction": res.heads["defect"].class_name, "gradcam_available": res.gradcam.available}
