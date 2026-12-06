"""Write the trained checkpoint + model_config.json that the SolarGuard web app loads (no PyTorch import here)."""
from __future__ import annotations

import json
from pathlib import Path

from . import labels as L


def build_app_config(model_name: str, checkpoint_rel: str, backbone: str, input_size: int = 224,
                     mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225), notes: str | None = None) -> dict:
    target_layer = "layer4" if backbone.startswith("resnet") else "features.8"
    return {
        "model_name": model_name,
        "checkpoint": checkpoint_rel,
        "architecture": f"multitask_{backbone}",
        "input_size": [input_size, input_size],
        "input_channels": 3,
        "mean": list(mean),
        "std": list(std),
        "heads": {
            "defect": {"classes": [
                {"name": n, "is_normal": i == L.CLS_NORMAL,
                 "description": ("Electroluminescence cell" if i == L.CLS_EL_DEFECT else
                                 "Infrared thermal anomaly" if i >= L.IR_CLS_OFFSET else "No defect (EL or IR)")}
                for i, n in enumerate(L.CLS_NAMES)]},
            "severity": {"classes": [
                {"name": n, "tier": t, "dataset_label": d}
                for n, t, d in zip(L.SEV_NAMES, L.SEV_TIERS, L.SEV_DATASET_LABELS)]},
        },
        # Severity was trained and validated on EL cells only; the app hides it for infrared findings.
        "severity_applies_to_defect_classes": L.SEVERITY_VALID_CLASSES,
        "gradcam": {"enabled": True, "method": "gradcam", "target_layer": target_layer, "target_head": "defect"},
        "notes": notes or (f"Shared {backbone} backbone trained on ELPV (EL) + InfraredSolarModules (IR). Severity labels exist only "
                           "for EL (dataset-derived from ELPV defect probability), so severity is shown for EL images only."),
    }


def write_app_files(project_root: str | Path, config: dict) -> Path:
    cfg_path = Path(project_root) / "model" / "model_config.json"
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
    return cfg_path
