"""Slice the shared classification head down to ONE modality for the SolarGuard website (NumPy)."""
from __future__ import annotations

import numpy as np

from .labels import CLASS_NAMES, VALID_CLASSES, MODALITY_NAMES


def slice_linear(weight: np.ndarray, bias: np.ndarray, keep: list[int]):
    keep = list(keep)
    return weight[keep].copy(), bias[keep].copy()


def display_name(class_name: str) -> str:
    return class_name.split(":", 1)[1] if class_name.startswith("IR:") else class_name


def website_config(modality: int, checkpoint: str, model_name: str, arch: str = "multitask_resnet50", input_size: int = 224,
                   mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225), ir_severity_note: bool = False) -> dict:
    keep = VALID_CLASSES[modality]
    defect_classes = []
    for i in keep:
        item = {"name": display_name(CLASS_NAMES[i])}
        if i == 0:
            item["is_normal"] = True
        defect_classes.append(item)
    severity_classes = [
        {"name": "No severity", "tier": "normal"},
        {"name": "Mild", "tier": "mild"},
        {"name": "Moderate", "tier": "moderate"},
        {"name": "Critical", "tier": "critical"},
    ]
    notes = f"Exported from the shared-backbone multi-task model for the {MODALITY_NAMES[modality]} modality."
    if modality == 1 and ir_severity_note:
        notes += " IR severity labels are rule-derived (weak labels), not measured; treat as an indicative priority."
    if modality == 0:
        notes += " EL severity comes from the ELPV defect-probability annotation (dataset-derived, not a physical measurement)."
    return {
        "model_name": model_name, "checkpoint": checkpoint, "architecture": arch,
        "input_size": [input_size, input_size], "input_channels": 3,
        "mean": list(mean), "std": list(std),
        "heads": {"defect": {"classes": defect_classes}, "severity": {"classes": severity_classes}},
        "gradcam": {"enabled": True, "method": "gradcam", "target_layer": "layer4", "target_head": "defect"},
        "notes": notes,
    }
