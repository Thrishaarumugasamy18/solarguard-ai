"""Model configuration: parsing and validation of ``model/model_config.json``.

This file is the single place that describes the *trained* model: its
architecture, preprocessing, output classes and Grad-CAM target layer.
Nothing here is guessed - if the config does not declare a head, that task is
reported as unsupported.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

VALID_TIERS = ("normal", "mild", "moderate", "critical")
HEAD_NAMES = ("defect", "severity")
BUILTIN_ARCHITECTURES = {
    "resnet18", "resnet34", "resnet50",
    "efficientnet_b0",
    "multitask_resnet18", "multitask_resnet34", "multitask_resnet50",
    "multitask_efficientnet_b0",
    "torchscript", "custom",
}


class ModelConfigError(ValueError):
    """Raised when model_config.json is malformed."""


@dataclass
class ClassSpec:
    name: str
    is_normal: bool = False            # defect head only
    tier: str | None = None            # severity head only (normal|mild|moderate|critical)
    dataset_label: str | None = None   # e.g. ELPV defect probability "0.3333"
    description: str | None = None


@dataclass
class HeadSpec:
    name: str                          # "defect" or "severity"
    classes: list[ClassSpec]


@dataclass
class GradcamSpec:
    enabled: bool = True
    target_layer: str = "layer4"
    method: str = "gradcam"            # gradcam | gradcampp
    target_head: str | None = None     # default: first available head


@dataclass
class ModelConfig:
    model_name: str
    checkpoint: str
    architecture: str
    heads: dict[str, HeadSpec]
    input_size: tuple[int, int] = (224, 224)   # (height, width)
    input_channels: int = 3
    mean: list[float] = field(default_factory=lambda: [0.485, 0.456, 0.406])
    std: list[float] = field(default_factory=lambda: [0.229, 0.224, 0.225])
    gradcam: GradcamSpec = field(default_factory=GradcamSpec)
    state_dict_key: str | None = None
    custom_module: str | None = None   # path to a .py file exposing build_model(config)
    notes: str | None = None
    # Optional: severity is only shown when the predicted defect class is in this list (e.g. severity was trained on
    # one image type only). For any other finding the app says severity was not validated instead of showing it.
    severity_applies_to_defect_classes: list[str] | None = None

    @property
    def multitask(self) -> bool:
        return len(self.heads) == 2


def _parse_classes(head_name: str, raw: Any) -> list[ClassSpec]:
    if not isinstance(raw, list) or len(raw) < 2:
        raise ModelConfigError(f"heads.{head_name}.classes must list at least 2 classes")
    out: list[ClassSpec] = []
    for i, item in enumerate(raw):
        if isinstance(item, str):
            item = {"name": item}
        if not isinstance(item, dict) or not item.get("name"):
            raise ModelConfigError(f"heads.{head_name}.classes[{i}] needs a 'name'")
        spec = ClassSpec(
            name=str(item["name"]),
            is_normal=bool(item.get("is_normal", False)),
            tier=item.get("tier"),
            dataset_label=None if item.get("dataset_label") is None else str(item["dataset_label"]),
            description=item.get("description"),
        )
        if head_name == "severity":
            if spec.tier not in VALID_TIERS:
                raise ModelConfigError(
                    f"heads.severity.classes[{i}] ('{spec.name}') needs 'tier' "
                    f"in {list(VALID_TIERS)}; the app never guesses a severity tier"
                )
        out.append(spec)
    if head_name == "defect" and not any(c.is_normal for c in out):
        raise ModelConfigError(
            "heads.defect.classes must mark the no-defect class with \"is_normal\": true"
        )
    return out


def parse_model_config(raw: dict[str, Any]) -> ModelConfig:
    if not isinstance(raw, dict):
        raise ModelConfigError("model_config.json must contain a JSON object")

    architecture = str(raw.get("architecture", "")).lower()
    if architecture not in BUILTIN_ARCHITECTURES:
        raise ModelConfigError(
            f"architecture '{architecture}' is not supported. "
            f"Use one of: {sorted(BUILTIN_ARCHITECTURES)}"
        )

    raw_heads = raw.get("heads")
    if not isinstance(raw_heads, dict) or not raw_heads:
        raise ModelConfigError("'heads' must declare at least one of: defect, severity")
    heads: dict[str, HeadSpec] = {}
    for name, body in raw_heads.items():
        if name not in HEAD_NAMES:
            raise ModelConfigError(f"unknown head '{name}'; allowed: {list(HEAD_NAMES)}")
        if not isinstance(body, dict):
            raise ModelConfigError(f"heads.{name} must be an object with 'classes'")
        heads[name] = HeadSpec(name=name, classes=_parse_classes(name, body.get("classes")))

    if architecture.startswith("multitask") and len(heads) != 2:
        raise ModelConfigError(
            "multitask architectures need both 'defect' and 'severity' heads declared"
        )
    if architecture in {"resnet18", "resnet34", "resnet50", "efficientnet_b0"} and len(heads) != 1:
        raise ModelConfigError(
            "single-head CNN architectures need exactly one head; "
            "use a multitask_* architecture for two heads"
        )

    size = raw.get("input_size", [224, 224])
    if (not isinstance(size, (list, tuple)) or len(size) != 2
            or not all(isinstance(v, int) and v > 0 for v in size)):
        raise ModelConfigError("input_size must be [height, width] in pixels")

    channels = int(raw.get("input_channels", 3))
    if channels not in (1, 3):
        raise ModelConfigError("input_channels must be 1 or 3")
    mean = [float(v) for v in raw.get("mean", [0.485, 0.456, 0.406][:channels] if channels == 3 else [0.5])]
    std = [float(v) for v in raw.get("std", [0.229, 0.224, 0.225][:channels] if channels == 3 else [0.5])]
    if len(mean) != channels or len(std) != channels:
        raise ModelConfigError("mean and std need one value per input channel")
    if any(s <= 0 for s in std):
        raise ModelConfigError("std values must be positive")

    g = raw.get("gradcam", {}) or {}
    method = str(g.get("method", "gradcam")).lower()
    if method not in ("gradcam", "gradcampp"):
        raise ModelConfigError("gradcam.method must be 'gradcam' or 'gradcampp'")
    target_head = g.get("target_head")
    if target_head is not None and target_head not in heads:
        raise ModelConfigError(f"gradcam.target_head '{target_head}' is not a declared head")
    gradcam = GradcamSpec(
        enabled=bool(g.get("enabled", True)),
        target_layer=str(g.get("target_layer", "layer4")),
        method=method,
        target_head=target_head,
    )

    checkpoint = str(raw.get("checkpoint", "")).strip()
    if not checkpoint:
        raise ModelConfigError("'checkpoint' (path to the trained weights) is required")
    if architecture == "custom" and not raw.get("custom_module"):
        raise ModelConfigError("architecture 'custom' requires 'custom_module'")

    applies = raw.get("severity_applies_to_defect_classes")
    if applies is not None:
        if "severity" not in heads or "defect" not in heads:
            raise ModelConfigError("severity_applies_to_defect_classes needs both 'defect' and 'severity' heads")
        names = {c.name for c in heads["defect"].classes}
        if (not isinstance(applies, list) or not applies or any(a not in names for a in applies)):
            raise ModelConfigError("severity_applies_to_defect_classes must be a non-empty list of defect class names "
                                   f"from heads.defect.classes (known: {sorted(names)})")

    return ModelConfig(
        model_name=str(raw.get("model_name", "Trained model")),
        checkpoint=checkpoint,
        architecture=architecture,
        heads=heads,
        input_size=(int(size[0]), int(size[1])),
        input_channels=channels,
        mean=mean,
        std=std,
        gradcam=gradcam,
        state_dict_key=raw.get("state_dict_key"),
        custom_module=raw.get("custom_module"),
        notes=raw.get("notes"),
        severity_applies_to_defect_classes=applies,
    )
