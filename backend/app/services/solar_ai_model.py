"""Inference adapter for the trained models from the standalone SolarAI project."""
from __future__ import annotations

import logging
import json
import os
import threading
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps

from ..config import PROJECT_ROOT
from .gradcam import compute_cam, render_cam
from .model_service import (
    GradcamOutput,
    HeadPrediction,
    InferenceError,
    InferenceOutput,
    ModelNotReadyError,
    ModelService,
)

log = logging.getLogger("solarguard.solar_ai_model")

try:
    import torch
    import torch.nn as nn
    from torchvision import models, transforms as T
except Exception as exc:  # pragma: no cover - depends on the environment
    torch = None
    nn = None
    models = None
    T = None
    TORCH_IMPORT_ERROR = str(exc)
else:
    TORCH_IMPORT_ERROR = None


if nn is not None:
    class _SolarAIMultiHeadNet(nn.Module):
        """Recreates the source model so its state dict loads without key conversion."""

        def __init__(self, heads: dict[str, int], backbone: str):
            super().__init__()
            net = getattr(models, backbone)(weights=None)
            self.features = net.features
            dim = net.classifier[1].in_features
            self.pool = nn.AdaptiveAvgPool2d(1)
            self.drop = nn.Dropout(0.3)
            self.heads = nn.ModuleDict({name: nn.Linear(dim, count) for name, count in heads.items()})

        def forward(self, x):
            features = self.drop(self.pool(self.features(x)).flatten(1))
            return {name: head(features) for name, head in self.heads.items()}

        @property
        def target_layer(self):
            return self.features[-1]


class SolarAIModelService:
    """Route EL/RGB images through SolarAI checkpoints and use the website IR model for IR images."""

    REQUIRED_MODELS = ("modality", "defect", "el")
    MEAN = (0.485, 0.456, 0.406)
    STD = (0.229, 0.224, 0.225)
    DEFECT_CLASSES = ["Bird-drop", "Clean", "Dusty", "Electrical-damage", "Physical-damage", "Snow-covered"]
    EL_SEVERITY = ["Functional", "Mild", "Moderate", "Critical"]
    SEVERITY_TIERS = ["normal", "mild", "moderate", "critical"]
    RGB_SEVERITY_RULES = {
        "Clean": ("Normal", "normal"),
        "Bird-drop": ("Mild", "mild"),
        "Dusty": ("Mild", "mild"),
        "Snow-covered": ("Mild", "mild"),
        "Physical-damage": ("Critical", "critical"),
        "Electrical-damage": ("Critical", "critical"),
    }
    EXPECTED_CLASSES = {
        "modality": {"cls": ["EL", "IR", "RGB"]},
        "defect": {"cls": DEFECT_CLASSES},
        "el": {
            "sev": EL_SEVERITY,
            "bin": ["Functional", "Defective"],
            "ctype": ["mono", "poly"],
        },
    }

    def __init__(self, models_dir: Path | None = None):
        configured_dir = os.getenv("SOLAR_AI_MODELS_DIR")
        self.models_dir = Path(models_dir or configured_dir or PROJECT_ROOT / "model" / "checkpoints" / "solar_ai")
        if not self.models_dir.is_absolute():
            self.models_dir = (PROJECT_ROOT / self.models_dir).resolve()
        self.device = "cuda" if torch is not None and torch.cuda.is_available() else "cpu"
        self.bundles: dict[str, dict[str, Any] | None] = {}
        self.errors: dict[str, str] = {}
        self.state = "not_loaded"
        self.message = "Model has not been loaded yet."
        ir_config = Path(os.getenv("SOLAR_AI_IR_MODEL_CONFIG", "model/model_config.ir.json"))
        if not ir_config.is_absolute():
            ir_config = (PROJECT_ROOT / ir_config).resolve()
        self.ir_model = ModelService(ir_config)
        self._lock = threading.Lock()

    @property
    def ready(self) -> bool:
        return self.state == "ready"

    def load(self) -> None:
        self.bundles.clear()
        self.errors.clear()
        if torch is None or T is None:
            self.state = "torch_missing"
            self.message = f"PyTorch and torchvision are required ({TORCH_IMPORT_ERROR})."
            return

        for name in (*self.REQUIRED_MODELS, "ir"):
            self.bundles[name] = self._load_bundle(name)
        self.ir_model.load()

        missing = [name for name in self.REQUIRED_MODELS if self.bundles.get(name) is None]
        if missing:
            self.state = "checkpoint_missing"
            self.message = "SolarAI checkpoint(s) unavailable: " + "; ".join(
                self.errors.get(name, name) for name in missing
            )
            return
        self.state = "ready"
        self.message = f"SolarAI modality, RGB defect, and EL models loaded on {self.device}."
        if self.bundles.get("ir") is None and not self.ir_model.ready:
            self.message += " IR model unavailable."

    def _load_bundle(self, name: str) -> dict[str, Any] | None:
        checkpoint = self.models_dir / name / "best.pt"
        if not checkpoint.is_file():
            self.errors[name] = f"missing {checkpoint}"
            return None
        try:
            try:
                saved = torch.load(checkpoint, map_location=self.device, weights_only=True)
            except TypeError:  # older supported PyTorch versions
                saved = torch.load(checkpoint, map_location=self.device)
            meta = saved["meta"]
            if name in self.EXPECTED_CLASSES and meta.get("classes") != self.EXPECTED_CLASSES[name]:
                raise ValueError(f"checkpoint class labels do not match the SolarAI {name} prediction mapping")
            model = _SolarAIMultiHeadNet(meta["heads"], meta["backbone"])
            model.load_state_dict(saved["model"], strict=True)
            model.to(self.device).eval()
            transform = T.Compose([
                T.Resize((meta["img_size"], meta["img_size"])),
                T.ToTensor(),
                T.Normalize(self.MEAN, self.STD),
            ])
            metrics_path = checkpoint.with_name("metrics.json")
            try:
                test_metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.is_file() else {}
            except (OSError, json.JSONDecodeError):
                log.warning("Could not read SolarAI test metrics from %s", metrics_path)
                test_metrics = {}
            return {"model": model, "meta": meta, "transform": transform,
                    "target_layer": model.target_layer, "checkpoint": str(checkpoint),
                    "test_metrics": test_metrics}
        except Exception as exc:
            self.errors[name] = f"{checkpoint}: {exc}"
            log.exception("Could not load SolarAI %s checkpoint", name)
            return None

    def status(self) -> dict[str, Any]:
        rgb_classes = self.bundles.get("defect")
        el_model = self.bundles.get("el")
        modality_model = self.bundles.get("modality")
        model_quality = []
        for title, bundle, head in (
            ("EL severity", el_model, "sev"),
            ("EL defect detection", el_model, "bin"),
            ("Defect type", rgb_classes, "cls"),
            ("Modality", modality_model, "cls"),
        ):
            metric = (bundle or {}).get("test_metrics", {}).get(head, {})
            accuracy = metric.get("accuracy")
            if isinstance(accuracy, (int, float)):
                model_quality.append({"name": title, "accuracy": float(accuracy)})
        return {
            "state": self.state,
            "ready": self.ready,
            "message": self.message,
            "model_name": "SolarAI modality-routed predictor",
            "architecture": "efficientnet_b0",
            "device": self.device if self.ready else None,
            "input_size": [224, 224],
            "input_channels": 3,
            "multitask": False,
            "tasks": {
                "defect": {
                    "supported": self.ready,
                    "classes": [
                        {"name": name, "is_normal": name == "Clean"}
                        for name in self.DEFECT_CLASSES
                    ] if rgb_classes else [],
                },
                "severity": {
                    "supported": bool(el_model),
                    "classes": [
                        {"name": name, "tier": tier}
                        for name, tier in zip(self.EL_SEVERITY, self.SEVERITY_TIERS)
                    ] if el_model else [],
                },
                "modality": {
                    "supported": bool(self.bundles.get("modality")),
                    "classes": [{"name": name} for name in ("EL", "IR", "RGB")]
                    if self.bundles.get("modality") else [],
                },
            },
            "gradcam": {
                "available": self.ready,
                "method": "gradcam",
                "target_layer": "features.8",
                "reason": None if self.ready else self.message,
            },
            "model_quality": model_quality,
            "source_models": {
                name: ({"available": True, "checkpoint": bundle["checkpoint"]}
                       if bundle else {"available": False, "error": self.errors.get(name)})
                for name, bundle in self.bundles.items()
            },
            "prediction_routes": {
                "EL": {"model": "SolarAI EL", "supported": bool(el_model)},
                "RGB": {"model": "SolarAI RGB defect", "supported": bool(rgb_classes)},
                "IR": {
                    "model": "SolarAI IR" if self.bundles.get("ir") else "configured website IR model",
                    "supported": bool(self.bundles.get("ir")) or self.ir_model.ready,
                },
            },
            "ir_fallback": self.ir_model.status(),
        }

    def infer(self, image: Image.Image, display_rgb: np.ndarray) -> InferenceOutput:
        if not self.ready:
            raise ModelNotReadyError(self.message)

        image = ImageOps.exif_transpose(image).convert("RGB")
        modality_bundle = self.bundles["modality"]
        assert modality_bundle is not None
        modality_tensor = modality_bundle["transform"](image).unsqueeze(0).to(self.device)

        with self._lock:
            with torch.no_grad():
                modality_probabilities = self._probabilities(modality_bundle, modality_tensor)["cls"]
            modality_index = int(np.argmax(modality_probabilities))
            modality = ("EL", "IR", "RGB")[modality_index]
            modality_confidence = float(modality_probabilities[modality_index])

            if modality == "IR":
                if self.bundles.get("ir") is not None:
                    return self._infer_source_ir(image, display_rgb, modality_probabilities)
                if self.ir_model.ready:
                    output = self.ir_model.infer(image, display_rgb)
                    output.warnings.append(
                        f"IR modality selected by SolarAI ({modality_confidence:.1%} confidence); "
                        "classification used the website's configured IR checkpoint because SolarAI has no IR checkpoint."
                    )
                    return output
                raise ModelNotReadyError(
                    "SolarAI identified an IR image, but no IR checkpoint is available. "
                    f"SolarAI: {self.errors.get('ir', 'not trained')}. Website IR model: {self.ir_model.message}"
                )
            if modality == "EL":
                return self._infer_el(image, display_rgb, modality_confidence)
            return self._infer_rgb(image, display_rgb, modality_confidence)

    def _probabilities(self, bundle: dict[str, Any], tensor) -> dict[str, np.ndarray]:
        outputs = bundle["model"](tensor)
        return {name: logits[0].softmax(dim=0).detach().cpu().numpy()
                for name, logits in outputs.items()}

    def _gradcam(self, bundle: dict[str, Any], tensor, model_head: str, api_head: str,
                 class_index: int, display_rgb: np.ndarray) -> GradcamOutput:
        try:
            cam = compute_cam(bundle["model"], bundle["target_layer"], tensor, model_head, class_index)
            heat, overlay = render_cam(cam, display_rgb)
            return GradcamOutput(True, None, "gradcam", api_head, "features.8", heat, overlay)
        except Exception as exc:
            log.warning("SolarAI Grad-CAM failed: %s", exc)
            return GradcamOutput(False, f"Grad-CAM could not be generated: {exc}")

    def _input(self, bundle: dict[str, Any], image: Image.Image):
        return bundle["transform"](image).unsqueeze(0).to(self.device)

    def _infer_rgb(self, image: Image.Image, display_rgb: np.ndarray,
                   modality_confidence: float) -> InferenceOutput:
        bundle = self.bundles["defect"]
        assert bundle is not None
        tensor = self._input(bundle, image)
        with torch.no_grad():
            probabilities = self._probabilities(bundle, tensor)["cls"]
        index = int(np.argmax(probabilities))
        name = self.DEFECT_CLASSES[index]
        prediction = HeadPrediction(
            head="defect", class_index=index, class_name=name, confidence=float(probabilities[index]),
            probabilities=[{"name": label, "probability": float(value)}
                           for label, value in zip(self.DEFECT_CLASSES, probabilities)],
            is_normal=name == "Clean",
        )
        cam = self._gradcam(bundle, tensor, "cls", "defect", index, display_rgb)
        severity = self._rgb_severity_proxy(name, prediction.confidence)
        return InferenceOutput(
            heads={"defect": prediction, "severity": severity}, gradcam=cam,
            model_name="SolarAI RGB EfficientNet-B0",
            warnings=[
                f"SolarAI modality classifier selected RGB ({modality_confidence:.1%} confidence).",
                "RGB severity is a rule-based proxy from the predicted defect class; the RGB dataset has no severity labels, "
                "so this is not a trained or validated severity prediction.",
            ],
        )

    @classmethod
    def _rgb_severity_proxy(cls, defect_name: str, confidence: float) -> HeadPrediction:
        severity_name, severity_tier = cls.RGB_SEVERITY_RULES[defect_name]
        return HeadPrediction(
            head="severity", class_index=cls.SEVERITY_TIERS.index(severity_tier),
            class_name=severity_name, confidence=confidence, probabilities=[],
            tier=severity_tier, source="defect_class_rule",
        )

    def _infer_el(self, image: Image.Image, display_rgb: np.ndarray,
                  modality_confidence: float) -> InferenceOutput:
        bundle = self.bundles["el"]
        assert bundle is not None
        tensor = self._input(bundle, image)
        with torch.no_grad():
            probabilities = self._probabilities(bundle, tensor)
        severity_probabilities = probabilities["sev"]
        binary_probabilities = probabilities["bin"]
        defective_probability = float(
            0.5 * binary_probabilities[1] + 0.5 * (severity_probabilities[2] + severity_probabilities[3])
        )
        defective = defective_probability >= 0.5
        defect_probabilities = [1.0 - defective_probability, defective_probability]
        defect = HeadPrediction(
            head="defect",
            class_index=int(defective),
            class_name="Defective" if defective else "Functional",
            confidence=defective_probability if defective else 1.0 - defective_probability,
            probabilities=[
                {"name": "Functional", "probability": defect_probabilities[0]},
                {"name": "Defective", "probability": defect_probabilities[1]},
            ],
            is_normal=not defective,
        )
        allowed = (2, 3) if defective else (0, 1)
        severity_index = max(allowed, key=lambda idx: severity_probabilities[idx])
        severity = HeadPrediction(
            head="severity", class_index=severity_index, class_name=self.EL_SEVERITY[severity_index],
            confidence=float(severity_probabilities[severity_index]),
            probabilities=[{"name": name, "probability": float(value)}
                           for name, value in zip(self.EL_SEVERITY, severity_probabilities)],
            tier=self.SEVERITY_TIERS[severity_index],
            dataset_label=self.EL_SEVERITY[severity_index],
        )
        cam = self._gradcam(bundle, tensor, "sev", "severity", severity_index, display_rgb)
        return InferenceOutput(
            heads={"defect": defect, "severity": severity}, gradcam=cam,
            model_name="SolarAI EL EfficientNet-B0",
            warnings=[f"SolarAI modality classifier selected EL ({modality_confidence:.1%} confidence)."],
        )

    def _infer_source_ir(self, image: Image.Image, display_rgb: np.ndarray,
                         modality_probabilities: np.ndarray) -> InferenceOutput:
        bundle = self.bundles["ir"]
        assert bundle is not None
        tensor = self._input(bundle, image)
        with torch.no_grad():
            probabilities = self._probabilities(bundle, tensor)["cls"]
        classes = bundle["meta"]["classes"]["cls"]
        index = int(np.argmax(probabilities))
        name = classes[index]
        normal_name = next((candidate for candidate in classes if candidate.lower() in {"clean", "normal"}), None)
        prediction = HeadPrediction(
            head="defect", class_index=index, class_name=name, confidence=float(probabilities[index]),
            probabilities=[{"name": label, "probability": float(value)}
                           for label, value in zip(classes, probabilities)],
            is_normal=name == normal_name,
        )
        cam = self._gradcam(bundle, tensor, "cls", "defect", index, display_rgb)
        modality_confidence = float(modality_probabilities[1])
        return InferenceOutput(
            heads={"defect": prediction}, gradcam=cam, model_name="SolarAI IR EfficientNet-B0",
            warnings=[f"SolarAI modality classifier selected IR ({modality_confidence:.1%} confidence)."],
            severity_note="The SolarAI IR model does not include a severity output.",
        )
