"""Model service: loads the trained checkpoint ONCE and reuses it for every request.

Responsibilities (see README, "Connecting your trained model"):
  * read model/model_config.json (architecture, classes, preprocessing)
  * load the trained checkpoint - never train, never substitute another model
  * preprocess images exactly as configured
  * run gradient-free inference, return probabilities and predictions
  * generate Grad-CAM from the actual model
  * report which tasks (defect / severity) are NOT supported

If anything is missing the service reports an honest state
(``not_configured``, ``checkpoint_missing`` ...) and refuses to predict.
It never fabricates results.
"""
from __future__ import annotations

import importlib.util
import json
import logging
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from ..config import PROJECT_ROOT, settings
from ..models.model_config import HEAD_NAMES, ModelConfig, ModelConfigError, parse_model_config
from ..utils.images import preprocess_array
from .gradcam import compute_cam, render_cam

log = logging.getLogger("solarguard.model")

try:  # PyTorch is optional at import time so the API can still start and explain what is missing
    import torch
    import torch.nn as nn

    TORCH_IMPORT_ERROR: str | None = None
except Exception as exc:  # pragma: no cover - depends on the environment
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    TORCH_IMPORT_ERROR = str(exc)


class ModelNotReadyError(RuntimeError):
    """Raised when inference is requested but the trained model is not loaded."""


class InferenceError(RuntimeError):
    """Raised when inference on a valid image fails."""


@dataclass
class HeadPrediction:
    head: str
    class_index: int
    class_name: str
    confidence: float
    probabilities: list[dict[str, Any]]
    tier: str | None = None
    is_normal: bool | None = None
    dataset_label: str | None = None
    source: str | None = None


@dataclass
class GradcamOutput:
    available: bool
    reason: str | None = None
    method: str | None = None
    target_head: str | None = None
    target_layer: str | None = None
    heatmap_rgb: np.ndarray | None = None
    overlay_rgb: np.ndarray | None = None


@dataclass
class InferenceOutput:
    heads: dict[str, HeadPrediction]
    gradcam: GradcamOutput
    model_name: str = ""
    warnings: list[str] = field(default_factory=list)
    severity_note: str | None = None   # why a supported severity head produced no result for this image


class ModelService:
    def __init__(self, config_path: Path):
        self.config_path = config_path
        self.state = "not_loaded"
        self.message = "Model has not been loaded yet."
        self.config: ModelConfig | None = None
        self.checkpoint_path: Path | None = None
        self.model: Any = None
        self.device: str = "cpu"
        self._target_layer: Any = None
        self._cam_unavailable_reason: str | None = None
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ loading
    def load(self) -> None:
        """Load config + checkpoint. Never raises; the outcome is exposed via ``status()``."""
        self.model = None
        self.config = None
        self._target_layer = None
        self._cam_unavailable_reason = None
        try:
            self._load()
        except _LoadFailure as fail:
            self.state, self.message = fail.state, str(fail)
            log.warning("Model not ready (%s): %s", self.state, self.message)
        except Exception as exc:  # defensive: loading must never crash the API
            self.state, self.message = "load_error", f"Unexpected error while loading the model: {exc}"
            log.exception("Unexpected model-loading error")

    def _load(self) -> None:
        if not self.config_path.is_file():
            raise _LoadFailure(
                "not_configured",
                f"No model configuration found. Create '{self.config_path}' "
                "(copy model/model_config.example.json) and place your trained checkpoint as described in model/README.md.",
            )
        try:
            raw = json.loads(self.config_path.read_text(encoding="utf-8"))
            self.config = parse_model_config(raw)
        except (json.JSONDecodeError, ModelConfigError) as exc:
            raise _LoadFailure("invalid_config", f"model_config.json is invalid: {exc}")

        cfg = self.config
        import os
        override = os.getenv("MODEL_CHECKPOINT_PATH")
        ckpt = Path(override or cfg.checkpoint).expanduser()
        self.checkpoint_path = ckpt if ckpt.is_absolute() else (PROJECT_ROOT / ckpt).resolve()
        if not self.checkpoint_path.is_file():
            raise _LoadFailure(
                "checkpoint_missing",
                f"Trained checkpoint not found at '{self.checkpoint_path}'. Copy your .pth/.pt file there "
                "or change 'checkpoint' in model/model_config.json (or set MODEL_CHECKPOINT_PATH in .env).",
            )
        if torch is None:
            raise _LoadFailure(
                "torch_missing",
                f"PyTorch is not installed in the backend environment ({TORCH_IMPORT_ERROR}). "
                "Run: pip install torch torchvision",
            )

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        model = self._build_and_load(cfg)
        model.to(self.device)
        model.eval()
        self.model = model
        self._resolve_target_layer(cfg)
        self.state = "ready"
        self.message = f"Model '{cfg.model_name}' loaded on {self.device}."
        log.info(self.message)

    def _build_and_load(self, cfg: ModelConfig):
        path = str(self.checkpoint_path)
        allow_pickle = bool(json.loads(self.config_path.read_text(encoding="utf-8")).get("allow_unsafe_pickle", False))

        if cfg.architecture == "torchscript":
            try:
                return torch.jit.load(path, map_location="cpu")
            except Exception as exc:
                raise _LoadFailure("load_error", f"Could not load TorchScript model: {exc}")

        model = self._build_architecture(cfg)
        try:
            ckpt = torch.load(path, map_location="cpu", weights_only=not allow_pickle)
        except Exception as exc:
            hint = ""
            if not allow_pickle:
                hint = (" If the file stores a whole pickled model rather than a state_dict, either re-save "
                        "state_dict() or set \"allow_unsafe_pickle\": true in model_config.json "
                        "(only for files you created yourself).")
            raise _LoadFailure("load_error", f"Could not read the checkpoint: {exc}.{hint}")

        if isinstance(ckpt, nn.Module):  # whole model, only reachable with allow_unsafe_pickle
            return ckpt
        state = ckpt
        if cfg.state_dict_key:
            if not isinstance(ckpt, dict) or cfg.state_dict_key not in ckpt:
                raise _LoadFailure("load_error", f"state_dict_key '{cfg.state_dict_key}' not found in checkpoint.")
            state = ckpt[cfg.state_dict_key]
        elif isinstance(ckpt, dict):
            for key in ("model_state_dict", "state_dict", "model"):
                if key in ckpt and isinstance(ckpt[key], dict):
                    state = ckpt[key]
                    break
        if not isinstance(state, dict):
            raise _LoadFailure("load_error", "Checkpoint does not contain a state_dict.")
        state = {(k[7:] if k.startswith("module.") else k): v for k, v in state.items()}
        try:
            model.load_state_dict(state, strict=True)
        except RuntimeError as exc:
            first = str(exc).strip().splitlines()[0:6]
            raise _LoadFailure(
                "load_error",
                "The checkpoint does not match the architecture in model_config.json "
                "(check 'architecture', 'input_channels' and the number of classes per head): " + " ".join(first),
            )
        return model

    def _build_architecture(self, cfg: ModelConfig):
        if cfg.architecture == "custom":
            mod_path = Path(cfg.custom_module or "")
            mod_path = mod_path if mod_path.is_absolute() else (PROJECT_ROOT / mod_path)
            if not mod_path.is_file():
                raise _LoadFailure("load_error", f"custom_module '{mod_path}' not found.")
            spec = importlib.util.spec_from_file_location("solarguard_custom_model", mod_path)
            module = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
            spec.loader.exec_module(module)  # type: ignore[union-attr]
            if not hasattr(module, "build_model"):
                raise _LoadFailure("load_error", "custom_module must define build_model(config: dict) -> torch.nn.Module")
            heads_info = {h: [c.name for c in s.classes] for h, s in cfg.heads.items()}
            return module.build_model({"heads": heads_info, "input_channels": cfg.input_channels,
                                       "input_size": list(cfg.input_size)})
        try:
            from torchvision import models as tvm
        except Exception as exc:
            raise _LoadFailure("torch_missing", f"torchvision is required for CNN models: {exc}. Run: pip install torchvision")

        multitask = cfg.architecture.startswith("multitask_")
        base_name = cfg.architecture.replace("multitask_", "")
        backbone = getattr(tvm, base_name)(weights=None)  # weights=None: never silently pull ImageNet weights
        if cfg.input_channels == 1:
            if base_name.startswith("resnet"):
                old = backbone.conv1
                backbone.conv1 = nn.Conv2d(1, old.out_channels, old.kernel_size, old.stride, old.padding, bias=False)
            else:
                old = backbone.features[0][0]
                backbone.features[0][0] = nn.Conv2d(
                    1, old.out_channels, old.kernel_size, old.stride, old.padding,
                    dilation=old.dilation, groups=old.groups, bias=False, padding_mode=old.padding_mode,
                )
        if base_name.startswith("resnet"):
            feat = backbone.fc.in_features
        else:
            feat = backbone.classifier[-1].in_features

        if not multitask:
            head_name = next(iter(cfg.heads))
            classifier = nn.Linear(feat, len(cfg.heads[head_name].classes))
            if base_name.startswith("resnet"):
                backbone.fc = classifier
            else:
                backbone.classifier[-1] = classifier
            return backbone

        if base_name.startswith("resnet"):
            backbone.fc = nn.Identity()
        else:
            backbone.classifier = nn.Identity()
        n_def = len(cfg.heads["defect"].classes)
        n_sev = len(cfg.heads["severity"].classes)

        class MultiTaskCNN(nn.Module):
            """Shared backbone + defect head + severity head. State-dict keys:
            backbone.*, defect_head.*, severity_head.*"""

            def __init__(self):
                super().__init__()
                self.backbone = backbone
                self.defect_head = nn.Linear(feat, n_def)
                self.severity_head = nn.Linear(feat, n_sev)

            def forward(self, x):
                f = self.backbone(x)
                return {"defect": self.defect_head(f), "severity": self.severity_head(f)}

        return MultiTaskCNN()

    def _resolve_target_layer(self, cfg: ModelConfig) -> None:
        if not cfg.gradcam.enabled:
            self._cam_unavailable_reason = "Grad-CAM is disabled in model_config.json."
            return
        if cfg.architecture == "torchscript":
            self._cam_unavailable_reason = "Grad-CAM is not supported for TorchScript models."
            return
        layer_path = cfg.gradcam.target_layer
        if cfg.architecture.startswith("multitask_") and not layer_path.startswith("backbone."):
            layer_path = f"backbone.{layer_path}"
        try:
            self._target_layer = self.model.get_submodule(layer_path)
        except AttributeError:
            self._cam_unavailable_reason = (
                f"Grad-CAM target layer '{cfg.gradcam.target_layer}' does not exist in this model. "
                "Set gradcam.target_layer in model_config.json to a convolutional layer."
            )

    # ------------------------------------------------------------------ status
    @property
    def ready(self) -> bool:
        return self.state == "ready" and self.model is not None

    def status(self) -> dict[str, Any]:
        cfg = self.config
        tasks: dict[str, Any] = {}
        for name in HEAD_NAMES:
            spec = cfg.heads.get(name) if cfg else None
            tasks[name] = (
                {"supported": True, "classes": [
                    {"name": c.name, "is_normal": c.is_normal if name == "defect" else None,
                     "tier": c.tier, "dataset_label": c.dataset_label} for c in spec.classes]}
                if spec else {"supported": False, "classes": []}
            )
        return {
            "state": self.state,
            "ready": self.ready,
            "message": self.message,
            "model_name": cfg.model_name if cfg else None,
            "architecture": cfg.architecture if cfg else None,
            "multitask": bool(cfg and cfg.multitask),
            "device": self.device if self.ready else None,
            "torch_installed": torch is not None,
            "torch_version": getattr(torch, "__version__", None),
            "input_size": list(cfg.input_size) if cfg else None,
            "input_channels": cfg.input_channels if cfg else None,
            "tasks": tasks,
            "severity_applies_to_defect_classes": cfg.severity_applies_to_defect_classes if cfg else None,
            "gradcam": {
                "available": bool(self.ready and self._target_layer is not None),
                "method": cfg.gradcam.method if cfg else None,
                "target_layer": cfg.gradcam.target_layer if cfg else None,
                "reason": None if (self.ready and self._target_layer is not None) else self._cam_unavailable_reason,
            },
            "config_path": str(self.config_path),
            "checkpoint_path": str(self.checkpoint_path) if self.checkpoint_path else None,
            "notes": cfg.notes if cfg else None,
        }

    # --------------------------------------------------------------- inference
    def _forward(self, x) -> dict[str, Any]:
        out = self.model(x)
        names = [h for h in HEAD_NAMES if h in self.config.heads]  # canonical order: defect, severity
        if isinstance(out, dict):
            missing = [n for n in names if n not in out]
            if missing:
                raise InferenceError(f"Model output is missing head(s): {missing}")
            logits = {n: out[n] for n in names}
        elif torch.is_tensor(out):
            if len(names) != 1:
                raise InferenceError("Model returned one tensor but model_config.json declares two heads.")
            logits = {names[0]: out}
        elif isinstance(out, (tuple, list)) and len(out) == len(names):
            logits = dict(zip(names, out))
        else:
            raise InferenceError("Unsupported model output structure.")
        for n, t in logits.items():
            expected = len(self.config.heads[n].classes)
            if t.ndim != 2 or t.shape[1] != expected:
                raise InferenceError(
                    f"The '{n}' head outputs {tuple(t.shape)} but model_config.json declares {expected} classes. "
                    "Fix the class list so it matches the trained model."
                )
        return logits

    def infer(self, image: Image.Image, display_rgb: np.ndarray) -> InferenceOutput:
        if not self.ready:
            raise ModelNotReadyError(self.message)
        cfg = self.config
        assert cfg is not None
        try:
            arr = preprocess_array(image, cfg)
            with self._lock:
                tensor = torch.from_numpy(arr).unsqueeze(0).to(self.device)
                with torch.no_grad():  # classification pass: evaluation mode, no gradients
                    logits = self._forward(tensor)
                    probs = {n: torch.softmax(t[0].float(), dim=0).cpu().numpy() for n, t in logits.items()}
                if any(not np.all(np.isfinite(p)) for p in probs.values()):
                    raise InferenceError("The model produced invalid (NaN/inf) outputs for this image.")

                heads: dict[str, HeadPrediction] = {}
                for name, p in probs.items():
                    spec = cfg.heads[name]
                    idx = int(np.argmax(p))
                    c = spec.classes[idx]
                    heads[name] = HeadPrediction(
                        head=name, class_index=idx, class_name=c.name, confidence=float(p[idx]),
                        probabilities=[{"name": spec.classes[i].name, "probability": float(p[i])}
                                       for i in range(len(p))],
                        tier=c.tier, is_normal=c.is_normal if name == "defect" else None,
                        dataset_label=c.dataset_label,
                    )
                cam_out = self._gradcam(tensor, heads, display_rgb)
                severity_note = None
                allowed = cfg.severity_applies_to_defect_classes
                if allowed and "severity" in heads and "defect" in heads and heads["defect"].class_name not in allowed:
                    heads.pop("severity")
                    severity_note = (f"Severity is only estimated for {', '.join(allowed)} findings; it was not trained or "
                                     f"validated for '{heads['defect'].class_name}', so no severity is shown.")
        except (ModelNotReadyError, InferenceError):
            raise
        except Exception as exc:
            log.exception("Inference failed")
            raise InferenceError(f"Inference failed: {exc}") from exc
        return InferenceOutput(heads=heads, gradcam=cam_out, model_name=cfg.model_name, severity_note=severity_note)

    def _gradcam(self, tensor, heads: dict[str, HeadPrediction], display_rgb: np.ndarray) -> GradcamOutput:
        cfg = self.config
        assert cfg is not None
        if self._target_layer is None:
            return GradcamOutput(False, self._cam_unavailable_reason or "Grad-CAM is not available for this model.")
        target_head = cfg.gradcam.target_head or next(iter(heads))
        try:
            cam = compute_cam(self._forward, self._target_layer, tensor, target_head,
                              heads[target_head].class_index, cfg.gradcam.method)
            heat, overlay = render_cam(cam, display_rgb)
            return GradcamOutput(True, None, cfg.gradcam.method, target_head, cfg.gradcam.target_layer, heat, overlay)
        except Exception as exc:
            log.warning("Grad-CAM failed: %s", exc)
            return GradcamOutput(False, f"Grad-CAM could not be generated: {exc}")


class _LoadFailure(Exception):
    def __init__(self, state: str, message: str):
        super().__init__(message)
        self.state = state




from .solar_ai_model import SolarAIModelService

model_service = SolarAIModelService()
