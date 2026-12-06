"""Inference over a loader + metric computation (per modality)."""
from __future__ import annotations

import time

import numpy as np

from . import labels as L
from . import metrics as M


def predict(model, loader, device: str) -> dict:
    import torch
    from .model import mask_class_logits, valid_masks
    with torch.no_grad():
        return _predict(model, loader, device, torch, mask_class_logits, valid_masks)


def _predict(model, loader, device, torch, mask_class_logits, valid_masks) -> dict:
    model.eval(); masks = valid_masks(device)
    P = {k: [] for k in ("cls_prob", "sev_prob", "modality_prob", "y_cls", "y_sev", "sev_sup", "modality", "idx")}
    for x, mod, yc, ys, sup, idx in loader:
        x, mod = x.to(device), mod.to(device)
        out = model(x)
        P["cls_prob"].append(torch.softmax(mask_class_logits(out["defect"].float(), mod, masks), 1).cpu().numpy())
        P["sev_prob"].append(torch.softmax(out["severity"].float(), 1).cpu().numpy())
        P["modality_prob"].append(torch.softmax(out["modality"].float(), 1).cpu().numpy())
        for k, v in (("y_cls", yc), ("y_sev", ys), ("sev_sup", sup), ("modality", mod.cpu()), ("idx", idx)):
            P[k].append(v.numpy())
    return {k: np.concatenate(v) for k, v in P.items()}


def per_modality(P: dict, modality: int) -> dict:
    m = P["modality"] == modality
    return {k: v[m] for k, v in P.items()}


def selection_score(P: dict, use_cls: bool, use_sev: bool, use_modality: bool = True):
    """Mean macro-F1 across enabled defect/severity tasks and the auxiliary modality task."""
    parts = {}
    for mod in (L.EL, L.IR):
        S = per_modality(P, mod)
        if not len(S["y_cls"]):
            continue
        name = L.MODALITY_NAMES[mod]
        if use_cls:
            parts[f"{name}_cls_f1"] = M.summarize(S["y_cls"], S["cls_prob"].argmax(1), L.N_CLASSES)["f1_macro"]
        if use_sev and S["sev_sup"].any():
            s = S["sev_sup"]
            parts[f"{name}_sev_f1"] = M.summarize(S["y_sev"][s], S["sev_prob"][s].argmax(1), L.N_SEVERITY)["f1_macro"]
    if use_modality and len(P["modality"]):
        parts["modality_f1"] = M.summarize(
            P["modality"],
            P["modality_prob"].argmax(1),
            L.N_MODALITIES,
        )["f1_macro"]
    vals = [v for v in parts.values() if not np.isnan(v)]
    return (float(np.mean(vals)) if vals else 0.0), parts


def evaluate(P: dict, n_boot: int = 500, seed: int = 0, include_modality_task: bool = True) -> dict:
    """Defect/severity metrics by imaging modality plus the auxiliary modality-classification score."""
    out = {}
    for mod in (L.EL, L.IR):
        S = per_modality(P, mod)
        if not len(S["y_cls"]):
            continue
        name = L.MODALITY_NAMES[mod]
        pred_c = S["cls_prob"].argmax(1)
        cls = M.summarize(S["y_cls"], pred_c, L.N_CLASSES)
        cls["f1_macro_ci95"] = M.bootstrap_ci(S["y_cls"], pred_c, L.N_CLASSES, "f1_macro", n_boot, seed)
        cls["accuracy_ci95"] = M.bootstrap_ci(S["y_cls"], pred_c, L.N_CLASSES, "accuracy", n_boot, seed)
        # normal-vs-defective detection (score = 1 - P(Normal))
        is_def = (S["y_cls"] != 0).astype(int)
        score = 1.0 - S["cls_prob"][:, 0]
        pred_def = (pred_c != 0).astype(int)
        tp = int(((pred_def == 1) & (is_def == 1)).sum()); tn = int(((pred_def == 0) & (is_def == 0)).sum())
        fp = int(((pred_def == 1) & (is_def == 0)).sum()); fn = int(((pred_def == 0) & (is_def == 1)).sum())
        det = {"auroc": M.auroc_binary(is_def, score),
               "sensitivity": tp / (tp + fn) if tp + fn else float("nan"),
               "specificity": tn / (tn + fp) if tn + fp else float("nan"),
               "precision": tp / (tp + fp) if tp + fp else float("nan"),
               "tp": tp, "tn": tn, "fp": fp, "fn": fn}
        conf = S["cls_prob"].max(1)
        ece, bins = M.expected_calibration_error(conf, (pred_c == S["y_cls"]).astype(float))
        entry = {"cls": cls, "detection": det, "calibration": {"ece": ece, "bins": bins}, "n": int(len(S["y_cls"]))}
        s = S["sev_sup"]
        if s.any():
            yt, yp = S["y_sev"][s], S["sev_prob"][s].argmax(1)
            sev = M.summarize(yt, yp, L.N_SEVERITY)
            sev["qwk"] = M.quadratic_weighted_kappa(yt, yp, L.N_SEVERITY)
            sev["mae_levels"] = M.ordinal_mae(yt, yp)
            sev["f1_macro_ci95"] = M.bootstrap_ci(yt, yp, L.N_SEVERITY, "f1_macro", n_boot, seed)
            crit = yt == 3
            sev["critical_recall"] = float((yp[crit] == 3).mean()) if crit.any() else float("nan")
            sev["critical_missed_as_lower"] = int((yp[crit] < 3).sum()) if crit.any() else 0
            sev["supervision"] = "dataset-derived (ELPV annotation)" if mod == L.EL else "rule-derived weak labels (agreement with rule only)"
            entry["sev"] = sev
        out[name] = entry
    if include_modality_task and len(P["modality"]):
        out["modality_task"] = M.summarize(
            P["modality"],
            P["modality_prob"].argmax(1),
            L.N_MODALITIES,
        )
    return out


def timing(model, device: str, image_size: int = 224, runs: int = 30) -> dict:
    """Milliseconds for one forward pass of a single image (both heads are produced by the same pass)."""
    import torch
    model.eval(); x = torch.randn(1, 3, image_size, image_size, device=device)
    with torch.no_grad():
        for _ in range(5): model(x)
        if device == "cuda": torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(runs): model(x)
        if device == "cuda": torch.cuda.synchronize()
    return {"ms_per_image": (time.perf_counter() - t) / runs * 1000.0, "device": device}
