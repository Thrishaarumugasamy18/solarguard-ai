"""Quantitative checks for saliency maps (numpy only; the model is passed in as a plain function).

Deletion / insertion curves (Petsiuk et al., RISE 2018):
  * deletion  - remove the most salient pixels first; a faithful map makes the predicted-class probability fall FAST
                (low area under the curve = good).
  * insertion - start from a blank image and add the most salient pixels first; a faithful map makes the probability
                rise FAST (high area = good).
A random map is the reference: a useful explanation must beat it.
"""
from __future__ import annotations

from typing import Callable

import numpy as np


def _auc(y: np.ndarray, x: np.ndarray) -> float:
    return float(np.sum((y[1:] + y[:-1]) * np.diff(x) / 2.0))


def deletion_insertion(image: np.ndarray, cam: np.ndarray, score_fn: Callable[[np.ndarray], np.ndarray],
                       steps: int = 20) -> dict:
    """image: (H, W) float array (the model input before normalisation, e.g. 0-1); cam: (H, W) saliency map.
    score_fn: (N, H, W) float array -> (N,) probability of the class being explained."""
    if image.ndim != 2 or cam.shape != image.shape:
        raise ValueError("image and cam must both be (H, W) with identical shapes")
    h, w = image.shape
    order = np.argsort(-cam.ravel(), kind="stable")  # most salient first
    baseline = np.full(h * w, float(image.mean()), dtype=np.float32)
    flat = image.ravel().astype(np.float32)
    fractions = np.linspace(0.0, 1.0, steps + 1)
    dele, ins = [], []
    for f in fractions:
        k = int(round(f * h * w))
        d = flat.copy(); d[order[:k]] = baseline[order[:k]]
        i = baseline.copy(); i[order[:k]] = flat[order[:k]]
        dele.append(d.reshape(h, w)); ins.append(i.reshape(h, w))
    scores = np.asarray(score_fn(np.stack(dele + ins)), dtype=float)
    d_curve, i_curve = scores[:len(fractions)], scores[len(fractions):]
    return {"fractions": fractions, "deletion": d_curve, "insertion": i_curve,
            "deletion_auc": _auc(d_curve, fractions), "insertion_auc": _auc(i_curve, fractions)}


def aggregate(results: list[dict]) -> dict:
    """Mean and standard error over images."""
    out = {"n": len(results)}
    for key in ("deletion_auc", "insertion_auc"):
        v = np.array([r[key] for r in results], dtype=float)
        out[key] = float(v.mean()) if len(v) else float("nan")
        out[key + "_sem"] = float(v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else float("nan")
    out["mean_deletion_curve"] = np.mean([r["deletion"] for r in results], axis=0) if results else None
    out["mean_insertion_curve"] = np.mean([r["insertion"] for r in results], axis=0) if results else None
    out["fractions"] = results[0]["fractions"] if results else None
    return out


def random_cam(shape: tuple[int, int], rng: np.random.Generator) -> np.ndarray:
    return rng.random(shape).astype(np.float32)
