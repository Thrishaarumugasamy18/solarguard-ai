"""Numpy-only evaluation metrics (so they can be unit-tested without PyTorch)."""
from __future__ import annotations

from typing import Sequence

import numpy as np


def confusion_matrix(y_true: Sequence[int], y_pred: Sequence[int], n: int) -> np.ndarray:
    yt, yp = np.asarray(y_true, dtype=int), np.asarray(y_pred, dtype=int)
    cm = np.zeros((n, n), dtype=np.int64)
    np.add.at(cm, (yt, yp), 1)
    return cm  # rows = true, cols = predicted


def per_class(cm: np.ndarray) -> dict[str, np.ndarray]:
    tp = np.diag(cm).astype(float)
    support = cm.sum(axis=1).astype(float)
    pred_n = cm.sum(axis=0).astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        precision = np.where(pred_n > 0, tp / pred_n, 0.0)
        recall = np.where(support > 0, tp / support, 0.0)
        f1 = np.where(precision + recall > 0, 2 * precision * recall / (precision + recall), 0.0)
    return {"precision": precision, "recall": recall, "f1": f1, "support": support}


def summarize(cm: np.ndarray, labels: Sequence[str] | None = None) -> dict:
    """Accuracy, macro/weighted P-R-F1 over classes that actually occur in y_true, plus the per-class table."""
    pc = per_class(cm)
    present = pc["support"] > 0
    total = cm.sum()
    w = pc["support"] / pc["support"].sum() if pc["support"].sum() else pc["support"]
    out = {
        "n": int(total),
        "accuracy": float(np.trace(cm) / total) if total else float("nan"),
        "macro_precision": float(pc["precision"][present].mean()) if present.any() else float("nan"),
        "macro_recall": float(pc["recall"][present].mean()) if present.any() else float("nan"),
        "macro_f1": float(pc["f1"][present].mean()) if present.any() else float("nan"),
        "weighted_f1": float((pc["f1"] * w).sum()) if total else float("nan"),
        "balanced_accuracy": float(pc["recall"][present].mean()) if present.any() else float("nan"),
    }
    names = list(labels) if labels is not None else [str(i) for i in range(len(cm))]
    out["per_class"] = [
        {"class": names[i], "precision": float(pc["precision"][i]), "recall": float(pc["recall"][i]),
         "f1": float(pc["f1"][i]), "support": int(pc["support"][i])}
        for i in range(len(cm)) if pc["support"][i] > 0 or cm[:, i].sum() > 0
    ]
    return out


def quadratic_weighted_kappa(cm: np.ndarray) -> float:
    """Agreement for ordinal labels (severity). 1 = perfect, 0 = chance."""
    n = len(cm)
    total = cm.sum()
    if total == 0:
        return float("nan")
    idx = np.arange(n)
    w = (idx[:, None] - idx[None, :]) ** 2 / float((n - 1) ** 2)
    expected = np.outer(cm.sum(axis=1), cm.sum(axis=0)) / total
    denom = (w * expected).sum()
    if denom == 0:
        return float("nan")
    return float(1.0 - (w * cm).sum() / denom)


def ordinal_summary(cm: np.ndarray) -> dict:
    n = len(cm)
    total = cm.sum()
    idx = np.arange(n)
    dist = np.abs(idx[:, None] - idx[None, :])
    return {
        "mae_levels": float((dist * cm).sum() / total) if total else float("nan"),
        "within_one_level": float(cm[dist <= 1].sum() / total) if total else float("nan"),
        "qwk": quadratic_weighted_kappa(cm),
    }


def expected_calibration_error(probs: np.ndarray, y_true: np.ndarray, bins: int = 15) -> dict:
    """ECE of the top-1 prediction. Also returns the reliability table for plotting."""
    probs, y_true = np.asarray(probs, dtype=float), np.asarray(y_true, dtype=int)
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    correct = (pred == y_true).astype(float)
    edges = np.linspace(0.0, 1.0, bins + 1)
    ece, rows = 0.0, []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi) if lo > 0 else (conf >= lo) & (conf <= hi)
        if m.any():
            acc, c = correct[m].mean(), conf[m].mean()
            ece += m.mean() * abs(acc - c)
            rows.append({"bin_low": float(lo), "bin_high": float(hi), "count": int(m.sum()),
                         "accuracy": float(acc), "confidence": float(c)})
    return {"ece": float(ece), "bins": rows}


def roc_auc_binary(y_true: np.ndarray, score: np.ndarray) -> float:
    """Rank-based AUC with tie handling. NaN if only one class is present."""
    y_true, score = np.asarray(y_true).astype(int), np.asarray(score, dtype=float)
    pos, neg = (y_true == 1).sum(), (y_true == 0).sum()
    if pos == 0 or neg == 0:
        return float("nan")
    order = np.argsort(score, kind="mergesort")
    ranks = np.empty(len(score), dtype=float)
    s = score[order]
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return float((ranks[y_true == 1].sum() - pos * (pos + 1) / 2.0) / (pos * neg))


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.asarray(a, dtype=float).ravel(), np.asarray(b, dtype=float).ravel()

    def rank(x):
        order = np.argsort(x, kind="mergesort")
        r = np.empty(len(x))
        xs = x[order]
        i = 0
        while i < len(xs):
            j = i
            while j + 1 < len(xs) and xs[j + 1] == xs[i]:
                j += 1
            r[order[i:j + 1]] = (i + j) / 2.0
            i = j + 1
        return r

    ra, rb = rank(a), rank(b)
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])
