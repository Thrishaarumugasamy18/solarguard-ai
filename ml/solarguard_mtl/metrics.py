"""Evaluation metrics in plain NumPy (so they can be unit-tested without torch)."""
from __future__ import annotations

import numpy as np


def confusion_matrix(y_true, y_pred, n: int) -> np.ndarray:
    y_true, y_pred = np.asarray(y_true, int), np.asarray(y_pred, int)
    cm = np.zeros((n, n), dtype=np.int64)
    np.add.at(cm, (y_true, y_pred), 1)
    return cm


def prf_from_cm(cm: np.ndarray) -> dict:
    """Per-class precision/recall/F1/support plus accuracy, macro and weighted averages.
    Classes with zero support are excluded from macro averages (reported via 'n_classes_present')."""
    tp = np.diag(cm).astype(float)
    support = cm.sum(axis=1).astype(float)
    pred_tot = cm.sum(axis=0).astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        precision = np.where(pred_tot > 0, tp / pred_tot, 0.0)
        recall = np.where(support > 0, tp / support, 0.0)
        f1 = np.where(precision + recall > 0, 2 * precision * recall / (precision + recall), 0.0)
    present = support > 0
    total = support.sum()
    return {
        "accuracy": float(tp.sum() / total) if total else float("nan"),
        "precision_macro": float(precision[present].mean()) if present.any() else float("nan"),
        "recall_macro": float(recall[present].mean()) if present.any() else float("nan"),
        "f1_macro": float(f1[present].mean()) if present.any() else float("nan"),
        "f1_weighted": float((f1 * support).sum() / total) if total else float("nan"),
        "n_classes_present": int(present.sum()),
        "n_samples": int(total),
        "per_class": {"precision": precision.tolist(), "recall": recall.tolist(), "f1": f1.tolist(), "support": support.astype(int).tolist()},
    }


def summarize(y_true, y_pred, n: int) -> dict:
    cm = confusion_matrix(y_true, y_pred, n)
    out = prf_from_cm(cm)
    out["confusion_matrix"] = cm.tolist()
    return out


def quadratic_weighted_kappa(y_true, y_pred, n: int) -> float:
    cm = confusion_matrix(y_true, y_pred, n).astype(float)
    if cm.sum() == 0:
        return float("nan")
    idx = np.arange(n)
    w = (idx[:, None] - idx[None, :]) ** 2 / max((n - 1) ** 2, 1)
    exp = np.outer(cm.sum(axis=1), cm.sum(axis=0)) / cm.sum()
    den = (w * exp).sum()
    return float(1.0 - (w * cm).sum() / den) if den > 0 else float("nan")


def ordinal_mae(y_true, y_pred) -> float:
    return float(np.mean(np.abs(np.asarray(y_true, float) - np.asarray(y_pred, float))))


def auroc_binary(y_true, score) -> float:
    """Rank-based AUROC (Mann-Whitney U) with tie handling."""
    y = np.asarray(y_true).astype(bool)
    s = np.asarray(score, float)
    n_pos, n_neg = int(y.sum()), int((~y).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s), float)
    sorted_s = s[order]
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def expected_calibration_error(conf, correct, n_bins: int = 10) -> tuple[float, list[dict]]:
    conf, correct = np.asarray(conf, float), np.asarray(correct, float)
    edges = np.linspace(0, 1, n_bins + 1)
    ece, bins = 0.0, []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi) if lo > 0 else (conf >= lo) & (conf <= hi)
        if m.any():
            gap = abs(conf[m].mean() - correct[m].mean())
            ece += m.mean() * gap
            bins.append({"lo": float(lo), "hi": float(hi), "n": int(m.sum()), "confidence": float(conf[m].mean()), "accuracy": float(correct[m].mean())})
    return float(ece), bins


def bootstrap_ci(y_true, y_pred, n_classes: int, stat: str = "f1_macro", n_boot: int = 500, seed: int = 0, alpha: float = 0.05):
    """Percentile bootstrap CI for a summary statistic (resampling test samples)."""
    rng = np.random.default_rng(seed)
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    n = len(y_true)
    vals = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        vals[b] = prf_from_cm(confusion_matrix(y_true[idx], y_pred[idx], n_classes))[stat]
    return float(np.nanpercentile(vals, 100 * alpha / 2)), float(np.nanpercentile(vals, 100 * (1 - alpha / 2)))


def stratified_split(strata, fractions=(0.7, 0.15, 0.15), seed: int = 42):
    """Return (train_idx, val_idx, test_idx). Each stratum is shuffled and split proportionally;
    every stratum with >=3 samples contributes at least one sample to val and test."""
    assert abs(sum(fractions) - 1.0) < 1e-6
    rng = np.random.default_rng(seed)
    strata = np.asarray(strata)
    tr, va, te = [], [], []
    for s in np.unique(strata):
        idx = np.where(strata == s)[0]
        rng.shuffle(idx)
        n = len(idx)
        n_va = max(1, int(round(n * fractions[1]))) if n >= 3 else 0
        n_te = max(1, int(round(n * fractions[2]))) if n >= 3 else 0
        n_tr = n - n_va - n_te
        tr += idx[:n_tr].tolist(); va += idx[n_tr:n_tr + n_va].tolist(); te += idx[n_tr + n_va:].tolist()
    return np.array(sorted(tr)), np.array(sorted(va)), np.array(sorted(te))
