"""Turn model logits + ground truth into the result tables (numpy only, unit-tested)."""
from __future__ import annotations

import numpy as np

from . import labels as L
from . import metrics as M


def softmax(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=float)
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def _binary(y_true_anom: np.ndarray, p_normal: np.ndarray, pred_anom: np.ndarray) -> dict:
    """Normal-vs-defective view of a (possibly multi-class) result. Anomaly = positive class."""
    tp = int(((pred_anom == 1) & (y_true_anom == 1)).sum()); fp = int(((pred_anom == 1) & (y_true_anom == 0)).sum())
    fn = int(((pred_anom == 0) & (y_true_anom == 1)).sum()); tn = int(((pred_anom == 0) & (y_true_anom == 0)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    n = tp + fp + fn + tn
    return {"n": n, "accuracy": (tp + tn) / n if n else float("nan"), "precision": prec, "recall": rec, "f1": f1,
            "specificity": tn / (tn + fp) if tn + fp else float("nan"),
            "auc": M.roc_auc_binary(y_true_anom, 1.0 - p_normal), "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def evaluate(cls_logits: np.ndarray | None, sev_logits: np.ndarray | None, index) -> dict:
    """index: sgtrain.data.Index for the evaluated samples (same order as the logits)."""
    n_cls, n_sev = len(L.CLS_NAMES), len(L.SEV_NAMES)
    res: dict = {"n_samples": int(len(index))}
    mod, y_cls, y_sev = index.modality, index.cls, index.sev
    res["n_el"], res["n_ir"] = int((mod == L.MODALITY_EL).sum()), int((mod == L.MODALITY_IR).sum())

    if cls_logits is not None:
        p = softmax(cls_logits)
        pred = p.argmax(axis=1)
        allowed = L.cls_modality_mask()
        res["classification"] = {
            "overall": M.summarize(M.confusion_matrix(y_cls, pred, n_cls), L.CLS_NAMES),
            "ece": M.expected_calibration_error(p, y_cls),
            "confusion_matrix": M.confusion_matrix(y_cls, pred, n_cls).tolist(),
            # a prediction that is impossible for the image's modality (e.g. an IR fault class on an EL cell)
            "cross_modality_error_rate": float(np.mean(~allowed[mod, pred])) if len(pred) else float("nan"),
        }
        for m, name in ((L.MODALITY_EL, "EL"), (L.MODALITY_IR, "IR")):
            sel = mod == m
            if not sel.any():
                continue
            cm = M.confusion_matrix(y_cls[sel], pred[sel], n_cls)
            entry = {"summary": M.summarize(cm, L.CLS_NAMES), "confusion_matrix": cm.tolist(),
                     "binary_normal_vs_defective": _binary((y_cls[sel] != L.CLS_NORMAL).astype(int), p[sel, L.CLS_NORMAL],
                                                           (pred[sel] != L.CLS_NORMAL).astype(int))}
            if m == L.MODALITY_IR:
                # comparable to the usual "11-fault" benchmark: fault samples only, argmax restricted to the 11 fault classes
                fault = sel & (y_cls >= L.IR_CLS_OFFSET)
                if fault.any():
                    sub = p[fault][:, L.IR_CLS_OFFSET:]
                    ypred = sub.argmax(axis=1) + L.IR_CLS_OFFSET
                    cmf = M.confusion_matrix(y_cls[fault] - L.IR_CLS_OFFSET, ypred - L.IR_CLS_OFFSET, len(L.IR_CLASSES))
                    entry["fault_only_11_class"] = {"summary": M.summarize(cmf, L.IR_CLASSES), "confusion_matrix": cmf.tolist()}
            res.setdefault("classification_by_modality", {})[name] = entry

    if sev_logits is not None:
        sel = y_sev >= 0
        if sel.any():
            ps = softmax(sev_logits[sel])
            pred = ps.argmax(axis=1)
            cm = M.confusion_matrix(y_sev[sel], pred, n_sev)
            res["severity_el"] = {"summary": M.summarize(cm, L.SEV_NAMES), "ordinal": M.ordinal_summary(cm),
                                  "confusion_matrix": cm.tolist(), "ece": M.expected_calibration_error(ps, y_sev[sel])}
    return res


def validation_score(result: dict) -> float:
    """Single number used for checkpoint selection: mean of the available macro-F1 values."""
    vals = []
    if "classification" in result:
        vals.append(result["classification"]["overall"]["macro_f1"])
    if "severity_el" in result:
        vals.append(result["severity_el"]["summary"]["macro_f1"])
    vals = [v for v in vals if v == v]  # drop NaN
    return float(np.mean(vals)) if vals else float("nan")
