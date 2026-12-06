"""Tables, figures and auto-written findings for the results chapter (matplotlib + pandas; no PyTorch).

Every sentence produced here is computed from the measured numbers - nothing is pre-written about which model wins.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import labels as L  # noqa: E402

PALETTE = {"navy": "#12263f", "green": "#1f6f4a", "teal": "#147e84", "red": "#b42318", "amber": "#a16207", "grey": "#98a2b3"}


def _g(d: dict | None, *path, default=float("nan")):
    for k in path:
        if not isinstance(d, dict) or k not in d:
            return default
        d = d[k]
    return d


# ------------------------------------------------------------------------------------------- tables
def experiment_row(name: str, res: dict) -> dict:
    """One line of the comparison table from an ``evaluation.evaluate`` result (missing parts become NaN)."""
    el = _g(res, "classification_by_modality", "EL", default={})
    ir = _g(res, "classification_by_modality", "IR", default={})
    return {
        "experiment": name,
        "cls_accuracy": _g(res, "classification", "overall", "accuracy"),
        "cls_macro_f1": _g(res, "classification", "overall", "macro_f1"),
        "cls_macro_precision": _g(res, "classification", "overall", "macro_precision"),
        "cls_macro_recall": _g(res, "classification", "overall", "macro_recall"),
        "el_binary_f1": _g(el, "binary_normal_vs_defective", "f1"),
        "el_binary_auc": _g(el, "binary_normal_vs_defective", "auc"),
        "ir_binary_f1": _g(ir, "binary_normal_vs_defective", "f1"),
        "ir_binary_auc": _g(ir, "binary_normal_vs_defective", "auc"),
        "ir_11class_acc": _g(ir, "fault_only_11_class", "summary", "accuracy"),
        "ir_11class_macro_f1": _g(ir, "fault_only_11_class", "summary", "macro_f1"),
        "sev_accuracy": _g(res, "severity_el", "summary", "accuracy"),
        "sev_macro_f1": _g(res, "severity_el", "summary", "macro_f1"),
        "sev_qwk": _g(res, "severity_el", "ordinal", "qwk"),
        "sev_mae_levels": _g(res, "severity_el", "ordinal", "mae_levels"),
        "sev_within_one": _g(res, "severity_el", "ordinal", "within_one_level"),
        "cross_modality_errors": _g(res, "classification", "cross_modality_error_rate"),
    }


def aggregate_seeds(rows: list[dict]) -> pd.DataFrame:
    """rows: experiment_row dicts (several seeds per experiment). Returns mean and std per experiment."""
    df = pd.DataFrame(rows)
    num = [c for c in df.columns if c != "experiment"]
    g = df.groupby("experiment", sort=False)[num]
    mean, std, n = g.mean(), g.std(ddof=1), g.size()
    out = mean.copy()
    out.columns = [f"{c}" for c in out.columns]
    for c in num:
        out[f"{c}_std"] = std[c]
    out["n_seeds"] = n
    return out.reset_index()


def pretty_table(agg: pd.DataFrame, cols: dict[str, str], digits: int = 3) -> pd.DataFrame:
    """Format 'mean ± std' strings for display / the report. cols maps column -> heading."""
    out = pd.DataFrame({"Experiment": agg["experiment"]})
    for c, head in cols.items():
        vals = []
        for _, r in agg.iterrows():
            m, s = r.get(c, np.nan), r.get(f"{c}_std", np.nan)
            if m != m:
                vals.append("n/a")
            elif s == s and r.get("n_seeds", 1) > 1:
                vals.append(f"{m:.{digits}f} ± {s:.{digits}f}")
            else:
                vals.append(f"{m:.{digits}f}")
        out[head] = vals
    return out


def per_class_table(summary: dict) -> pd.DataFrame:
    df = pd.DataFrame(summary["per_class"])
    return df.rename(columns={"class": "Class", "precision": "Precision", "recall": "Recall", "f1": "F1", "support": "Support"})


def _compare(a: float, b: float, tol: float) -> str:
    if a != a or b != b:
        return "cannot be compared (a value is missing)"
    d = a - b
    if abs(d) < tol:
        return f"about the same ({d:+.3f})"
    return f"{'higher' if d > 0 else 'lower'} ({d:+.3f})"


def findings_text(agg: pd.DataFrame, mtl: str, cls_only: str | None = None, sev_only: str | None = None,
                  el_only: str | None = None) -> list[str]:
    """Numbers-driven sentences. 'About the same' is used when the gap is smaller than the seed-to-seed std (or 0.005)."""
    idx = agg.set_index("experiment")

    def val(e, c):
        return float(idx.loc[e, c]) if e in idx.index and c in idx.columns else float("nan")

    def tol(e1, e2, c):
        s = [float(idx.loc[e, f"{c}_std"]) for e in (e1, e2) if e in idx.index and f"{c}_std" in idx.columns]
        s = [x for x in s if x == x]
        return max(0.005, max(s) if s else 0.0)

    out = []
    if cls_only:
        out.append(f"Classification macro-F1 of the multi-task model is {_compare(val(mtl, 'cls_macro_f1'), val(cls_only, 'cls_macro_f1'), tol(mtl, cls_only, 'cls_macro_f1'))} "
                   f"than the classification-only baseline ({val(mtl, 'cls_macro_f1'):.3f} vs {val(cls_only, 'cls_macro_f1'):.3f}).")
    if sev_only:
        out.append(f"Severity macro-F1 of the multi-task model is {_compare(val(mtl, 'sev_macro_f1'), val(sev_only, 'sev_macro_f1'), tol(mtl, sev_only, 'sev_macro_f1'))} "
                   f"than the severity-only baseline ({val(mtl, 'sev_macro_f1'):.3f} vs {val(sev_only, 'sev_macro_f1'):.3f}); "
                   f"quadratic weighted kappa {val(mtl, 'sev_qwk'):.3f} vs {val(sev_only, 'sev_qwk'):.3f}.")
    if el_only:
        out.append(f"Adding infrared data changes EL severity macro-F1 to {_compare(val(mtl, 'sev_macro_f1'), val(el_only, 'sev_macro_f1'), tol(mtl, el_only, 'sev_macro_f1'))} "
                   f"relative to training on EL alone ({val(mtl, 'sev_macro_f1'):.3f} vs {val(el_only, 'sev_macro_f1'):.3f}), "
                   f"and EL normal-vs-defective AUC is {val(mtl, 'el_binary_auc'):.3f} vs {val(el_only, 'el_binary_auc'):.3f}.")
    n = int(idx.loc[mtl, "n_seeds"]) if mtl in idx.index and "n_seeds" in idx.columns else 1
    if n < 3:
        out.append(f"Only {n} training run(s) per experiment were used, so differences of this size may be noise; repeat with at least 3 seeds before drawing conclusions.")
    return out


# ------------------------------------------------------------------------------------------- figures
def _save(fig, path):
    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=160, bbox_inches="tight")
    return fig


def plot_confusion(cm, labels, title, path=None, normalize=True):
    cm = np.asarray(cm, dtype=float)
    keep = [i for i in range(len(cm)) if cm[i].sum() > 0 or cm[:, i].sum() > 0]
    cm, labels = cm[np.ix_(keep, keep)], [labels[i] for i in keep]
    shown = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1) if normalize else cm
    n = len(labels)
    fig, ax = plt.subplots(figsize=(max(4.2, 0.62 * n + 2.5), max(3.6, 0.58 * n + 2.0)))
    im = ax.imshow(shown, cmap="Blues", vmin=0, vmax=1 if normalize else None)
    ax.set_xticks(range(n)); ax.set_yticks(range(n))
    ax.set_xticklabels(labels, rotation=45, ha="right"); ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(title)
    for i in range(n):
        for j in range(n):
            if cm[i, j] > 0:
                ax.text(j, i, f"{int(cm[i, j])}" if not normalize else f"{shown[i, j]:.2f}", ha="center", va="center",
                        color="white" if shown[i, j] > 0.55 else "black", fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="row-normalised" if normalize else "count")
    return _save(fig, path)


def plot_history(history: list[dict], path=None):
    df = pd.DataFrame(history)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    axes[0].plot(df["epoch"], df["train_loss"], color=PALETTE["navy"], label="total")
    if (df.get("train_cls_loss", pd.Series([0])) != 0).any():
        axes[0].plot(df["epoch"], df["train_cls_loss"], color=PALETTE["teal"], label="classification")
    if (df.get("train_sev_loss", pd.Series([0])) != 0).any():
        axes[0].plot(df["epoch"], df["train_sev_loss"], color=PALETTE["amber"], label="severity")
    axes[0].set_xlabel("epoch"); axes[0].set_ylabel("training loss"); axes[0].legend(); axes[0].set_title("Joint loss")
    for col, color, lab in (("val_cls_macro_f1", PALETTE["teal"], "classification macro-F1"),
                            ("val_sev_macro_f1", PALETTE["amber"], "severity macro-F1 (EL)"), ("val_score", PALETTE["navy"], "selection score")):
        if col in df and df[col].notna().any():
            axes[1].plot(df["epoch"], df[col], color=color, label=lab, marker="o", ms=3)
    axes[1].set_xlabel("epoch"); axes[1].set_ylabel("validation"); axes[1].set_ylim(0, 1.02); axes[1].legend(); axes[1].set_title("Validation")
    fig.tight_layout()
    return _save(fig, path)


def plot_per_class_f1(summary: dict, title, path=None, color=None):
    df = per_class_table(summary).sort_values("F1")
    fig, ax = plt.subplots(figsize=(6.2, max(2.8, 0.34 * len(df) + 1.2)))
    ax.barh(df["Class"], df["F1"], color=color or PALETTE["green"])
    for y, (f, s) in enumerate(zip(df["F1"], df["Support"])):
        ax.text(min(f + 0.01, 0.98), y, f"{f:.2f}  (n={int(s)})", va="center", fontsize=8)
    ax.set_xlim(0, 1.15); ax.set_xlabel("F1"); ax.set_title(title)
    return _save(fig, path)


def plot_reliability(ece: dict, title, path=None):
    fig, ax = plt.subplots(figsize=(4.2, 4.0))
    ax.plot([0, 1], [0, 1], "--", color=PALETTE["grey"], label="perfect calibration")
    if ece["bins"]:
        xs = [b["confidence"] for b in ece["bins"]]; ys = [b["accuracy"] for b in ece["bins"]]
        ax.plot(xs, ys, "o-", color=PALETTE["navy"], label=f"model (ECE {ece['ece']:.3f})")
    ax.set_xlabel("confidence"); ax.set_ylabel("accuracy"); ax.set_title(title); ax.legend(loc="upper left")
    return _save(fig, path)


def plot_comparison(agg: pd.DataFrame, cols: dict[str, str], title, path=None):
    fig, ax = plt.subplots(figsize=(max(6.5, 1.6 * len(agg) + 2), 3.8))
    w = 0.8 / max(1, len(cols))
    for k, (c, head) in enumerate(cols.items()):
        vals = agg[c].astype(float).values
        errs = agg.get(f"{c}_std", pd.Series(np.zeros(len(agg)))).fillna(0).values
        ax.bar(np.arange(len(agg)) + k * w, np.nan_to_num(vals), w, yerr=errs, capsize=2, label=head)
    ax.set_xticks(np.arange(len(agg)) + w * (len(cols) - 1) / 2)
    ax.set_xticklabels(agg["experiment"], rotation=20, ha="right"); ax.set_ylim(0, 1.05); ax.set_title(title); ax.legend(fontsize=8)
    fig.tight_layout()
    return _save(fig, path)


def plot_xai_curves(faith: dict, path=None):
    """faith: output of train.xai_faithfulness -> {modality: {method: aggregate}}"""
    mods = list(faith)
    fig, axes = plt.subplots(len(mods), 2, figsize=(9, 3.4 * len(mods)), squeeze=False)
    colors = {"gradcam": PALETTE["navy"], "gradcampp": PALETTE["teal"], "random": PALETTE["grey"]}
    for r, m in enumerate(mods):
        for c, (key, ttl) in enumerate((("mean_deletion_curve", "Deletion (lower AUC = more faithful)"),
                                        ("mean_insertion_curve", "Insertion (higher AUC = more faithful)"))):
            ax = axes[r][c]
            for method, agg in faith[m].items():
                auc = agg["deletion_auc" if c == 0 else "insertion_auc"]
                ax.plot(agg["fractions"] * 100, agg[key], color=colors.get(method), label=f"{method}  AUC {auc:.3f}")
            ax.set_title(f"{m}: {ttl}", fontsize=9); ax.set_xlabel("% of pixels changed (most salient first)")
            ax.set_ylabel("predicted-class probability"); ax.set_ylim(0, 1.02); ax.legend(fontsize=8)
    fig.tight_layout()
    return _save(fig, path)


def plot_saliency_gallery(items: list[dict], path=None, cols=4):
    """items: dicts with 'gray' (H,W 0-1), 'cams' {label: (H,W)}, 'title'. One row per item."""
    if not items:
        return None
    labels = list(items[0]["cams"])
    fig, axes = plt.subplots(len(items), 1 + len(labels), figsize=(2.3 * (1 + len(labels)), 2.4 * len(items)), squeeze=False)
    for r, it in enumerate(items):
        axes[r][0].imshow(it["gray"], cmap="gray", vmin=0, vmax=1); axes[r][0].set_title(it["title"], fontsize=7)
        for c, lab in enumerate(labels, 1):
            axes[r][c].imshow(it["gray"], cmap="gray", vmin=0, vmax=1)
            axes[r][c].imshow(it["cams"][lab], cmap="jet", alpha=0.45, vmin=0, vmax=1)
            axes[r][c].set_title(lab, fontsize=7)
        for a in axes[r]:
            a.axis("off")
    fig.tight_layout()
    return _save(fig, path)


def plot_class_counts(counts: dict[str, int], title, path=None, color=None):
    names = list(counts)
    fig, ax = plt.subplots(figsize=(6.2, max(2.8, 0.32 * len(names) + 1.0)))
    ax.barh(names[::-1], [counts[n] for n in names][::-1], color=color or PALETTE["navy"])
    for y, n in enumerate(names[::-1]):
        ax.text(counts[n], y, f" {counts[n]}", va="center", fontsize=8)
    ax.set_title(title); ax.set_xlabel("images")
    return _save(fig, path)


# ------------------------------------------------------------------------------------------- summary
def markdown_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(lines)


def write_summary(path: str | Path, sections: list[tuple[str, str]], header: str) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    body = [f"# {header}", ""]
    for title, text in sections:
        body += [f"## {title}", "", text.strip(), ""]
    path.write_text("\n".join(body), encoding="utf-8")
    return path


def dump_json(path: str | Path, obj) -> None:
    def default(o):
        if isinstance(o, (np.integer,)): return int(o)
        if isinstance(o, (np.floating,)): return float(o)
        if isinstance(o, np.ndarray): return o.tolist()
        raise TypeError(type(o))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2, default=default), encoding="utf-8")


def label_names() -> dict[str, list[str]]:
    return {"cls": L.CLS_NAMES, "sev": L.SEV_NAMES, "ir": L.IR_CLASSES}
