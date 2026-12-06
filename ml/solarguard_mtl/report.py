"""Figures, tables, maintenance output and the auto-generated RESULTS.md. Pure NumPy/matplotlib.

Nothing here contains numbers of its own: every value comes from the evaluation dictionaries produced by
evaluate.py / xai.py on YOUR trained models. Comparative wording is generated from those numbers.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from . import labels as L

PAL = {"navy": "#12263f", "green": "#1f6f4a", "teal": "#147e84", "red": "#b42318", "amber": "#a16207", "grey": "#98a2b3"}
SEV_COL = ["#1f6f4a", "#a16207", "#c2570c", "#b42318"]


def _save(fig, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight"); plt.close(fig)
    return str(path)


# ------------------------------------------------------------------ data figures
def fig_distribution(recs, splits, out: Path):
    names = ["train", "val", "test"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
    for ax, mod in zip(axes, (L.EL, L.IR)):
        cls_ids = [c for c in L.VALID_CLASSES[mod]]
        bottom = np.zeros(len(cls_ids))
        for n, ix, col in zip(names, splits, (PAL["navy"], PAL["teal"], PAL["amber"])):
            cnt = np.array([sum(1 for i in ix if recs[i]["modality"] == mod and recs[i]["cls"] == c) for c in cls_ids])
            ax.bar(range(len(cls_ids)), cnt, bottom=bottom, label=n, color=col); bottom += cnt
        ax.set_xticks(range(len(cls_ids))); ax.set_xticklabels([L.CLASS_NAMES[c].replace("IR:", "") for c in cls_ids], rotation=45, ha="right")
        ax.set_title(f"{L.MODALITY_NAMES[mod]} images by class and split"); ax.set_ylabel("images"); ax.legend()
    return _save(fig, out)


def fig_severity_distribution(recs, out: Path):
    fig, ax = plt.subplots(figsize=(7, 3.8)); w = 0.38
    for k, mod in enumerate((L.EL, L.IR)):
        cnt = [sum(1 for r in recs if r["modality"] == mod and r["sev"] == s and r["sev_sup"]) for s in range(L.N_SEVERITY)]
        ax.bar(np.arange(4) + (k - 0.5) * w, cnt, w, label=L.MODALITY_NAMES[mod] + (" (dataset labels)" if mod == L.EL else " (rule-derived)"), color=(PAL["navy"], PAL["teal"])[k])
    ax.set_xticks(range(4)); ax.set_xticklabels(L.SEVERITY_NAMES); ax.set_ylabel("images"); ax.set_title("Severity-level supervision available"); ax.legend()
    return _save(fig, out)


# ------------------------------------------------------------------ training / results figures
def fig_training(histories: dict, out: Path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
    for tag, h in histories.items():
        ep = [r["epoch"] for r in h]
        axes[0].plot(ep, [r["train_loss"] for r in h], marker="o", label=tag)
        axes[1].plot(ep, [r["val_score"] for r in h], marker="o", label=tag)
    axes[0].set_title("Training loss"); axes[1].set_title("Validation score (enabled task and modality macro-F1)")
    for a in axes: a.set_xlabel("epoch"); a.legend()
    return _save(fig, out)


def fig_confusion(cm, labels, title: str, out: Path, normalize: bool = True):
    cm = np.asarray(cm, float); keep = [i for i in range(len(labels)) if cm[i].sum() > 0 or cm[:, i].sum() > 0]
    cm = cm[np.ix_(keep, keep)]; lab = [labels[i] for i in keep]
    show = cm / np.maximum(cm.sum(1, keepdims=True), 1) if normalize else cm
    n = len(lab); fig, ax = plt.subplots(figsize=(max(4.2, 0.62 * n + 2), max(3.6, 0.55 * n + 1.6)))
    im = ax.imshow(show, cmap="Blues", vmin=0, vmax=1 if normalize else None)
    ax.set_xticks(range(n)); ax.set_yticks(range(n)); ax.set_xticklabels(lab, rotation=45, ha="right"); ax.set_yticklabels(lab)
    for i in range(n):
        for j in range(n):
            if cm[i, j]:
                ax.text(j, i, f"{int(cm[i, j])}", ha="center", va="center", fontsize=8, color="white" if show[i, j] > 0.5 else "black")
    ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(title + ("  (colour = row-normalised, numbers = counts)" if normalize else ""), fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.046)
    return _save(fig, out)


def fig_comparison(table: list[dict], out: Path):
    """table rows: {model, modality, task, f1_macro}"""
    groups = [(m, t) for m in ("EL", "IR") for t in ("classification", "severity")]
    models = sorted({r["model"] for r in table}, key=lambda s: ["Multi-task (shared backbone)", "Single-task: classification", "Single-task: severity"].index(s) if s in ["Multi-task (shared backbone)", "Single-task: classification", "Single-task: severity"] else 9)
    fig, ax = plt.subplots(figsize=(11, 4.2)); w = 0.8 / max(len(models), 1)
    for k, mname in enumerate(models):
        vals = [next((r["f1_macro"] for r in table if r["model"] == mname and r["modality"] == m and r["task"] == t), np.nan) for m, t in groups]
        bars = ax.bar(np.arange(len(groups)) + (k - (len(models) - 1) / 2) * w, vals, w, label=mname, color=[PAL["navy"], PAL["teal"], PAL["grey"]][k % 3])
        for b, v in zip(bars, vals):
            if not np.isnan(v): ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center", fontsize=8)
    ax.set_xticks(range(len(groups))); ax.set_xticklabels([f"{m}\n{t}" for m, t in groups]); ax.set_ylim(0, 1.08); ax.set_ylabel("macro-F1 (test set)")
    ax.set_title("Multi-task vs single-task models - same backbone, same recipe, same test split"); ax.legend(loc="lower right", fontsize=8)
    return _save(fig, out)


def fig_calibration(evals: dict, out: Path):
    evals = {name: result for name, result in evals.items() if name != "modality_task"}
    fig, axes = plt.subplots(1, len(evals), figsize=(4.6 * len(evals), 4))
    axes = np.atleast_1d(axes)
    for ax, (mod, e) in zip(axes, evals.items()):
        b = e["calibration"]["bins"]
        ax.plot([0, 1], [0, 1], "--", color=PAL["grey"], label="perfect")
        ax.plot([x["confidence"] for x in b], [x["accuracy"] for x in b], "o-", color=PAL["navy"], label="model")
        ax.set_title(f"{mod}: reliability (ECE = {e['calibration']['ece']:.3f})"); ax.set_xlabel("confidence"); ax.set_ylabel("accuracy"); ax.legend()
    return _save(fig, out)


def fig_gallery(items: list[dict], out: Path, max_rows: int = 12):
    items = items[:max_rows]
    if not items: return None
    fig, axes = plt.subplots(len(items), 4, figsize=(11, 2.55 * len(items)))
    axes = np.atleast_2d(axes)
    for r, it in enumerate(items):
        axes[r, 0].imshow(it["image"], cmap="gray", vmin=0, vmax=1)
        axes[r, 0].set_title(f"{it['modality']}  true: {it['true_cls'].replace('IR:', '')}", fontsize=8)
        axes[r, 1].imshow(it["image"], cmap="gray"); axes[r, 1].imshow(it["cam_cls"], cmap="jet", alpha=0.45, vmin=0, vmax=1)
        axes[r, 1].set_title(f"classification CAM\npred: {it['pred_cls'].replace('IR:', '')} ({it['conf_cls']:.0%})", fontsize=8)
        axes[r, 2].imshow(it["image"], cmap="gray"); axes[r, 2].imshow(it["cam_sev"], cmap="jet", alpha=0.45, vmin=0, vmax=1)
        axes[r, 2].set_title(f"severity CAM\npred: {it['pred_sev']} ({it['conf_sev']:.0%})" + ("" if it["sev_supervised"] and it["modality"] == "EL" else " [rule-derived label]" if it["sev_supervised"] else " [no severity label]"), fontsize=8)
        axes[r, 3].imshow(it["image"], cmap="gray"); axes[r, 3].imshow(it["fused"], cmap="jet", alpha=0.45, vmin=0, vmax=1)
        axes[r, 3].set_title("fused heatmap overlay", fontsize=8)
        for a in axes[r]: a.axis("off")
    fig.suptitle("Explainability: where the shared backbone looked (warm = more influence; not proof of a physical defect)", fontsize=10, y=1.0)
    fig.tight_layout()
    return _save(fig, out)


def fig_deletion(faith: dict, out: Path):
    cols = [(m, h) for m in faith for h in ("defect", "severity") if h in faith[m]]
    if not cols: return None
    fig, axes = plt.subplots(1, len(cols), figsize=(4.4 * len(cols), 3.8)); axes = np.atleast_1d(axes)
    for ax, (m, h) in zip(axes, cols):
        d = faith[m][h]; first = next(iter(d.values()))
        ax.plot(first["x"], first["curve_random"], "--", color=PAL["grey"], label=f"random order (AUC {first['deletion_auc_random']:.2f})")
        for method, col in zip(d, (PAL["navy"], PAL["teal"])):
            ax.plot(d[method]["x"], d[method]["curve_cam"], color=col, label=f"{method} (AUC {d[method]['deletion_auc_cam']:.2f})")
        ax.set_title(f"{m} - {'classification' if h == 'defect' else 'severity'} head", fontsize=9); ax.set_xlabel("fraction of pixels deleted (most salient first)"); ax.set_ylabel("probability of predicted class"); ax.legend(fontsize=7)
    return _save(fig, out)


# ------------------------------------------------------------------ maintenance output (diagram: Decision Support Output)
def maintenance_rows(recs, P: dict) -> list[dict]:
    pc, ps = P["cls_prob"].argmax(1), P["sev_prob"].argmax(1)
    rows = []
    for k in range(len(pc)):
        r = recs[int(P["idx"][k])]
        if r["modality"] == L.RGB:
            continue
        sev = int(ps[k]) if pc[k] != 0 else 0          # a cell predicted Normal gets no severity
        prio, action = L.maintenance_action(sev)
        rows.append({"file": Path(r["path"]).name, "modality": L.MODALITY_NAMES[r["modality"]], "true_class": L.CLASS_NAMES[r["cls"]],
                     "predicted_class": L.CLASS_NAMES[int(pc[k])], "class_confidence": round(float(P["cls_prob"][k].max()), 4),
                     "predicted_severity": L.SEVERITY_NAMES[sev], "severity_confidence": round(float(P["sev_prob"][k][ps[k]]), 4),
                     "severity_label_source": "dataset" if r["modality"] == L.EL else ("rule-derived" if r["sev_sup"] else "none"),
                     "priority": prio, "suggested_action": action, "needs_engineer_verification": True})
    return rows


def write_csv(rows: list[dict], path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader()
        for r in rows:
            w.writerow({k: ("'" + v if isinstance(v, str) and v[:1] in "=+-@" else v) for k, v in r.items()})


def fig_maintenance(rows: list[dict], out: Path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, mod in zip(axes, ("EL", "IR")):
        sub = [r for r in rows if r["modality"] == mod]
        if not sub: ax.axis("off"); continue
        cnt = [sum(1 for r in sub if r["predicted_severity"] == s) for s in L.SEVERITY_NAMES]
        bars = ax.bar(L.SEVERITY_NAMES, cnt, color=SEV_COL)
        for b, c in zip(bars, cnt): ax.text(b.get_x() + b.get_width() / 2, c, str(c), ha="center", va="bottom", fontsize=9)
        ax.set_title(f"{mod}: maintenance priority of the {len(sub)} test images (model recommendation)"); ax.set_ylabel("images")
    return _save(fig, out)


# ------------------------------------------------------------------ summary
def _f(x, d=3):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{d}f}"


def _ci(ci):
    return f"[{_f(ci[0])}, {_f(ci[1])}]"


def compare_sentence(name_a: str, a: float, name_b: str, b: float, metric: str) -> str:
    if any(v is None or np.isnan(v) for v in (a, b)):
        return f"{metric}: comparison not available."
    d = a - b
    word = "higher than" if d > 0.005 else "lower than" if d < -0.005 else "about the same as"
    return f"{metric}: {name_a} {_f(a)} is {word} {name_b} {_f(b)} (difference {d:+.3f}). A single run on one split - see the confidence intervals before drawing conclusions."


def write_results_md(path: Path, ctx: dict) -> str:
    """ctx keys: cfg, info, counts, mtl, cls_only, sev_only, params, timing, faith, extra"""
    ev = ctx["mtl"]
    modality_task = ev.get("modality_task")
    task_evals = {name: result for name, result in ev.items() if name != "modality_task"}
    lines = []
    A = lines.append
    A("# Results (auto-generated from the notebook run)\n")
    A(f"*Generated from the files in this folder. Run settings: backbone `{ctx['cfg']['backbone']}`, pretrained={ctx['cfg']['pretrained']}, epochs<={ctx['cfg']['epochs']}, seed={ctx['cfg']['seed']}, "
      f"w_cls={ctx['cfg']['w_cls']}, w_sev={ctx['cfg']['w_sev']}, "
      f"w_modality={ctx['cfg']['w_modality'] if ctx['cfg'].get('use_rgb') else 0.0}, "
      f"IR severity mode `{ctx['cfg']['ir_severity_mode']}`, quick_run={ctx['cfg']['quick_run']}.*\n")
    if ctx["cfg"]["quick_run"]:
        A("> **QUICK RUN** - tiny subset, 1-2 epochs. These numbers only prove the pipeline runs; do not report them as results.\n")
    A("## 1. Data\n")
    A(f"- EL (ELPV) images used: **{ctx['info']['el_total']}**; IR images available: {ctx['info']['ir_available']}, used after class caps: **{ctx['info']['ir_used']}**; RGB modality-only images available/used: **{ctx['info'].get('rgb_available', 0)}/{ctx['info'].get('rgb_used', 0)}**.")
    A(f"- Split (EL/IR stratified by modality, class and severity; RGB stratified by source folder, seed {ctx['cfg']['seed']}): train {ctx['counts']['train']} / val {ctx['counts']['val']} / test {ctx['counts']['test']}.")
    A("- EL and IR defect/severity tasks use their existing labels. RGB images train only the auxiliary EL/IR/RGB modality head; their folder labels are not treated as defect or severity labels.")
    if modality_task and ctx["cfg"].get("use_rgb"):
        A(f"- Auxiliary modality classification on the held-out test split: accuracy **{_f(modality_task['accuracy'])}**, macro-F1 **{_f(modality_task['f1_macro'])}** across {modality_task['n_samples']} images.")
    A("- EL and IR are *different physical modules*; no image has both an EL and an IR version, so this is **joint training, not image-level fusion**.")
    A("- ELPV labels carry no module id, so cells of the same module can land in different splits; this can inflate EL scores slightly.\n")
    A("## 2. Multi-task model - test results\n")
    A("| Modality | Task | Accuracy | Macro-P | Macro-R | Macro-F1 (95% CI) | Weighted-F1 | n |\n|---|---|---|---|---|---|---|---|")
    for mod, e in task_evals.items():
        c = e["cls"]; A(f"| {mod} | classification | {_f(c['accuracy'])} | {_f(c['precision_macro'])} | {_f(c['recall_macro'])} | {_f(c['f1_macro'])} {_ci(c['f1_macro_ci95'])} | {_f(c['f1_weighted'])} | {c['n_samples']} |")
        if "sev" in e:
            s = e["sev"]; A(f"| {mod} | severity ({'dataset labels' if mod == 'EL' else 'rule-derived'}) | {_f(s['accuracy'])} | {_f(s['precision_macro'])} | {_f(s['recall_macro'])} | {_f(s['f1_macro'])} {_ci(s['f1_macro_ci95'])} | {_f(s['f1_weighted'])} | {s['n_samples']} |")
    A("\n### Normal vs defective detection, severity quality and calibration\n")
    A("| Modality | AUROC | Sensitivity | Specificity | Severity QWK | Severity MAE (levels) | Critical recall | ECE |\n|---|---|---|---|---|---|---|---|")
    for mod, e in task_evals.items():
        d, s = e["detection"], e.get("sev", {})
        A(f"| {mod} | {_f(d['auroc'])} | {_f(d['sensitivity'])} | {_f(d['specificity'])} | {_f(s.get('qwk'))} | {_f(s.get('mae_levels'))} | {_f(s.get('critical_recall'))} | {_f(e['calibration']['ece'])} |")
    A("\nCritical recall = share of truly *Critical* images that were also predicted Critical (missing one is the costly error). ECE = expected calibration error (lower is better).")
    if "IR" in ev and "sev" in ev["IR"]:
        A("\n> IR severity numbers measure **agreement with the illustrative rule in `labels.py`**, not with measured power loss. They show the model can reproduce that mapping from thermal images; they do not validate the mapping.")
    A("\n## 3. Multi-task vs single-task baselines (same backbone, recipe and test split)\n")
    A("| Model | Modality | Task | Macro-F1 | Accuracy |\n|---|---|---|---|---|")
    for r in ctx["comparison"]:
        A(f"| {r['model']} | {r['modality']} | {r['task']} | {_f(r['f1_macro'])} | {_f(r['accuracy'])} |")
    A("")
    for mod in task_evals:
        for task, key in (("classification", "cls"), ("severity", "sev")):
            a = next((r for r in ctx["comparison"] if r["model"].startswith("Multi") and r["modality"] == mod and r["task"] == task), None)
            b = next((r for r in ctx["comparison"] if r["model"] == f"Single-task: {task}" and r["modality"] == mod and r["task"] == task), None)
            if a and b: A("- " + compare_sentence("multi-task", a["f1_macro"], "single-task", b["f1_macro"], f"{mod} {task} macro-F1"))
    p = ctx["params"]; t = ctx["timing"]
    A(f"\n**Cost.** One shared model: {p['mtl']/1e6:.1f} M parameters, {t['mtl_ms']:.1f} ms per image on `{t['device']}` for *both* outputs. "
      f"Two separate single-task models would need {p['two_single']/1e6:.1f} M parameters and about {t['two_single_ms']:.1f} ms (two forward passes).\n")
    A("## 4. Explainability (Grad-CAM / Grad-CAM++ on the shared backbone)\n")
    A("Deletion test on correctly predicted test images: lower AUC than the random-order baseline means blanking the highlighted pixels hurts the prediction more than blanking random pixels (the map is faithful to the model).\n")
    A("| Modality | Head | Method | n | Deletion AUC (CAM) | Deletion AUC (random) | Share of images where CAM beats random |\n|---|---|---|---|---|---|---|")
    for mod, d in ctx["faith"].items():
        for head in ("defect", "severity"):
            for method, r in d.get(head, {}).items():
                A(f"| {mod} | {'classification' if head == 'defect' else 'severity'} | {method} | {r['n']} | {_f(r['deletion_auc_cam'])} | {_f(r['deletion_auc_random'])} | {_f(r['fraction_better_than_random'], 2)} |")
        ag = d.get("cls_vs_sev_agreement")
        if ag: A(f"\n- {mod}: classification-head and severity-head heatmaps correlate at r = {_f(ag['pearson_mean'])} and overlap (IoU of top-20% regions) = {_f(ag['iou_top20_mean'])} (n={ag['n']}).")
    A("\n## 5. Limitations that apply to every number above\n")
    A("- RGB metrics evaluate modality recognition only, not RGB defect classification. The source folder class is used only to preserve source proportions across splits.")
    A("- Single train/val/test split and a single seed; use the confidence intervals, and repeat with other seeds before claiming a difference.")
    A("- ELPV severity is the dataset's annotation of defect probability, not measured power loss. IR severity is rule-derived.")
    A("- IR images are low-resolution thermal crops; the published Raptor Maps multiclass benchmarks (ResNet-18/EfficientNet/ViT/Swin, ~0.69-0.73 accuracy) used different splits and are context, not a like-for-like comparison.")
    A("- Grad-CAM shows model attention. It is not evidence of a physical defect location.")
    A("- GAN-based augmentation from the architecture diagram is **not** used in this run (classical augmentation only).")
    for x in ctx.get("extra", []): A(f"- {x}")
    md = "\n".join(lines) + "\n"
    path.write_text(md, encoding="utf-8")
    return md


def dump_json(obj, path: Path):
    def conv(o):
        if isinstance(o, (np.floating, np.integer)): return o.item()
        if isinstance(o, np.ndarray): return o.tolist()
        raise TypeError(type(o))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, default=conv), encoding="utf-8")


def build_comparison(ev_mtl: dict, ev_cls_only: dict, ev_sev_only: dict) -> list[dict]:
    """Rows for the multi-task vs single-task table. Single-task models only contribute the task they were trained for."""
    rows = []
    for mod in (name for name in ev_mtl if name != "modality_task"):
        for name, ev in (("Multi-task (shared backbone)", ev_mtl), ("Single-task: classification", ev_cls_only)):
            c = ev[mod]["cls"]
            rows.append({"model": name, "modality": mod, "task": "classification", "f1_macro": c["f1_macro"], "accuracy": c["accuracy"]})
        for name, ev in (("Multi-task (shared backbone)", ev_mtl), ("Single-task: severity", ev_sev_only)):
            if "sev" in ev.get(mod, {}):
                s = ev[mod]["sev"]
                rows.append({"model": name, "modality": mod, "task": "severity", "f1_macro": s["f1_macro"], "accuracy": s["accuracy"]})
    return rows
