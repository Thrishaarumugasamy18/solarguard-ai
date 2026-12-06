"""Explainability layer of the diagram:
  Grad-CAM / Grad-CAM++ on the classification head, the same on the severity head, then heatmap fusion.
All maps are computed on the shared backbone's last convolutional block (layer4) of the REAL trained model.

Faithfulness check ("deletion"): progressively blank the most salient pixels and watch the predicted-class
probability. A faithful map makes the probability fall faster than blanking pixels in random order.
Lower deletion-AUC than the random baseline  =>  the map points at pixels the model really uses.
(It supports - not proves - that the heatmap is meaningful, and it says nothing about physical defects.)
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from . import labels as L
from .data import MEAN, STD
from .model import mask_class_logits, valid_masks


def _cam(act: torch.Tensor, grad: torch.Tensor, method: str) -> torch.Tensor:
    if method == "gradcampp":
        g2, g3 = grad ** 2, grad ** 3
        denom = 2 * g2 + act.sum(dim=(2, 3), keepdim=True) * g3
        denom = torch.where(denom != 0, denom, torch.ones_like(denom))
        weights = ((g2 / denom) * torch.relu(grad)).sum(dim=(2, 3), keepdim=True)
    else:
        weights = grad.mean(dim=(2, 3), keepdim=True)
    cam = torch.relu((weights * act).sum(1))                       # (B, h, w)
    peak = cam.flatten(1).max(1).values.clamp_min(1e-12)
    return cam / peak[:, None, None]


def compute_cams(model, x: torch.Tensor, modality: torch.Tensor, method: str = "gradcam", target: dict | None = None):
    """Returns {head: (cam (B,H,W) in [0,1] at input resolution, target class (B,))} for 'defect' and 'severity'.
    If `target` is None each head explains its own predicted class."""
    model.eval()
    masks = valid_masks(x.device)
    store: dict = {}
    handle = model.backbone.layer4.register_forward_hook(lambda m, i, o: store.__setitem__("act", o))
    try:
        with torch.enable_grad():
            out = model(x)
            act = store["act"]
            logits = {"defect": mask_class_logits(out["defect"], modality, masks), "severity": out["severity"]}
            res = {}
            for head, lg in logits.items():
                tgt = lg.argmax(1) if target is None or head not in target else target[head]
                score = lg.gather(1, tgt[:, None]).sum()
                grad = torch.autograd.grad(score, act, retain_graph=True)[0]
                cam = _cam(act.detach(), grad.detach(), method)
                cam = F.interpolate(cam[:, None], size=x.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
                lo = cam.flatten(1).min(1).values[:, None, None]; hi = cam.flatten(1).max(1).values[:, None, None]
                res[head] = ((cam - lo) / (hi - lo).clamp_min(1e-12), tgt.detach())
    finally:
        handle.remove()
    return res


def fuse(cam_cls: torch.Tensor, cam_sev: torch.Tensor) -> torch.Tensor:
    """Heatmap fusion: mean of the two normalised maps, renormalised to [0,1]."""
    f = (cam_cls + cam_sev) / 2
    lo = f.flatten(1).min(1).values[:, None, None]; hi = f.flatten(1).max(1).values[:, None, None]
    return (f - lo) / (hi - lo).clamp_min(1e-12)


def agreement(cam_a: torch.Tensor, cam_b: torch.Tensor, top: float = 0.2) -> dict:
    """How much do the classification and severity heatmaps look at the same pixels?"""
    a, b = cam_a.flatten(1), cam_b.flatten(1)
    a_c, b_c = a - a.mean(1, keepdim=True), b - b.mean(1, keepdim=True)
    pear = (a_c * b_c).sum(1) / (a_c.norm(dim=1) * b_c.norm(dim=1)).clamp_min(1e-12)
    k = max(1, int(top * a.shape[1]))
    ta = torch.zeros_like(a, dtype=torch.bool).scatter_(1, a.topk(k, 1).indices, True)
    tb = torch.zeros_like(b, dtype=torch.bool).scatter_(1, b.topk(k, 1).indices, True)
    iou = (ta & tb).sum(1).float() / (ta | tb).sum(1).clamp_min(1).float()
    return {"pearson": pear.cpu().numpy(), "iou_top20": iou.cpu().numpy()}


@torch.no_grad()
def deletion_curves(model, x: torch.Tensor, modality: torch.Tensor, cam: torch.Tensor, head: str, target: torch.Tensor, steps: int = 11):
    """(B, steps) probability of `target` as the top-k% most salient pixels are blanked (0 = dataset mean)."""
    model.eval(); masks = valid_masks(x.device)
    B, _, H, W = x.shape
    order = cam.flatten(1).argsort(1, descending=True)
    ranks = torch.empty_like(order).scatter_(1, order, torch.arange(H * W, device=x.device).expand(B, -1))
    curves = []
    for f in np.linspace(0, 1, steps):
        m = (ranks < int(round(f * H * W))).view(B, 1, H, W)
        out = model(x.masked_fill(m, 0.0))
        lg = mask_class_logits(out["defect"], modality, masks) if head == "defect" else out["severity"]
        curves.append(torch.softmax(lg, 1).gather(1, target[:, None])[:, 0])
    return torch.stack(curves, 1).cpu().numpy()


def _trapz(y: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Trapezoid-rule area per row (np.trapz was renamed/removed across NumPy versions)."""
    return ((y[:, 1:] + y[:, :-1]) / 2.0 * np.diff(x)[None, :]).sum(1)


def _batch(ds, picks, device):
    items = [ds[k] for k in picks]
    x = torch.stack([it[0] for it in items]).to(device)
    mod = torch.stack([it[1] for it in items]).to(device)
    return x, mod


def evaluate_faithfulness(model, ds_test, P: dict, device: str, n_per_modality: int = 60, methods=("gradcam", "gradcampp"), seed: int = 0) -> dict:
    """Deletion test on correctly-predicted test samples, per modality / head / CAM method."""
    rng = np.random.default_rng(seed)
    pos = {int(i): k for k, i in enumerate(P["idx"])}                       # record idx -> row in P
    ds_pos = {int(i): k for k, i in enumerate(ds_test.idx)}                 # record idx -> position in dataset
    results: dict = {}
    for mod in (L.EL, L.IR):
        name = L.MODALITY_NAMES[mod]
        rows = np.where(P["modality"] == mod)[0]
        pred_c, pred_s = P["cls_prob"].argmax(1), P["sev_prob"].argmax(1)
        for head in ("defect", "severity"):
            if head == "defect":
                ok = rows[pred_c[rows] == P["y_cls"][rows]]
            else:
                ok = rows[(pred_s[rows] == P["y_sev"][rows]) & P["sev_sup"][rows] & (pred_s[rows] > 0)]   # correct, non-normal severity
            if len(ok) == 0:
                continue
            ok = rng.choice(ok, min(n_per_modality, len(ok)), replace=False)
            picks = [ds_pos[int(P["idx"][r])] for r in ok]
            for method in methods:
                parts_cam, parts_rnd = [], []
                for lo in range(0, len(picks), 16):                      # chunks keep GPU memory modest
                    x, md = _batch(ds_test, picks[lo:lo + 16], device)
                    cam, tgt = compute_cams(model, x, md, method)[head]
                    parts_cam.append(deletion_curves(model, x, md, cam, head, tgt))
                    parts_rnd.append(deletion_curves(model, x, md, torch.rand_like(cam), head, tgt))
                c_cam, c_rnd = np.concatenate(parts_cam), np.concatenate(parts_rnd)
                xs = np.linspace(0, 1, c_cam.shape[1])
                auc_c, auc_r = _trapz(c_cam, xs), _trapz(c_rnd, xs)
                results.setdefault(name, {}).setdefault(head, {})[method] = {
                    "n": int(len(ok)), "deletion_auc_cam": float(auc_c.mean()), "deletion_auc_random": float(auc_r.mean()),
                    "fraction_better_than_random": float((auc_c < auc_r).mean()),
                    "curve_cam": c_cam.mean(0).tolist(), "curve_random": c_rnd.mean(0).tolist(), "x": xs.tolist()}
            # classification-vs-severity map agreement (once per modality, using the configured default method)
        sel = [ds_pos[int(P["idx"][r])] for r in rng.choice(rows, min(n_per_modality, len(rows)), replace=False)]
        pear, iou = [], []
        for lo in range(0, len(sel), 16):
            x, md = _batch(ds_test, sel[lo:lo + 16], device)
            cams = compute_cams(model, x, md, "gradcam")
            a = agreement(cams["defect"][0], cams["severity"][0]); pear.append(a["pearson"]); iou.append(a["iou_top20"])
        ag = {"pearson": np.concatenate(pear), "iou_top20": np.concatenate(iou)}
        results.setdefault(name, {})["cls_vs_sev_agreement"] = {"pearson_mean": float(ag["pearson"].mean()), "iou_top20_mean": float(ag["iou_top20"].mean()), "n": int(len(ag["iou_top20"]))}
    return results


def gallery(model, ds_test, P: dict, device: str, per_modality: int = 6, method: str = "gradcam", seed: int = 1) -> list[dict]:
    """Samples for the heatmap figure: mix of correct and wrong predictions, with fused overlay."""
    rng = np.random.default_rng(seed)
    ds_pos = {int(i): k for k, i in enumerate(ds_test.idx)}
    pred_c, pred_s = P["cls_prob"].argmax(1), P["sev_prob"].argmax(1)
    out = []
    mean, std = np.array(MEAN)[:, None, None], np.array(STD)[:, None, None]
    for mod in (L.EL, L.IR):
        rows = np.where(P["modality"] == mod)[0]
        defect_rows = rows[P["y_cls"][rows] != 0]
        normal_rows = rows[P["y_cls"][rows] == 0]
        pick = list(rng.choice(defect_rows, min(per_modality - 1, len(defect_rows)), replace=False)) if len(defect_rows) else []
        pick += list(rng.choice(normal_rows, min(1, len(normal_rows)), replace=False)) if len(normal_rows) else []
        if not pick:
            continue
        x, md = _batch(ds_test, [ds_pos[int(P["idx"][r])] for r in pick], device)
        cams = compute_cams(model, x, md, method)
        fused = fuse(cams["defect"][0], cams["severity"][0])
        img = (x.cpu().numpy() * std + mean)[:, 0].clip(0, 1)
        for j, r in enumerate(pick):
            out.append({"modality": L.MODALITY_NAMES[mod], "image": img[j], "cam_cls": cams["defect"][0][j].cpu().numpy(),
                        "cam_sev": cams["severity"][0][j].cpu().numpy(), "fused": fused[j].cpu().numpy(),
                        "true_cls": L.CLASS_NAMES[int(P["y_cls"][r])], "pred_cls": L.CLASS_NAMES[int(pred_c[r])], "conf_cls": float(P["cls_prob"][r].max()),
                        "true_sev": L.SEVERITY_NAMES[int(P["y_sev"][r])], "pred_sev": L.SEVERITY_NAMES[int(pred_s[r])], "conf_sev": float(P["sev_prob"][r].max()),
                        "sev_supervised": bool(P["sev_sup"][r]), "record_idx": int(P["idx"][r])})
    return out
