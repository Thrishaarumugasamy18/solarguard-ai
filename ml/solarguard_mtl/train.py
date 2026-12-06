"""Joint training with auxiliary modality and ELPV cell-type objectives:
L = w_cls * L_cls + w_sev * L_sev + w_modality * L_modality + w_cell_type * L_cell_type.

* L_cls  - cross-entropy on the shared classification head with logits masked to the sample's modality
* L_sev  - cross-entropy on the severity head, only for samples that carry a (dataset or rule) severity label
* L_modality - EL / IR / RGB classification, available for every sample
* L_cell_type - ELPV mono / poly classification, supervised on EL samples only
RGB images contribute only to L_modality; no RGB defect or severity labels are invented.
Single-task baselines reuse this recipe with one of w_sev or w_cls set to zero.
"""
from __future__ import annotations

import copy
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import labels as L
from .evaluate import predict, selection_score
from .model import SharedBackboneMTL, mask_class_logits, valid_masks


def set_seed(seed: int):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def get_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def class_weights(recs, idx, key: str, n: int, only_sup: bool = False) -> torch.Tensor:
    """Inverse-sqrt-frequency weights (normalised to mean 1 over present classes)."""
    cnt = np.zeros(n)
    for i in idx:
        r = recs[i]
        if only_sup and not r["sev_sup"]:
            continue
        if r[key] < 0:
            continue
        cnt[r[key]] += 1
    w = np.where(cnt > 0, 1.0 / np.sqrt(np.maximum(cnt, 1)), 0.0)
    if w.sum() > 0:
        w = w / w[cnt > 0].mean()
    return torch.tensor(w, dtype=torch.float32)


def train_model(recs, splits, loaders, cfg, w_cls: float, w_sev: float, tag: str, log=print):
    """Returns (model with best weights loaded, history list[dict])."""
    set_seed(cfg.seed)
    device = get_device()
    model = SharedBackboneMTL(cfg.backbone, cfg.pretrained).to(device)
    masks = valid_masks(device)
    tr = splits[0]
    cw = class_weights(recs, tr, "cls", L.N_CLASSES).to(device)
    sw = class_weights(recs, tr, "sev", L.N_SEVERITY, only_sup=True).to(device)
    mw = class_weights(recs, tr, "modality", L.N_MODALITIES).to(device)
    ctw = class_weights(recs, tr, "cell_type", L.N_CELL_TYPES).to(device)

    head_params = (
        list(model.defect_head.parameters())
        + list(model.severity_head.parameters())
        + list(model.modality_head.parameters())
        + list(model.cell_type_head.parameters())
    )
    opt = torch.optim.AdamW([{"params": model.backbone.parameters(), "lr": cfg.lr_backbone},
                             {"params": head_params, "lr": cfg.lr_heads}], weight_decay=cfg.weight_decay)
    steps = cfg.epochs * max(len(loaders["train"]), 1)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[cfg.lr_backbone, cfg.lr_heads], total_steps=steps, pct_start=0.15)
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")

    best, best_state, bad, history = -1.0, None, 0, []
    for epoch in range(1, cfg.epochs + 1):
        model.train(); t0 = time.time(); tot = {"loss": 0.0, "cls": 0.0, "sev": 0.0, "modality": 0.0, "cell_type": 0.0, "n": 0}
        for x, mod, yc, ys, sup, idx in loaders["train"]:
            x, mod, yc, ys, sup = (t.to(device, non_blocking=True) for t in (x, mod, yc, ys, sup))
            ctype = torch.tensor(
                [recs[int(i)]["cell_type"] for i in idx], dtype=torch.long, device=device
            )
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device, enabled=device == "cuda"):
                out = model(x)
            has_cls = yc >= 0
            if has_cls.any():
                lc = F.cross_entropy(
                    mask_class_logits(out["defect"].float()[has_cls], mod[has_cls], masks),
                    yc[has_cls],
                    weight=cw,
                )
            else:
                lc = out["defect"].sum() * 0.0
            if sup.any():
                ls = F.cross_entropy(out["severity"].float()[sup], ys[sup], weight=sw)
            else:
                ls = out["severity"].sum() * 0.0
            lm = F.cross_entropy(out["modality"].float(), mod, weight=mw)
            has_cell_type = ctype >= 0
            if has_cell_type.any():
                lct = F.cross_entropy(
                    out["cell_type"].float()[has_cell_type],
                    ctype[has_cell_type],
                    weight=ctw,
                )
            else:
                lct = out["cell_type"].sum() * 0.0
            modality_weight = cfg.w_modality if cfg.use_rgb else 0.0
            loss = w_cls * lc + w_sev * ls + modality_weight * lm + cfg.w_cell_type * lct
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            b = x.size(0)
            tot["loss"] += loss.item() * b
            tot["cls"] += lc.item() * b
            tot["sev"] += ls.item() * b
            tot["modality"] += lm.item() * b
            tot["cell_type"] += lct.item() * b
            tot["n"] += b
        val = predict(model, loaders["val"], device)
        score, parts = selection_score(
            val,
            use_cls=w_cls > 0,
            use_sev=w_sev > 0,
            use_modality=cfg.use_rgb,
        )
        row = {"epoch": epoch, "train_loss": tot["loss"] / tot["n"], "train_cls_loss": tot["cls"] / tot["n"], "train_sev_loss": tot["sev"] / tot["n"],
               "train_modality_loss": tot["modality"] / tot["n"],
               "train_cell_type_loss": tot["cell_type"] / tot["n"],
               "val_score": score, **{f"val_{k}": v for k, v in parts.items()}, "seconds": time.time() - t0}
        history.append(row)
        log(f"[{tag}] epoch {epoch:02d}  loss {row['train_loss']:.3f}  val score {score:.3f}  ({row['seconds']:.0f}s)")
        if score > best:
            best, bad, best_state = score, 0, copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
        else:
            bad += 1
            if bad >= cfg.patience:
                log(f"[{tag}] early stop (no improvement for {cfg.patience} epochs)"); break
    model.load_state_dict(best_state)
    return model.to(device).eval(), history
