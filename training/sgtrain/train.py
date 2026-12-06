"""Training, prediction, Grad-CAM evaluation and latency benchmarking (requires PyTorch + torchvision)."""
from __future__ import annotations

import copy
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler

from . import labels as L
from . import xai_eval
from .data import Index, sampling_weights
from .evaluation import evaluate, softmax, validation_score
from .metrics import spearman
from .model import MultiTaskNet
from .torch_data import SolarDataset, normalise_gray_batch

_MOD = {"EL": L.MODALITY_EL, "IR": L.MODALITY_IR}


@dataclass
class TrainConfig:
    name: str = "mtl_el_ir"
    backbone: str = "efficientnet_b0"
    pretrained: bool = True          # ImageNet initialisation (needs internet once, to download weights)
    tasks: tuple = ("cls", "sev")    # ("cls",), ("sev",) or both -> single-task baselines vs multi-task
    modalities: tuple = ("EL", "IR")
    epochs: int = 12
    batch_size: int = 32
    lr: float = 5e-4                 # peak learning rate of the one-cycle schedule
    weight_decay: float = 1e-4
    w_cls: float = 1.0               # joint loss  L = w_cls * L_cls + w_sev * L_sev   (see architecture diagram)
    w_sev: float = 1.0
    label_smoothing: float = 0.0
    el_fraction: float = 0.4
    alpha: float = 0.5
    samples_per_epoch: int = 6000
    patience: int = 5
    grad_clip: float = 1.0
    amp: bool = True
    image_size: int = 224
    num_workers: int = 0             # keep 0 on Windows unless you know you need more
    seed: int = 42

    def to_dict(self) -> dict:
        return asdict(self)


def set_seed(seed: int) -> None:
    import random
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def pick_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@torch.no_grad()
def predict_dataset(model, ds: SolarDataset, device, batch_size: int = 64, amp: bool = False) -> dict:
    model.eval()
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    cls_out, sev_out = [], []
    for x, *_ in loader:
        with torch.autocast(device_type=device.type, enabled=amp and device.type == "cuda"):
            out = model(x.to(device, non_blocking=True))
        cls_out.append(out["defect"].float().cpu()); sev_out.append(out["severity"].float().cpu())
    return {"cls_logits": torch.cat(cls_out).numpy(), "sev_logits": torch.cat(sev_out).numpy()}


def predict(model, index: Index, device, size: int = 224, batch_size: int = 64) -> dict:
    return predict_dataset(model, SolarDataset(index, size, train=False), device, batch_size)


def _zero(device):
    return torch.zeros((), device=device)


def train_model(cfg: TrainConfig, train_index: Index, val_index: Index, device, log=print):
    """Returns (model with the best-validation weights loaded, history list[dict], best_epoch)."""
    set_seed(cfg.seed)
    mods = [_MOD[m] for m in cfg.modalities]
    tr = train_index.subset(np.isin(train_index.modality, mods))
    va = val_index.subset(np.isin(val_index.modality, mods))
    if len(tr) < cfg.batch_size:
        raise ValueError(f"Only {len(tr)} training images for modalities {cfg.modalities}; need at least one batch.")
    if "sev" in cfg.tasks and not (tr.sev >= 0).any():
        raise ValueError("Severity task requested but there are no EL training images (IR has no severity labels).")

    log(f"[{cfg.name}] train={len(tr)} val={len(va)} tasks={cfg.tasks} modalities={cfg.modalities} device={device}")
    train_ds, val_ds = SolarDataset(tr, cfg.image_size, train=True), SolarDataset(va, cfg.image_size, train=False)
    gen = torch.Generator().manual_seed(cfg.seed)
    weights = sampling_weights(tr.modality, tr.cls, cfg.el_fraction, cfg.alpha)
    n_draw = max(cfg.batch_size, min(cfg.samples_per_epoch, len(tr) * 4))
    sampler = WeightedRandomSampler(torch.as_tensor(weights, dtype=torch.double), num_samples=n_draw,
                                    replacement=True, generator=gen)
    loader = DataLoader(train_ds, batch_size=cfg.batch_size, sampler=sampler, num_workers=cfg.num_workers,
                        drop_last=True, pin_memory=device.type == "cuda")

    model = MultiTaskNet(cfg.backbone, pretrained=cfg.pretrained).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg.lr, total_steps=cfg.epochs * len(loader), pct_start=0.3)
    use_amp = cfg.amp and device.type == "cuda"
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    except (AttributeError, TypeError):
        scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    history, best_score, best_state, best_epoch, stale = [], -1.0, None, 0, 0
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        t0 = time.time()
        tot = {"loss": 0.0, "cls": 0.0, "sev": 0.0}
        for x, y_cls, y_sev, _mod in loader:
            x, y_cls, y_sev = x.to(device, non_blocking=True), y_cls.to(device), y_sev.to(device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                out = model(x)
            l_cls = (F.cross_entropy(out["defect"].float(), y_cls, label_smoothing=cfg.label_smoothing)
                     if "cls" in cfg.tasks else _zero(device))
            m = y_sev >= 0                          # IR samples carry no severity label -> excluded from the loss
            l_sev = (F.cross_entropy(out["severity"].float()[m], y_sev[m])
                     if ("sev" in cfg.tasks and bool(m.any())) else _zero(device))
            loss = cfg.w_cls * l_cls + cfg.w_sev * l_sev
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            scaler.step(opt); scaler.update(); sched.step()
            tot["loss"] += float(loss); tot["cls"] += float(l_cls); tot["sev"] += float(l_sev)
        nb = max(1, len(loader))

        pred = predict_dataset(model, val_ds, device, amp=use_amp)
        res = evaluate(pred["cls_logits"] if "cls" in cfg.tasks else None,
                       pred["sev_logits"] if "sev" in cfg.tasks else None, va)
        score = validation_score(res)
        row = {"epoch": epoch, "train_loss": tot["loss"] / nb, "train_cls_loss": tot["cls"] / nb,
               "train_sev_loss": tot["sev"] / nb, "lr": sched.get_last_lr()[0], "seconds": time.time() - t0,
               "val_score": score}
        if "classification" in res:
            row["val_cls_acc"] = res["classification"]["overall"]["accuracy"]
            row["val_cls_macro_f1"] = res["classification"]["overall"]["macro_f1"]
        if "severity_el" in res:
            row["val_sev_macro_f1"] = res["severity_el"]["summary"]["macro_f1"]
            row["val_sev_qwk"] = res["severity_el"]["ordinal"]["qwk"]
        history.append(row)
        log("  epoch {epoch:02d}  loss {train_loss:.3f}  val_score {val_score:.3f}  ({seconds:.0f}s)".format(**row))

        if score == score and score > best_score:
            best_score, best_epoch, stale = score, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= cfg.patience:
                log(f"  early stop (no improvement for {cfg.patience} epochs)")
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history, best_epoch


# ------------------------------------------------------------------------------------------- Grad-CAM
def _compute_cam():
    """Reuse the web app's Grad-CAM implementation so the notebook and the website share one code path."""
    backend = Path(__file__).resolve().parents[2] / "backend"
    if str(backend) not in sys.path:
        sys.path.insert(0, str(backend))
    from app.services.gradcam import compute_cam  # type: ignore
    return compute_cam


def explain(model, x: torch.Tensor, head: str, class_index: int, method: str = "gradcam") -> np.ndarray:
    """x: (1, 3, S, S) on the model's device. Returns a [0, 1] map from the last convolutional stage."""
    model.eval()
    return _compute_cam()(lambda t: model(t), model.cam_layer(), x, head, class_index, method)


def resize_map(cam: np.ndarray, size: int) -> np.ndarray:
    import cv2
    return np.clip(cv2.resize(cam, (size, size), interpolation=cv2.INTER_CUBIC), 0.0, 1.0).astype(np.float32)


def fuse_maps(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Heatmap fusion block of the architecture: average of the classification and severity maps, re-normalised."""
    f = (a + b) / 2.0
    peak = float(f.max())
    return f / peak if peak > 1e-12 else f


def gray224(ds: SolarDataset, i: int, size: int) -> np.ndarray:
    x = torch.from_numpy(ds.images[i]).float().div_(255.0)[None, None]
    return F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False, antialias=True)[0, 0].numpy()


def xai_faithfulness(model, index: Index, device, n_per_modality: int = 40, steps: int = 20, seed: int = 0,
                     size: int = 224, methods=("gradcam", "gradcampp", "random")) -> dict:
    """Deletion / insertion AUC of the explanation of the model's own predicted class, per modality and method."""
    rng = np.random.default_rng(seed)
    ds = SolarDataset(index, size, train=False)
    out: dict = {}
    model.eval()
    for name, m in _MOD.items():
        pool = np.where(index.modality == m)[0]
        if len(pool) == 0:
            continue
        chosen = rng.choice(pool, size=min(n_per_modality, len(pool)), replace=False)
        per_method: dict[str, list] = {k: [] for k in methods}
        for i in chosen:
            g = gray224(ds, int(i), size)
            x = normalise_gray_batch(torch.from_numpy(g)[None].float().to(device))
            with torch.no_grad():
                target = int(model(x)["defect"].argmax(dim=1))

            def score_fn(batch, _t=target):
                res = []
                for s in range(0, len(batch), 64):
                    t = normalise_gray_batch(torch.from_numpy(batch[s:s + 64]).float().to(device))
                    with torch.no_grad():
                        res.append(torch.softmax(model(t)["defect"].float(), dim=1)[:, _t].cpu().numpy())
                return np.concatenate(res)

            for method in methods:
                cam = (xai_eval.random_cam((size, size), rng) if method == "random"
                       else resize_map(explain(model, x, "defect", target, method), size))
                per_method[method].append(xai_eval.deletion_insertion(g, cam, score_fn, steps))
        out[name] = {k: xai_eval.aggregate(v) for k, v in per_method.items() if v}
    return out


def randomization_check(model, index: Index, device, n: int = 20, seed: int = 0, size: int = 224) -> dict:
    """Sanity check (Adebayo et al. 2018): if the explanation really depends on what the network learned, destroying the
    weights stage by stage (top first) must destroy the map. Reports mean Spearman correlation with the original map."""
    rng = np.random.default_rng(seed)
    ds = SolarDataset(index, size, train=False)
    chosen = rng.choice(len(index), size=min(n, len(index)), replace=False)
    if model.backbone_name.startswith("resnet"):
        stages = [("classifier heads", ["defect_head", "severity_head"]), ("layer4", ["backbone.layer4"]),
                  ("layer3", ["backbone.layer3"]), ("layer2", ["backbone.layer2"]), ("layer1", ["backbone.layer1"]),
                  ("stem (conv1+bn1)", ["backbone.conv1", "backbone.bn1"])]
    else:
        stages = [("classifier heads", ["defect_head", "severity_head"])] + [
            (f"features.{i}", [f"backbone.features.{i}"]) for i in range(8, -1, -1)
        ]
    corr: dict[str, list] = {s[0]: [] for s in stages}
    for i in chosen:
        g = gray224(ds, int(i), size)
        x = normalise_gray_batch(torch.from_numpy(g)[None].float().to(device))
        model.eval()
        with torch.no_grad():
            target = int(model(x)["defect"].argmax(dim=1))
        base = explain(model, x, "defect", target)
        rnd = copy.deepcopy(model)
        for label, names in stages:
            for nm in names:
                for mod in rnd.get_submodule(nm).modules():
                    if hasattr(mod, "reset_parameters"):
                        mod.reset_parameters()
            corr[label].append(spearman(base, explain(rnd, x, "defect", target)))
    res = {}
    for label, vals in corr.items():
        v = np.array([c for c in vals if c == c], dtype=float)
        res[label] = {"mean_spearman": float(v.mean()) if len(v) else float("nan"),
                      "sem": float(v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else float("nan"), "n": int(len(v))}
    return res


# ----------------------------------------------------------------------------------------- efficiency
@torch.no_grad()
def latency_ms(models: list, device, runs: int = 100, warmup: int = 10, size: int = 224, batch: int = 1) -> tuple[float, float]:
    """Mean/std milliseconds to run ALL given models, one after another, on one input batch."""
    x = torch.randn(batch, 3, size, size, device=device)
    for m in models:
        m.eval().to(device)
    times = []
    for r in range(warmup + runs):
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for m in models:
            m(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        if r >= warmup:
            times.append((time.perf_counter() - t0) * 1000.0)
    return float(np.mean(times)), float(np.std(times))
