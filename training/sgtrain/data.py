"""Dataset indexing, stratified splitting and sampling weights (no PyTorch needed)."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from . import labels as L


class DatasetNotFound(FileNotFoundError):
    pass


@dataclass
class Index:
    """One row per image. All arrays have the same length."""
    paths: np.ndarray        # str, absolute
    modality: np.ndarray     # 0 = EL, 1 = IR
    cls: np.ndarray          # unified classification target
    sev: np.ndarray          # 0..3 for EL, -1 for IR (masked)
    source_name: np.ndarray  # original label text (EL probability as text, IR class name)
    module_type: np.ndarray  # 'mono'/'poly' for EL, '' for IR

    def __len__(self) -> int:
        return len(self.paths)

    def subset(self, mask_or_idx) -> "Index":
        return Index(*(getattr(self, f)[mask_or_idx] for f in
                       ("paths", "modality", "cls", "sev", "source_name", "module_type")))

    @staticmethod
    def concat(items: list["Index"]) -> "Index":
        return Index(*(np.concatenate([getattr(i, f) for i in items]) for f in
                       ("paths", "modality", "cls", "sev", "source_name", "module_type")))


def _empty() -> Index:
    return Index(np.array([], dtype=object), np.array([], dtype=int), np.array([], dtype=int),
                 np.array([], dtype=int), np.array([], dtype=object), np.array([], dtype=object))


# ----------------------------------------------------------------------------------------------- ELPV
def load_elpv_index(root: str | Path, defect_min_prob: float = 0.0) -> Index:
    """root contains labels.csv and images/ (clone of github.com/zae-bayern/elpv-dataset).
    labels.csv has no header: ``images/cell0001.png 1.0 mono``."""
    root = Path(root)
    csv = root / "labels.csv"
    if not csv.is_file():
        raise DatasetNotFound(f"ELPV labels not found at '{csv}'. Clone https://github.com/zae-bayern/elpv-dataset into '{root}'.")
    paths, cls, sev, src, typ = [], [], [], [], []
    for n, line in enumerate(csv.read_text(encoding="utf-8").splitlines(), 1):
        parts = line.split()
        if not parts:
            continue
        if len(parts) != 3:
            raise ValueError(f"{csv}:{n}: expected 'path probability type', got {line!r}")
        rel, prob, kind = parts
        p = root / rel
        if not p.is_file():
            raise DatasetNotFound(f"ELPV image listed in labels.csv is missing: {p}")
        paths.append(str(p)); cls.append(L.el_class(float(prob), defect_min_prob))
        sev.append(L.el_severity_level(float(prob))); src.append(prob); typ.append(kind)
    if not paths:
        raise ValueError(f"{csv} is empty")
    n = len(paths)
    return Index(np.array(paths, dtype=object), np.full(n, L.MODALITY_EL), np.array(cls), np.array(sev),
                 np.array(src, dtype=object), np.array(typ, dtype=object))


# -------------------------------------------------------------------------------------------------- IR
def load_ir_index(root: str | Path, max_per_class: int | None = None, seed: int = 0) -> Index:
    """root contains module_metadata.json and images/ (github.com/RaptorMaps/InfraredSolarModules).
    Falls back to a folder-per-class layout (root/<ClassName>/*.jpg|png) if no metadata file exists."""
    root = Path(root)
    meta = root / "module_metadata.json"
    items: list[tuple[Path, str]] = []
    if meta.is_file():
        data = json.loads(meta.read_text(encoding="utf-8"))
        records = list(data.values()) if isinstance(data, dict) else list(data)
        for r in records:
            if "image_filepath" not in r or "anomaly_class" not in r:
                raise ValueError(f"{meta}: records need 'image_filepath' and 'anomaly_class'; first record is {r!r}")
            items.append((root / r["image_filepath"], str(r["anomaly_class"])))
    else:
        for cname in [L.IR_NORMAL_NAME] + L.IR_CLASSES:
            d = root / cname
            if d.is_dir():
                items += [(p, cname) for p in sorted(d.iterdir()) if p.suffix.lower() in (".jpg", ".jpeg", ".png")]
        if not items:
            raise DatasetNotFound(f"No IR data found in '{root}'. Expected module_metadata.json + images/ "
                                  f"(or one sub-folder per class). Get it from the Raptor Maps InfraredSolarModules repository.")
    if max_per_class:
        rng = np.random.default_rng(seed)
        by: dict[str, list] = {}
        for it in items:
            by.setdefault(it[1], []).append(it)
        items = []
        for k in sorted(by):
            lst = by[k]
            keep = rng.permutation(len(lst))[:max_per_class]
            items += [lst[i] for i in sorted(keep)]
    missing = [str(p) for p, _ in items[:50] if not p.is_file()]
    if missing:
        raise DatasetNotFound(f"IR image files are missing, e.g. {missing[0]}")
    n = len(items)
    return Index(np.array([str(p) for p, _ in items], dtype=object), np.full(n, L.MODALITY_IR),
                 np.array([L.ir_class(c) for _, c in items]), np.full(n, L.SEV_IGNORE),
                 np.array([c for _, c in items], dtype=object), np.array([""] * n, dtype=object))


def load_gray(path: str) -> np.ndarray:
    """Any JPG/PNG -> uint8 (H, W) grayscale array."""
    with Image.open(path) as im:
        return np.asarray(im.convert("L"), dtype=np.uint8)


# ------------------------------------------------------------------------------------------ splitting
def stratified_split(keys: np.ndarray, fractions=(0.70, 0.15, 0.15), seed: int = 42) -> np.ndarray:
    """Return an int array (0=train, 1=val, 2=test). Every stratum with >=3 members appears in all three splits."""
    keys = np.asarray(keys).astype(str)
    if abs(sum(fractions) - 1.0) > 1e-6:
        raise ValueError("fractions must sum to 1")
    rng = np.random.default_rng(seed)
    out = np.zeros(len(keys), dtype=int)
    for k in sorted(set(keys.tolist())):
        idx = np.where(keys == k)[0]
        idx = idx[rng.permutation(len(idx))]
        n = len(idx)
        n_val = int(round(n * fractions[1])); n_test = int(round(n * fractions[2]))
        if n >= 3:
            n_val, n_test = max(1, n_val), max(1, n_test)
        while n_val + n_test >= n and n > 1:  # always keep at least one training sample
            if n_val >= n_test and n_val > 0: n_val -= 1
            elif n_test > 0: n_test -= 1
            else: break
        out[idx[:n_val]] = 1
        out[idx[n_val:n_val + n_test]] = 2
    return out


def split_keys(index: Index) -> np.ndarray:
    """Stratify by modality + class (+ severity level for EL) so rare IR classes and EL severity levels are all represented."""
    return np.array([f"{m}|{c}|{s}" for m, c, s in zip(index.modality, index.cls, index.sev)])


def sampling_weights(modality: np.ndarray, cls: np.ndarray, el_fraction: float = 0.4, alpha: float = 0.5) -> np.ndarray:
    """Per-sample probabilities for a WeightedRandomSampler.

    Each modality gets a fixed share of every epoch (EL is small but is the ONLY source of severity labels, so it is
    over-sampled). Inside a modality, classes are re-weighted by count**-alpha (0 = natural frequencies, 1 = fully balanced)."""
    modality, cls = np.asarray(modality), np.asarray(cls)
    present = [m for m in (L.MODALITY_EL, L.MODALITY_IR) if (modality == m).any()]
    share = {L.MODALITY_EL: el_fraction, L.MODALITY_IR: 1.0 - el_fraction}
    total = sum(share[m] for m in present)
    w = np.zeros(len(modality), dtype=float)
    for m in present:
        mm = modality == m
        counts = {c: (cls[mm] == c).sum() for c in np.unique(cls[mm])}
        cw = np.array([float(counts[c]) ** (-alpha) for c in cls[mm]])
        w[mm] = (share[m] / total) * cw / cw.sum()
    return w


def make_splits(index: Index, seed: int = 42, fractions=(0.70, 0.15, 0.15)) -> dict:
    """Stratified train/val/test Index objects (+ the raw assignment array for saving)."""
    assign = stratified_split(split_keys(index), fractions, seed)
    return {"train": index.subset(assign == 0), "val": index.subset(assign == 1), "test": index.subset(assign == 2),
            "assignment": assign}
