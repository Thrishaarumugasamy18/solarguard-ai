"""Dataset discovery, record building, splitting and torch Dataset/loaders.

EL/IR labels are validated against their dataset layouts. Prepared RGB records carry modality labels
only; the loader never guesses RGB defect or severity labels.
"""
from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

from . import labels as L
from .metrics import stratified_split

try:
    import torch
    from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
    from torchvision import transforms as T
    HAVE_TORCH = True
except Exception:  # torch is only needed for training, not for label/metric logic
    torch = None; HAVE_TORCH = False
    class Dataset:  # type: ignore[no-redef]
        pass

IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


class DatasetLayoutError(RuntimeError):
    pass


# ---------------------------------------------------------------- discovery
def load_elpv_records(root: str | Path) -> list[dict]:
    """ELPV: labels.csv with whitespace-separated columns  <image path> <defect probability> <mono|poly>."""
    root = Path(root)
    csvs = list(root.rglob("labels.csv"))
    if not csvs:
        raise DatasetLayoutError(f"ELPV: no labels.csv found under '{root}'. Download the dataset (README step 1) and point Config.el_root at the folder that contains labels.csv and images/.")
    csv = csvs[0]
    recs, missing = [], 0
    for ln, line in enumerate(csv.read_text().splitlines(), 1):
        parts = line.strip().split()
        if not parts or parts[0].lower() in ("path", "image"):
            continue
        if len(parts) < 3:
            raise DatasetLayoutError(f"ELPV: {csv.name} line {ln} has {len(parts)} columns (expected path, probability, type): '{line}'")
        path = csv.parent / parts[0]
        if not path.is_file():
            missing += 1
            continue
        prob = float(parts[1])
        if not 0.0 <= prob <= 1.0:
            raise DatasetLayoutError(f"ELPV: probability {prob} out of range on line {ln}")
        cell_type = parts[2].lower()
        if cell_type not in L.CELL_TYPES:
            raise DatasetLayoutError(
                f"ELPV: unknown cell type {parts[2]!r} on line {ln}; expected mono or poly."
            )
        cls, sev = L.el_labels(prob)
        recs.append({"path": str(path), "modality": L.EL, "cls": cls, "sev": sev, "sev_sup": True,
                     "cell_type": L.CELL_TYPES[cell_type], "raw_label": f"{prob:.4f}", "meta": cell_type})
    if not recs:
        raise DatasetLayoutError(f"ELPV: labels.csv found at '{csv}' but none of its image paths exist next to it.")
    if missing:
        print(f"[ELPV] warning: {missing} image paths in labels.csv were not found and were skipped")
    return recs


def load_ir_records(root: str | Path, severity_mode: str = "rule") -> list[dict]:
    """Raptor Maps IR: module_metadata.json  {id: {"image_filepath": "images/0.jpg", "anomaly_class": "Cell"}, ...}.
    Fallback: folders named after the anomaly classes."""
    root = Path(root)
    metas = list(root.rglob("module_metadata.json"))
    recs: list[dict] = []
    if metas:
        meta_path = metas[0]
        meta = json.loads(meta_path.read_text())
        items = meta.items() if isinstance(meta, dict) else enumerate(meta)
        missing = 0
        for key, m in items:
            try:
                rel, anomaly = m["image_filepath"], m["anomaly_class"]
            except (KeyError, TypeError):
                raise DatasetLayoutError(f"IR: unexpected entry in {meta_path.name} (key {key}): {m!r}. Expected 'image_filepath' and 'anomaly_class'.")
            path = meta_path.parent / rel
            if not path.is_file():
                missing += 1
                continue
            cls, sev, sup = L.ir_labels(anomaly, severity_mode)
            recs.append({"path": str(path), "modality": L.IR, "cls": cls, "sev": sev, "sev_sup": sup,
                         "cell_type": -1, "raw_label": anomaly, "meta": str(key)})
        if missing:
            print(f"[IR] warning: {missing} image files listed in module_metadata.json were not found and were skipped")
    else:
        names = {L.NO_ANOMALY, *L.IR_ANOMALY_CLASSES}
        for d in root.rglob("*"):
            if d.is_dir() and d.name in names:
                for f in sorted(d.iterdir()):
                    if f.suffix.lower() in IMG_EXT:
                        cls, sev, sup = L.ir_labels(d.name, severity_mode)
                        recs.append({"path": str(f), "modality": L.IR, "cls": cls, "sev": sev, "sev_sup": sup,
                                     "cell_type": -1, "raw_label": d.name, "meta": f.stem})
    if not recs:
        raise DatasetLayoutError(f"IR: found neither module_metadata.json nor class folders under '{root}'. Download the Raptor Maps InfraredSolarModules dataset (README step 1) and point Config.ir_root at it.")
    return recs


def load_rgb_records(cache_root: str | Path) -> list[dict]:
    """Load prepared RGB samples for the auxiliary modality task (no defect labels are inferred)."""
    root = Path(cache_root).resolve()
    manifest = root / "manifest.csv"
    if not manifest.is_file():
        raise DatasetLayoutError(
            f"RGB: prepared manifest not found at '{manifest}'. Run "
            "`python ml/prepare_data.py --dataset-root <RGB dataset folder>` first."
        )

    recs = []
    with manifest.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        expected = {"path", "split", "source_class"}
        if not reader.fieldnames or not expected.issubset(reader.fieldnames):
            raise DatasetLayoutError(
                f"RGB: {manifest.name} must contain columns {sorted(expected)}."
            )
        for line, row in enumerate(reader, 2):
            split = row["split"].strip()
            if split not in {"train", "val", "test"}:
                raise DatasetLayoutError(
                    f"RGB: invalid split {split!r} on {manifest.name} line {line}."
                )
            path = (root / row["path"]).resolve()
            if not path.is_relative_to(root):
                raise DatasetLayoutError(
                    f"RGB: image path escapes the cache directory on line {line}."
                )
            if not path.is_file():
                raise DatasetLayoutError(
                    f"RGB: cached image listed on line {line} is missing: '{path}'."
                )
            recs.append({
                "path": str(path),
                "modality": L.RGB,
                "cls": -1,
                "sev": 0,
                "sev_sup": False,
                "cell_type": -1,
                "raw_label": "RGB modality only",
                "meta": row["source_class"].strip(),
                "split": split,
            })
    if not recs:
        raise DatasetLayoutError(f"RGB: {manifest} contains no image records.")
    if not {"train", "val", "test"}.issubset({r["split"] for r in recs}):
        raise DatasetLayoutError("RGB: the manifest must contain train, val, and test samples.")
    return recs


def cap_ir_records(recs: list[dict], per_class: int | None, normal_cap: int | None, seed: int) -> list[dict]:
    rng = np.random.default_rng(seed)
    out = []
    for cls in sorted({r["cls"] for r in recs}):
        grp = [r for r in recs if r["cls"] == cls]
        cap = normal_cap if cls == 0 else per_class
        if cap is not None and len(grp) > cap:
            grp = [grp[i] for i in rng.choice(len(grp), cap, replace=False)]
        out += grp
    return out


def build_records(cfg) -> tuple[list[dict], dict]:
    el = load_elpv_records(cfg.el_root)
    ir_all = load_ir_records(cfg.ir_root, cfg.ir_severity_mode)
    ir = cap_ir_records(ir_all, cfg.ir_max_per_class, cfg.ir_normal_cap, cfg.seed)
    rgb = load_rgb_records(cfg.rgb_cache_root) if cfg.use_rgb else []
    rgb_available = len(rgb)
    if cfg.quick_run:
        rng = np.random.default_rng(cfg.seed)
        el = [el[i] for i in rng.choice(len(el), min(len(el), 160), replace=False)]
        if rgb:
            sampled = []
            for split in ("train", "val", "test"):
                group = [r for r in rgb if r["split"] == split]
                count = min(len(group), cfg.rgb_quick_per_split)
                sampled.extend(group[i] for i in rng.choice(len(group), count, replace=False))
            rgb = sampled
    recs = el + ir + rgb
    for r in recs:
        r["stratum"] = f"{r['modality']}-{r['cls']}-{r['sev']}"
    info = {
        "el_total": len(el),
        "ir_available": len(ir_all),
        "ir_used": len(ir),
        "rgb_available": rgb_available,
        "rgb_used": len(rgb),
    }
    return recs, info


def split_records(recs: list[dict], seed: int):
    core_idx = [i for i, r in enumerate(recs) if r["modality"] != L.RGB]
    rgb_idx = {split: [] for split in ("train", "val", "test")}
    for i, r in enumerate(recs):
        if r["modality"] == L.RGB:
            rgb_idx[r["split"]].append(i)
    core_splits = stratified_split(
        [recs[i]["stratum"] for i in core_idx], (0.7, 0.15, 0.15), seed
    )
    return tuple(
        np.array(sorted([core_idx[j] for j in split] + rgb_idx[name]), dtype=int)
        for name, split in zip(("train", "val", "test"), core_splits)
    )


def distribution_table(recs: list[dict], idx=None) -> list[dict]:
    idx = range(len(recs)) if idx is None else idx
    cnt = Counter(
        (recs[i]["modality"], recs[i]["cls"])
        for i in idx
        if recs[i]["cls"] >= 0
    )
    return [{"modality": L.MODALITY_NAMES[m], "class": L.CLASS_NAMES[c], "count": n} for (m, c), n in sorted(cnt.items())]


# ---------------------------------------------------------------- torch dataset
def load_gray(path: str) -> np.ndarray:
    from PIL import Image
    with Image.open(path) as im:
        if im.mode in ("I;16", "I"):
            a = np.asarray(im, dtype=np.float32); a = a / (65535.0 if a.max() > 255 else 255.0) * 255.0
            return np.clip(a, 0, 255).astype(np.uint8)
        return np.asarray(im.convert("L"), dtype=np.uint8)


def load_rgb(path: str) -> np.ndarray:
    from PIL import Image
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def build_transform(image_size: int, train: bool, modality: int):
    ops = [T.Resize((image_size, image_size))]
    if train:
        ops += [T.RandomHorizontalFlip(), T.RandomVerticalFlip(), T.RandomRotation(10),
                T.ColorJitter(brightness=0.2, contrast=0.2)]
    if modality != L.RGB:
        ops.append(T.Grayscale(num_output_channels=3))
    ops += [T.ToTensor(), T.Normalize(MEAN, STD)]
    return T.Compose(ops)


class MTLDataset(Dataset):
    """Images are decoded once and kept in RAM (EL ~0.2 GB, IR tiny)."""

    def __init__(self, recs: list[dict], idx, image_size: int, train: bool, cache: dict | None = None):
        self.recs, self.idx = recs, list(map(int, idx))
        self.tf = {
            modality: build_transform(image_size, train, modality)
            for modality in L.MODALITY_NAMES
        }
        self.cache = cache if cache is not None else {}

    def __len__(self):
        return len(self.idx)

    def image_array(self, i: int) -> np.ndarray:
        if i not in self.cache:
            loader = load_rgb if self.recs[i]["modality"] == L.RGB else load_gray
            self.cache[i] = loader(self.recs[i]["path"])
        return self.cache[i]

    def __getitem__(self, k):
        from PIL import Image
        i = self.idx[k]; r = self.recs[i]
        x = self.tf[r["modality"]](Image.fromarray(self.image_array(i)))
        return (x, torch.tensor(r["modality"]), torch.tensor(r["cls"]), torch.tensor(r["sev"]),
                torch.tensor(bool(r["sev_sup"])), torch.tensor(i))


def make_loaders(recs, splits, cfg):
    tr, va, te = splits
    cache: dict = {}
    ds = {n: MTLDataset(recs, ix, cfg.image_size, n == "train", cache) for n, ix in (("train", tr), ("val", va), ("test", te))}
    for d in ds.values():                      # decode every image ONCE in the main process, so DataLoader workers never re-read files
        for i in d.idx:
            d.image_array(i)
    sampler = None
    if cfg.modality_balance:
        mods = np.array([recs[i]["modality"] for i in tr])
        present = np.unique(mods)
        w = np.zeros(len(mods), dtype=np.float64)
        for modality in present:
            in_modality = mods == modality
            w[in_modality] = 1.0 / (len(present) * in_modality.sum())
        sampler = WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double), num_samples=len(tr), replacement=True)
    kw = dict(batch_size=cfg.batch_size, num_workers=cfg.num_workers, pin_memory=torch.cuda.is_available())
    return {
        "train": DataLoader(ds["train"], sampler=sampler, shuffle=sampler is None, drop_last=True, **kw),
        "val": DataLoader(ds["val"], shuffle=False, **kw),
        "test": DataLoader(ds["test"], shuffle=False, **kw),
    }, ds
