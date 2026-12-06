"""Loaders for two additional datasets (pure Python + numpy, no torch).

1. **SolarFCD** - image folders, one folder per class::

       SolarFCD/<Train|Test|Val>/<Healthy|Electrical_Fault|Structural_Fault|Surface_Obstruction>/*.jpg

   (the split folder level is optional; a class folder directly under the root also works)

2. **Experimental data for Mismatching Faults of Photovoltaic Modules** - per-panel measurements::

       .../ProcessedData/<module e.g. SP090P>/ThermalData/Panel1_Clean.csv   (+ .pdf of the thermal image)
       .../ProcessedData/<module>/ElectricalData/Panel1_Clean.<tbl>, Panel1_Clean_IV.html, Panel1_Clean_PV.html

   Condition is read from the file name: Clean, Dirt (also spelled "Dirty") or Shadow.

IMPORTANT - what is and is not verified: these loaders were written from the folder/file names visible in
screenshots of the datasets, NOT from the files' contents. Run the inventory first and check its output::

    python -m solarguard_mtl.pv_datasets --fcd "path/to/SolarFCD" --mismatch "path/to/Experimental data for Mismatching Faults of Photovoltaic Modules"

Nothing here guesses labels: a layout that does not match raises ``DatasetLayoutError`` saying what to fix.
The mismatch data has only a handful of measurements (panels x 3 conditions), so use it for analysis and
validation of the physics (temperature rise, power loss), not for training a neural network.
"""
from __future__ import annotations

import argparse
import csv
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Optional

import numpy as np

from .data import IMG_EXT, DatasetLayoutError

# ============================================================== SolarFCD
FCD_CLASSES = ["Healthy", "Electrical_Fault", "Structural_Fault", "Surface_Obstruction"]
FCD_INDEX = {n: i for i, n in enumerate(FCD_CLASSES)}
_FCD_LOWER = {n.lower(): n for n in FCD_CLASSES}
_SPLITS = {"train": "train", "training": "train", "val": "val", "valid": "val", "validation": "val", "test": "test", "testing": "test"}


def load_solarfcd_records(root: str | Path) -> list[dict]:
    """Return one record per image: ``path, dataset, split, label, cls`` (cls indexes ``FCD_CLASSES``)."""
    root = Path(root)
    if not root.is_dir():
        raise DatasetLayoutError(f"SolarFCD: folder '{root}' does not exist.")
    recs: list[dict] = []
    class_dirs = [d for d in root.rglob("*") if d.is_dir() and d.name.lower() in _FCD_LOWER]
    if not class_dirs:
        raise DatasetLayoutError(
            f"SolarFCD: no class folders ({', '.join(FCD_CLASSES)}) found under '{root}'. "
            "Point the path at the SolarFCD folder (the one containing Train/Test or the class folders).")
    for d in sorted(class_dirs):
        label = _FCD_LOWER[d.name.lower()]
        split = _SPLITS.get(d.parent.name.lower(), "all")
        for f in sorted(d.iterdir()):
            if f.is_file() and f.suffix.lower() in IMG_EXT:
                recs.append({"path": str(f), "dataset": "SolarFCD", "split": split, "label": label, "cls": FCD_INDEX[label]})
    if not recs:
        raise DatasetLayoutError(f"SolarFCD: class folders were found under '{root}' but contain no images ({', '.join(sorted(IMG_EXT))}).")
    present = {r["label"] for r in recs}
    if missing := [c for c in FCD_CLASSES if c not in present]:
        print(f"[SolarFCD] warning: no images for class(es): {', '.join(missing)}")
    return recs


_AUG_SUFFIX = re.compile(r"(-e+|_e+|-aug\d*)$", re.I)


def fcd_base_name(path: str) -> str:
    """'Electrical (1)-EE.jpg' -> 'electrical (1)': the original photo an augmented copy came from."""
    return _AUG_SUFFIX.sub("", Path(path).stem.strip()).lower()


def fcd_leakage(recs: list[dict]) -> list[dict]:
    """Find images whose base name appears in more than one split of the same class.

    Names such as 'X', 'X-E', 'X-EE' look like augmented copies of one photo. If copies sit in both Train and
    Test, test accuracy is inflated (data leakage). This is a NAME-based check: it can miss renamed copies and
    can flag genuinely different photos that share a name, so confirm by looking at a few flagged pairs."""
    seen: dict[tuple, set] = defaultdict(set)
    for r in recs:
        seen[(r["label"], fcd_base_name(r["path"]))].add(r["split"])
    return [{"class": c, "base_name": b, "splits": sorted(sp)} for (c, b), sp in sorted(seen.items()) if len(sp) > 1]


def fcd_summary(recs: list[dict]) -> list[dict]:
    cnt = Counter((r["split"], r["label"]) for r in recs)
    return [{"split": s, "class": c, "count": n} for (s, c), n in sorted(cnt.items())]


# ============================================================== Mismatching faults
CONDITIONS = ["Clean", "Dirt", "Shadow"]
_COND_NORM = {"clean": "Clean", "dirt": "Dirt", "dirty": "Dirt", "shadow": "Shadow"}
_PANEL_RE = re.compile(r"^panel([a-z0-9]+)_(clean|dirt|dirty|shadow)(?:_(iv|pv))?$", re.I)   # Panel1 (processed) or PanelA (raw)


def _find_dirs(root: Path, name: str) -> list[Path]:
    return sorted(d for d in root.rglob("*") if d.is_dir() and d.name.lower() == name.lower())


def load_mismatch_records(root: str | Path) -> list[dict]:
    """One record per (module, panel, condition) with the paths of whatever files exist for it."""
    root = Path(root)
    if not root.is_dir():
        raise DatasetLayoutError(f"Mismatch data: folder '{root}' does not exist.")
    recs: dict[tuple, dict] = {}
    for kind, folder in (("thermal", "ThermalData"), ("electrical", "ElectricalData")):
        for d in _find_dirs(root, folder):
            # keep raw and processed measurements apart: ".../RawData/M5_30112" vs ".../ProcessedData/SP090P"
            module = f"{d.parent.parent.name}/{d.parent.name}"
            for f in sorted(d.iterdir()):
                if not f.is_file():
                    continue
                m = _PANEL_RE.match(f.stem)
                if not m:
                    continue
                key = (module, m.group(1).upper(), _COND_NORM[m.group(2).lower()])
                r = recs.setdefault(key, {"dataset": "PV-Mismatch", "module": key[0], "panel": key[1], "condition": key[2],
                                          "label": key[2], "cls": CONDITIONS.index(key[2]),
                                          "thermal_csv": None, "thermal_pdf": None, "electrical_table": None,
                                          "iv_html": None, "pv_html": None})
                suffix, variant = f.suffix.lower(), (m.group(3) or "").lower()
                if kind == "thermal":
                    r["thermal_csv" if suffix == ".csv" else "thermal_pdf" if suffix == ".pdf" else "thermal_other"] = str(f)
                elif variant == "iv":
                    r["iv_html"] = str(f)
                elif variant == "pv":
                    r["pv_html"] = str(f)
                else:
                    r["electrical_table"] = str(f)
    if not recs:
        raise DatasetLayoutError(
            f"Mismatch data: no files named Panel<N>_<Clean|Dirt|Shadow> found in ThermalData/ElectricalData folders under '{root}'. "
            "Point the path at the 'Experimental data for Mismatching Faults of Photovoltaic Modules' folder (or ProcessedData).")
    return [recs[k] for k in sorted(recs)]


def _sniff_delimiter(sample: str) -> str:
    """Pick the delimiter that appears most often per line (csv.Sniffer is unreliable on one-word headers)."""
    lines = [ln for ln in sample.splitlines() if ln.strip()][:30]
    best, best_n = ",", 0
    for d in (",", ";", "\t", " "):
        counts = sorted(ln.strip().count(d) for ln in lines)
        n = counts[len(counts) // 2] if counts else 0          # median count per line
        if n > best_n:
            best, best_n = d, n
    return best


def read_numeric_csv(path: str | Path) -> tuple[list[str], np.ndarray]:
    """Read a CSV into (header, float matrix). Non-numeric leading rows become the header; a row that is not
    fully numeric after that is skipped (counted and reported); empty cells become NaN."""
    path = Path(path)
    text = path.read_text(encoding="utf-8-sig", errors="replace")
    if not text.strip():
        raise DatasetLayoutError(f"{path.name}: file is empty.")
    delim = _sniff_delimiter(text[:4096])
    header: list[str] = []
    rows: list[list[float]] = []
    skipped = 0
    for raw in csv.reader(text.splitlines(), delimiter=delim, skipinitialspace=True):
        cells = [c.strip() for c in raw]
        if not any(cells):
            continue
        try:
            rows.append([float(c) if c != "" else float("nan") for c in cells])
        except ValueError:
            if not rows:
                header = cells                      # text before any numeric row = header (last one wins)
            else:
                skipped += 1
    if not rows:
        raise DatasetLayoutError(f"{path.name}: no numeric rows found (delimiter detected: {delim!r}).")
    width = Counter(len(r) for r in rows).most_common(1)[0][0]
    ragged = sum(1 for r in rows if len(r) != width)
    rows = [r for r in rows if len(r) == width]
    if skipped or ragged:
        print(f"[{path.name}] warning: skipped {skipped} non-numeric and {ragged} ragged row(s)")
    return header, np.asarray(rows, dtype=float)


def thermal_features(matrix: np.ndarray) -> dict:
    """Summary of a temperature matrix (assumed degrees C - check against the dataset's documentation).

    ``hot_area_frac`` = fraction of pixels more than 2 standard deviations above the mean: a simple,
    explainable hot-spot indicator, not a validated fault detector."""
    a = matrix[np.isfinite(matrix)]
    if a.size == 0:
        raise DatasetLayoutError("thermal matrix has no finite values")
    mean, std = float(a.mean()), float(a.std())
    return {"t_mean": mean, "t_std": std, "t_min": float(a.min()), "t_max": float(a.max()),
            "t_p95": float(np.percentile(a, 95)), "delta_max_mean": float(a.max() - mean),
            "hot_area_frac": float((a > mean + 2 * std).mean()) if std > 0 else 0.0,
            "n_pixels": int(a.size), "shape": tuple(matrix.shape)}


def iv_features(voltage: np.ndarray, current: np.ndarray) -> dict:
    """Isc, Voc, Pmax, Vmp, Imp and fill factor from an I-V sweep. Current is made positive if it is mostly negative."""
    v, i = np.asarray(voltage, float), np.asarray(current, float)
    ok = np.isfinite(v) & np.isfinite(i)
    v, i = v[ok], i[ok]
    if v.size < 5:
        raise DatasetLayoutError("I-V sweep needs at least 5 valid points")
    if np.median(i) < 0:
        i = -i
    order = np.argsort(v)
    v, i = v[order], i[order]
    isc = float(np.interp(0.0, v, i)) if v[0] <= 0 <= v[-1] else float(i[0])
    # Voc: first voltage where current reaches zero (interpolated); if it never does, use the last point
    below = np.where(i <= 0)[0]
    if below.size and below[0] > 0:
        k = below[0]
        voc = float(v[k - 1] + (v[k] - v[k - 1]) * (i[k - 1] / (i[k - 1] - i[k])))
    else:
        voc = float(v[-1])
    p = v * i
    k = int(np.argmax(p))
    pmax = float(p[k])
    ff = pmax / (voc * isc) if voc > 0 and isc > 0 else float("nan")
    return {"isc": isc, "voc": voc, "pmax": pmax, "vmp": float(v[k]), "imp": float(i[k]), "fill_factor": float(ff)}


def read_iv_from_table(path: str | Path) -> dict:
    """I-V features from a numeric CSV with a voltage and a current column (found by header name).
    If the header does not say which is which but there are exactly two columns, (voltage, current) is assumed
    and ``assumed_columns`` is set to True so you can check it."""
    header, m = read_numeric_csv(path)
    low = [h.lower() for h in header]
    vi = next((k for k, h in enumerate(low) if "volt" in h or h in ("v", "v (v)", "voltage (v)")), None)
    ci = next((k for k, h in enumerate(low) if "curr" in h or h in ("i", "i (a)", "current (a)")), None)
    assumed = False
    if vi is None or ci is None:
        if m.shape[1] != 2:
            raise DatasetLayoutError(f"{Path(path).name}: cannot tell which columns are voltage and current (header: {header}, {m.shape[1]} columns).")
        vi, ci, assumed = 0, 1, True
    out = iv_features(m[:, vi], m[:, ci])
    out["assumed_columns"] = assumed
    return out


def mismatch_table(recs: list[dict]) -> list[dict]:
    """Merge thermal + electrical features per record and add power loss versus the Clean run of the same panel.
    Anything that cannot be read is reported in ``notes`` rather than hidden."""
    rows = []
    for r in recs:
        row = {k: r[k] for k in ("module", "panel", "condition")}
        notes = []
        if r["thermal_csv"]:
            try:
                row.update(thermal_features(read_numeric_csv(r["thermal_csv"])[1]))
            except Exception as exc:
                notes.append(f"thermal: {exc}")
        else:
            notes.append("no thermal csv")
        if r["electrical_table"]:
            try:
                row.update(read_iv_from_table(r["electrical_table"]))
            except Exception as exc:
                notes.append(f"electrical: {exc}")
        else:
            notes.append("no electrical table")
        row["notes"] = "; ".join(notes)
        rows.append(row)
    clean = {(x["module"], x["panel"]): x for x in rows if x["condition"] == "Clean" and "pmax" in x}
    for x in rows:
        base = clean.get((x["module"], x["panel"]))
        if base and "pmax" in x and base["pmax"] > 0:
            x["power_loss_pct_vs_clean"] = 100.0 * (base["pmax"] - x["pmax"]) / base["pmax"]
        if base and "t_max" in x:
            x["t_max_rise_vs_clean"] = x["t_max"] - base["t_max"]
    return rows


def mismatch_summary(recs: list[dict]) -> str:
    grid: dict[tuple, set] = defaultdict(set)
    for r in recs:
        grid[(r["module"], r["panel"])].add(r["condition"])
    lines = [f"{len(recs)} measurement(s) in {len({r['module'] for r in recs})} module folder(s)"]
    for (mod, panel), conds in sorted(grid.items()):
        lines.append(f"  {mod} Panel{panel}: " + ", ".join(c if c in conds else f"({c} MISSING)" for c in CONDITIONS))
    have = lambda k: sum(1 for r in recs if r[k])
    lines.append(f"  thermal csv: {have('thermal_csv')}  thermal pdf: {have('thermal_pdf')}  electrical table: {have('electrical_table')}  "
                 f"IV html: {have('iv_html')}  PV html: {have('pv_html')}")
    return "\n".join(lines)


# ============================================================== inventory CLI
def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Inventory the SolarFCD and PV-mismatch datasets and show what the loaders can read.")
    ap.add_argument("--fcd", help="path to the SolarFCD folder")
    ap.add_argument("--mismatch", help="path to the mismatching-faults dataset folder")
    args = ap.parse_args(argv)
    if not (args.fcd or args.mismatch):
        ap.error("give --fcd and/or --mismatch")
    if args.fcd:
        recs = load_solarfcd_records(args.fcd)
        print(f"SolarFCD: {len(recs)} images")
        for row in fcd_summary(recs):
            print(f"  {row['split']:<6} {row['class']:<20} {row['count']}")
        leaks = fcd_leakage(recs)
        print(f"  possible train/test leakage (same base name in several splits): {len(leaks)} name(s)")
        for x in leaks[:10]:
            print(f"    {x['class']}: {x['base_name']} in {x['splits']}")
    if args.mismatch:
        recs = load_mismatch_records(args.mismatch)
        print(mismatch_summary(recs))
        first_t = next((r["thermal_csv"] for r in recs if r["thermal_csv"]), None)
        if first_t:
            h, m = read_numeric_csv(first_t)
            print(f"  sample thermal file {Path(first_t).name}: matrix {m.shape}, header={h[:6]}, range {np.nanmin(m):.1f}..{np.nanmax(m):.1f}")
        first_e = next((r["electrical_table"] for r in recs if r["electrical_table"]), None)
        if first_e:
            print(f"  sample electrical file: {Path(first_e).name} (suffix '{Path(first_e).suffix}')")
            try:
                h, m = read_numeric_csv(first_e)
                print(f"    columns: {h}  rows: {m.shape[0]}")
            except Exception as exc:
                print(f"    cannot be read as CSV: {exc}\n    If it is an Access (.mdb/.accdb) file, open it in Access and use External Data > Export > Text File (CSV).")
        print("\nPer-measurement table (thermal + electrical, power loss vs Clean):")
        for row in mismatch_table(recs):
            fields = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items() if k not in ("shape", "n_pixels")}
            print("  ", fields)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
