"""Optional helper that tries to fetch the two public datasets. The URLs follow the datasets' public GitHub
repositories as I know them and could not be verified from my build environment - if a download fails, get the
datasets manually (README step 1) and set Config.el_root / Config.ir_root."""
from __future__ import annotations

import urllib.request
import zipfile
from pathlib import Path

SOURCES = {
    "elpv-dataset": "https://github.com/zae-bayern/elpv-dataset/archive/refs/heads/master.zip",
    "InfraredSolarModules": "https://github.com/RaptorMaps/InfraredSolarModules/raw/master/2020-02-14_InfraredSolarModules.zip",
}


def safe_extract(zf: zipfile.ZipFile, dest: Path):
    dest = dest.resolve()
    for m in zf.infolist():
        target = (dest / m.filename).resolve()
        if dest != target and dest not in target.parents:
            raise RuntimeError(f"unsafe path in zip: {m.filename}")
    zf.extractall(dest)


def fetch(name: str, data_dir: Path) -> Path:
    data_dir.mkdir(parents=True, exist_ok=True)
    target = data_dir / name
    if target.exists() and any(target.iterdir()):
        print(f"[download] {name}: already present at {target}")
        return target
    zip_path = data_dir / f"{name}.zip"
    print(f"[download] {name}: {SOURCES[name]}")
    try:
        urllib.request.urlretrieve(SOURCES[name], zip_path)
        with zipfile.ZipFile(zip_path) as zf:
            safe_extract(zf, target)
    except Exception as exc:
        raise RuntimeError(f"Could not download {name} ({exc}). Download it manually and put it in '{target}' (see README, step 1).") from exc
    return target
