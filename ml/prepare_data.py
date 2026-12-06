"""Prepare the RGB samples used by the shared model's EL/IR/RGB modality head.

The RGB folder classes are retained only for stratifying the split. They are not mapped to
SolarGuard defect labels because those labels are not part of the current website model.
"""
from __future__ import annotations

import argparse
import csv
import os
import shutil
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[1]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
RGB_DATASETS = ("PV Panel Defect Dataset", "Detect_solar_dust")


def list_rgb_images(dataset_root: Path) -> list[tuple[Path, str]]:
    entries = []
    for dataset_name in RGB_DATASETS:
        matches = [p for p in dataset_root.rglob(dataset_name) if p.is_dir()]
        if not matches:
            raise FileNotFoundError(
                f"RGB dataset folder '{dataset_name}' was not found under '{dataset_root}'."
            )
        for folder in matches:
            for path in sorted(folder.rglob("*")):
                if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
                    entries.append((path, f"{dataset_name}/{path.parent.name}"))
    if not entries:
        raise ValueError(f"No supported RGB images were found under '{dataset_root}'.")
    return entries


def load_resized(path: Path, size: int) -> Image.Image:
    with Image.open(path) as source:
        try:
            source.draft("RGB", (size * 2, size * 2))
        except (AttributeError, OSError):
            pass
        if source.mode in {"RGBA", "LA"} or (
            source.mode == "P" and "transparency" in source.info
        ):
            rgba = source.convert("RGBA")
            background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
            background.alpha_composite(rgba)
            image = background.convert("RGB")
        else:
            image = source.convert("RGB")
        return image.resize((size, size), Image.Resampling.BICUBIC)


def dhash(image: Image.Image) -> np.ndarray:
    gray = np.asarray(
        image.convert("L").resize((9, 8), Image.Resampling.BILINEAR),
        dtype=np.int16,
    )
    return (gray[:, 1:] > gray[:, :-1]).flatten()


def _split_by_class(records: list[dict], seed: int) -> dict[str, list[dict]]:
    rng = np.random.default_rng(seed)
    groups: dict[str, list[dict]] = defaultdict(list)
    for record in records:
        groups[record["source_class"]].append(record)

    splits = {"train": [], "val": [], "test": []}
    for group in groups.values():
        order = rng.permutation(len(group))
        shuffled = [group[i] for i in order]
        n = len(shuffled)
        n_val = max(1, round(n * 0.15)) if n >= 3 else 0
        n_test = max(1, round(n * 0.15)) if n >= 3 else 0
        n_train = n - n_val - n_test
        splits["train"].extend(shuffled[:n_train])
        splits["val"].extend(shuffled[n_train:n_train + n_val])
        splits["test"].extend(shuffled[n_train + n_val:])
    return splits


def prepare_rgb_cache(
    dataset_root: str | Path,
    output: str | Path,
    size: int = 256,
    duplicate_threshold: int = 2,
    seed: int = 42,
    deduplicate: bool = True,
    overwrite: bool = False,
) -> dict:
    root = Path(dataset_root).resolve()
    out = Path(output).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"RGB dataset root does not exist: '{root}'.")
    if out == root or out.is_relative_to(root):
        raise ValueError("The RGB cache output must not be inside the source dataset folder.")
    if out.exists() and not overwrite:
        raise FileExistsError(
            f"RGB cache already exists at '{out}'. Pass --overwrite to replace this generated cache."
        )
    if size < 1:
        raise ValueError("--size must be a positive integer.")
    if duplicate_threshold < 0:
        raise ValueError("--dup-thr cannot be negative.")

    entries = list_rgb_images(root)
    out.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f".{out.name}-", dir=out.parent))
    signatures: list[np.ndarray] = []
    records: list[dict] = []
    bad = duplicates = 0
    try:
        all_dir = stage / "_all"
        all_dir.mkdir()
        for source, source_class in entries:
            try:
                image = load_resized(source, size)
            except (OSError, ValueError) as exc:
                bad += 1
                print(f"[RGB] unreadable image skipped: {source} ({exc})")
                continue

            signature = dhash(image)
            if deduplicate and signatures:
                distances = np.count_nonzero(np.asarray(signatures) != signature, axis=1)
                if int(distances.min()) <= duplicate_threshold:
                    duplicates += 1
                    continue

            index = len(records)
            relative = f"_all/{index:06d}.jpg"
            image.save(stage / relative, quality=95)
            signatures.append(signature)
            records.append({
                "temporary_path": relative,
                "source_class": source_class,
                "index": index,
            })

        if len(records) < 3:
            raise ValueError(
                f"Only {len(records)} usable unique RGB images were found; at least 3 are required."
            )

        split_records = _split_by_class(records, seed)
        manifest_path = stage / "manifest.csv"
        with manifest_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f, fieldnames=("path", "split", "source_class"), lineterminator="\n"
            )
            writer.writeheader()
            for split, split_group in split_records.items():
                for record in split_group:
                    name = f"{record['index']:06d}.jpg"
                    destination = stage / "images" / split / name
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    os.replace(stage / record["temporary_path"], destination)
                    writer.writerow({
                        "path": f"images/{split}/{name}",
                        "split": split,
                        "source_class": record["source_class"],
                    })
        shutil.rmtree(all_dir)

        if out.exists():
            shutil.rmtree(out)
        os.replace(stage, out)
        return {
            "images": len(records),
            "duplicates_removed": duplicates,
            "unreadable": bad,
            "splits": {name: len(group) for name, group in split_records.items()},
            "output": str(out),
        }
    except Exception:
        if stage.exists():
            shutil.rmtree(stage)
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-root",
        default=os.getenv(
            "SOLARGUARD_RGB_ROOT", str(PROJECT_ROOT / "ml" / "data" / "solar_dataset")
        ),
        help="Folder containing 'PV Panel Defect Dataset' and 'Detect_solar_dust'.",
    )
    parser.add_argument(
        "--output",
        default=os.getenv(
            "SOLARGUARD_RGB_CACHE_ROOT",
            str(PROJECT_ROOT / "ml" / "data" / "cache" / "rgb"),
        ),
        help="Generated cache directory; its manifest is consumed by the MTL data loader.",
    )
    parser.add_argument("--size", type=int, default=256, help="Cached image width and height.")
    parser.add_argument("--dup-thr", type=int, default=2, help="Maximum dHash distance for duplicates.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-dedupe", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    result = prepare_rgb_cache(
        args.dataset_root,
        args.output,
        size=args.size,
        duplicate_threshold=args.dup_thr,
        seed=args.seed,
        deduplicate=not args.no_dedupe,
        overwrite=args.overwrite,
    )
    print(
        "[RGB] prepared {images} images (removed {duplicates_removed} near-duplicates; "
        "{unreadable} unreadable): train={train}, val={val}, test={test}\n"
        "      cache: {output}".format(
            **result,
            train=result["splits"]["train"],
            val=result["splits"]["val"],
            test=result["splits"]["test"],
        )
    )


if __name__ == "__main__":
    main()
