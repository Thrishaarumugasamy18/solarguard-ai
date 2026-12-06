"""Smoke tests of dataset parsing, evaluation, figures and RESULTS.md using SYNTHETIC files/predictions.
The synthetic numbers exist only to prove the code paths run - they are written to a temp folder."""
import json, sys, tempfile, unittest
from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ml"))

from solarguard_mtl import labels as L, data as D, evaluate as E, report as R  # noqa: E402
from solarguard_mtl.config import Config  # noqa: E402
from prepare_data import prepare_rgb_cache  # noqa: E402


def make_fake_datasets(base: Path):
    el = base / "elpv"; (el / "images").mkdir(parents=True)
    rng = np.random.default_rng(0); lines = []
    for i, p in enumerate([0.0] * 30 + [0.3333] * 10 + [0.6667] * 6 + [1.0] * 14):
        Image.fromarray(rng.integers(0, 255, (300, 300), dtype=np.uint8), "L").save(el / "images" / f"cell{i:04d}.png")
        lines.append(f"images/cell{i:04d}.png  {p:.4f}  {'mono' if i % 2 else 'poly'}")
    (el / "labels.csv").write_text("\n".join(lines))
    ir = base / "ir"; (ir / "images").mkdir(parents=True); meta = {}; k = 0
    for cls, n in [("No-Anomaly", 60), ("Cell", 20), ("Diode", 12), ("Soiling", 8), ("Hot-Spot", 9)]:
        for _ in range(n):
            Image.fromarray(rng.integers(0, 255, (24, 40), dtype=np.uint8), "L").save(ir / "images" / f"{k}.jpg")
            meta[str(k)] = {"image_filepath": f"images/{k}.jpg", "anomaly_class": cls}; k += 1
    (ir / "module_metadata.json").write_text(json.dumps(meta))
    return el, ir


class DataParsingTests(unittest.TestCase):
    def test_records_and_splits(self):
        with tempfile.TemporaryDirectory() as d:
            el, ir = make_fake_datasets(Path(d))
            cfg = Config(el_root=str(el), ir_root=str(ir), ir_max_per_class=15, ir_normal_cap=30)
            recs, info = D.build_records(cfg)
            self.assertEqual(info, {
                "el_total": 60,
                "ir_available": 109,
                "ir_used": 30 + 15 + 12 + 8 + 9,
                "rgb_available": 0,
                "rgb_used": 0,
            })
            sev = {r["raw_label"]: r["sev"] for r in recs if r["modality"] == L.EL}
            self.assertEqual(sev, {"0.0000": 0, "0.3333": 1, "0.6667": 2, "1.0000": 3})
            self.assertEqual(
                {r["cell_type"] for r in recs if r["modality"] == L.EL}, {0, 1}
            )
            self.assertTrue(all(r["cell_type"] == -1 for r in recs if r["modality"] == L.IR))
            ir_sev = {r["raw_label"]: r["sev"] for r in recs if r["modality"] == L.IR}
            self.assertEqual(ir_sev["Diode"], 3); self.assertEqual(ir_sev["No-Anomaly"], 0)
            tr, va, te = D.split_records(recs, 42)
            self.assertEqual(len(set(tr) | set(va) | set(te)), len(recs))
            self.assertTrue(all(r["sev_sup"] for r in recs))
            cfg2 = Config(el_root=str(el), ir_root=str(ir), ir_severity_mode="none")
            r2, _ = D.build_records(cfg2)
            self.assertFalse(any(r["sev_sup"] for r in r2 if r["modality"] == L.IR)); self.assertTrue(all(r["sev_sup"] for r in r2 if r["modality"] == L.EL))
            self.assertEqual(D.load_gray(recs[0]["path"]).dtype, np.uint8)

    def test_prepared_rgb_cache_joins_model_as_modality_only(self):
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            el, ir = make_fake_datasets(base)
            rgb_root = base / "solar_dataset"
            rng = np.random.default_rng(12)
            for dataset, categories in (
                ("PV Panel Defect Dataset", ("Clean", "Dusty")),
                ("Detect_solar_dust", ("Clean", "Dusty")),
            ):
                for category in categories:
                    folder = rgb_root / dataset / "train" / category
                    folder.mkdir(parents=True)
                    for i in range(3):
                        pixels = rng.integers(0, 256, (32, 32, 3), dtype=np.uint8)
                        Image.fromarray(pixels, "RGB").save(folder / f"{i}.jpg")

            cache = base / "rgb-cache"
            result = prepare_rgb_cache(rgb_root, cache, size=32)
            self.assertEqual(result["splits"], {"train": 4, "val": 4, "test": 4})
            cfg = Config(el_root=str(el), ir_root=str(ir), use_rgb=True, rgb_cache_root=str(cache))
            recs, info = D.build_records(cfg)
            rgb_records = [r for r in recs if r["modality"] == L.RGB]
            self.assertEqual(info["rgb_available"], 12)
            self.assertEqual(info["rgb_used"], 12)
            self.assertTrue(all(r["cls"] == -1 and not r["sev_sup"] for r in rgb_records))
            self.assertTrue(all(r["cell_type"] == -1 for r in rgb_records))
            self.assertEqual(D.load_rgb(rgb_records[0]["path"]).shape, (32, 32, 3))

            splits = D.split_records(recs, 42)
            for split_name, indices in zip(("train", "val", "test"), splits):
                assigned = {recs[i]["split"] for i in indices if recs[i]["modality"] == L.RGB}
                self.assertEqual(assigned, {split_name})
            predictions = synthetic_predictions(recs, list(splits[2]))
            metrics = E.evaluate(predictions, n_boot=10)
            self.assertEqual(metrics["modality_task"]["n_samples"], len(splits[2]))
            rows = R.maintenance_rows(recs, predictions)
            self.assertTrue(all(row["modality"] in {"EL", "IR"} for row in rows))

    def test_clear_errors_when_layout_wrong(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(D.DatasetLayoutError) as e: D.load_elpv_records(d)
            self.assertIn("labels.csv", str(e.exception))
            bad_el = Path(d) / "bad_elpv"
            (bad_el / "images").mkdir(parents=True)
            Image.new("L", (16, 16)).save(bad_el / "images" / "cell.png")
            (bad_el / "labels.csv").write_text("images/cell.png 0.0 diploid")
            with self.assertRaises(D.DatasetLayoutError) as e: D.load_elpv_records(bad_el)
            self.assertIn("expected mono or poly", str(e.exception))
            with self.assertRaises(D.DatasetLayoutError) as e: D.load_ir_records(d)
            self.assertIn("module_metadata.json", str(e.exception))
            (Path(d) / "module_metadata.json").write_text(json.dumps({"0": {"image_filepath": "x.jpg", "anomaly_class": "Bogus"}}))
            Image.new("L", (40, 24)).save(Path(d) / "x.jpg")
            with self.assertRaises(ValueError): D.load_ir_records(d)


def synthetic_predictions(recs, idx, seed=0):
    rng = np.random.default_rng(seed); n = len(idx); masks = np.array([L.valid_class_mask(m) for m in range(L.N_MODALITIES)])
    mod = np.array([recs[i]["modality"] for i in idx]); yc = np.array([recs[i]["cls"] for i in idx]); ys = np.array([recs[i]["sev"] for i in idx]); sup = np.array([recs[i]["sev_sup"] for i in idx])
    logit = rng.normal(0, 1, (n, L.N_CLASSES))
    supervised = yc >= 0
    logit[np.arange(n)[supervised], yc[supervised]] += 2.5
    logit = np.where(masks[mod], logit, -1e4)
    cp = np.exp(logit - logit.max(1, keepdims=True)); cp /= cp.sum(1, keepdims=True)
    sl = rng.normal(0, 1, (n, 4)); sl[np.arange(n), ys] += 2.0; sp = np.exp(sl - sl.max(1, keepdims=True)); sp /= sp.sum(1, keepdims=True)
    ml = rng.normal(0, 1, (n, L.N_MODALITIES)); ml[np.arange(n), mod] += 2.5
    mp = np.exp(ml - ml.max(1, keepdims=True)); mp /= mp.sum(1, keepdims=True)
    return {"cls_prob": cp, "sev_prob": sp, "modality_prob": mp, "y_cls": yc, "y_sev": ys, "sev_sup": sup, "modality": mod, "idx": np.array(idx)}


class EvalAndReportTests(unittest.TestCase):
    def test_end_to_end_with_synthetic_predictions(self):
        with tempfile.TemporaryDirectory() as d:
            el, ir = make_fake_datasets(Path(d)); cfg = Config(el_root=str(el), ir_root=str(ir), quick_run=True).apply_quick()
            recs, info = D.build_records(cfg); splits = D.split_records(recs, 42)
            P = synthetic_predictions(recs, list(splits[2]))
            ev = E.evaluate(P, n_boot=50)
            self.assertEqual(set(ev), {"EL", "IR", "modality_task"})
            self.assertIn("f1_macro", ev["modality_task"])
            for mod in ("EL", "IR"):
                self.assertTrue(0 <= ev[mod]["cls"]["accuracy"] <= 1); self.assertIn("qwk", ev[mod]["sev"]); self.assertGreater(ev[mod]["detection"]["auroc"], 0.5)
            score, parts = E.selection_score(P, True, True); self.assertTrue(0 <= score <= 1 and len(parts) == 5)
            out = Path(d) / "out"
            files = [R.fig_distribution(recs, splits, out / "a.png"), R.fig_severity_distribution(recs, out / "b.png"),
                     R.fig_confusion(ev["IR"]["cls"]["confusion_matrix"], L.CLASS_NAMES, "IR", out / "c.png"),
                     R.fig_calibration(ev, out / "d.png"),
                     R.fig_training({"MTL": [{"epoch": 1, "train_loss": 1.0, "val_score": 0.4}, {"epoch": 2, "train_loss": 0.7, "val_score": 0.5}]}, out / "e.png")]
            rows = R.maintenance_rows(recs, P); R.write_csv(rows, out / "m.csv"); files.append(R.fig_maintenance(rows, out / "f.png"))
            self.assertTrue(all(Path(f).is_file() and Path(f).stat().st_size > 1000 for f in files))
            self.assertIn("needs_engineer_verification", (out / "m.csv").read_text(encoding="utf-8-sig"))
            comp = [{"model": "Multi-task (shared backbone)", "modality": m, "task": t, "f1_macro": 0.6, "accuracy": 0.7} for m in ("EL", "IR") for t in ("classification", "severity")] + \
                   [{"model": f"Single-task: {t}", "modality": m, "task": t, "f1_macro": 0.55, "accuracy": 0.65} for m in ("EL", "IR") for t in ("classification", "severity")]
            self.assertTrue(Path(R.fig_comparison(comp, out / "g.png")).is_file())
            faith = {"EL": {"defect": {"gradcam": {"n": 5, "deletion_auc_cam": 0.2, "deletion_auc_random": 0.5, "fraction_better_than_random": 0.9, "curve_cam": [1, .5, 0], "curve_random": [1, .9, .5], "x": [0, .5, 1]}}, "cls_vs_sev_agreement": {"pearson_mean": 0.5, "iou_top20_mean": 0.4, "n": 5}}}
            self.assertTrue(Path(R.fig_deletion(faith, out / "h.png")).is_file())
            md = R.write_results_md(out / "RESULTS.md", {"cfg": cfg.to_dict(), "info": info, "counts": {"train": len(splits[0]), "val": len(splits[1]), "test": len(splits[2])}, "mtl": ev, "comparison": comp, "faith": faith,
                                                       "params": {"mtl": 2.4e7, "two_single": 4.8e7}, "timing": {"mtl_ms": 10.0, "two_single_ms": 20.0, "device": "cpu"}})
            self.assertIn("QUICK RUN", md); self.assertIn("not image-level fusion", md); self.assertIn("is higher than", md)

    def test_build_comparison(self):
        recs = [{"modality": m, "cls": c, "sev": c % 4, "sev_sup": True} for m in (0, 1) for c in range(2) for _ in range(30)]
        P = synthetic_predictions(recs, list(range(len(recs))))
        ev = E.evaluate(P, n_boot=20)
        rows = R.build_comparison(ev, ev, ev)
        self.assertEqual(len(rows), 2 * (2 + 2))
        self.assertEqual({r["model"] for r in rows}, {"Multi-task (shared backbone)", "Single-task: classification", "Single-task: severity"})

    def test_csv_injection_guard(self):
        with tempfile.TemporaryDirectory() as d:
            R.write_csv([{"file": "=cmd()", "x": 1}], Path(d) / "x.csv")
            self.assertIn("'=cmd()", (Path(d) / "x.csv").read_text(encoding="utf-8-sig"))


if __name__ == "__main__":
    unittest.main()
