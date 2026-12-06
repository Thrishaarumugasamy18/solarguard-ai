"""Tests for tables/figures/findings. Synthetic predictions are used ONLY to exercise the code."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sgtrain import data as D, evaluation as E, labels as L, report as R, xai_eval as XE  # noqa: E402


def synthetic_index(n_el=120, n_ir=300, seed=0):
    rng = np.random.default_rng(seed)
    el_sev = rng.choice(4, n_el, p=[0.6, 0.15, 0.1, 0.15])
    ir_cls = rng.choice(L.IR_CLS_OFFSET + len(L.IR_CLASSES) - 2 + 2, n_ir)
    ir_cls = np.where(ir_cls == 1, 0, ir_cls)  # class 1 ("EL defect") is impossible for IR
    return D.Index(np.array([f"p{i}" for i in range(n_el + n_ir)], dtype=object),
                   np.array([0] * n_el + [1] * n_ir), np.concatenate([(el_sev > 0).astype(int), ir_cls]),
                   np.concatenate([el_sev, np.full(n_ir, -1)]), np.array([""] * (n_el + n_ir), dtype=object),
                   np.array([""] * (n_el + n_ir), dtype=object))


def noisy_logits(truth, n, acc, rng):
    wrong = rng.integers(0, n, len(truth))
    pred = np.where(rng.random(len(truth)) < acc, truth, wrong)
    z = rng.normal(0, 1, (len(truth), n)); z[np.arange(len(truth)), pred] += 3
    return z


class ReportTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(3)
        self.ix = synthetic_index()
        self.res = E.evaluate(noisy_logits(self.ix.cls, 13, 0.8, rng), noisy_logits(np.where(self.ix.sev < 0, 0, self.ix.sev), 4, 0.7, rng), self.ix)

    def test_row_and_aggregation(self):
        row = R.experiment_row("MTL", self.res)
        self.assertTrue(0 < row["cls_macro_f1"] < 1 and 0 < row["sev_qwk"] <= 1)
        only_cls = R.experiment_row("CLS", E.evaluate(self.res and noisy_logits(self.ix.cls, 13, 0.6, np.random.default_rng(1)), None, self.ix))
        self.assertTrue(np.isnan(only_cls["sev_macro_f1"]))  # a classification-only model reports no severity
        agg = R.aggregate_seeds([row, dict(row, cls_macro_f1=row["cls_macro_f1"] + 0.02), only_cls])
        self.assertEqual(agg.set_index("experiment").loc["MTL", "n_seeds"], 2)
        self.assertAlmostEqual(agg.set_index("experiment").loc["MTL", "cls_macro_f1_std"], 0.02 / np.sqrt(2), places=6)
        pt = R.pretty_table(agg, {"cls_macro_f1": "Macro-F1", "sev_macro_f1": "Severity F1"})
        self.assertIn("±", pt.loc[0, "Macro-F1"])
        self.assertEqual(pt.loc[1, "Severity F1"], "n/a")

    def test_findings_are_computed_not_canned(self):
        mk = lambda name, f1, sf: dict(R.experiment_row(name, self.res), experiment=name, cls_macro_f1=f1, sev_macro_f1=sf)
        better = R.aggregate_seeds([mk("MTL", 0.80, 0.70), mk("CLS-only", 0.70, np.nan), mk("SEV-only", 0.5, 0.60)])
        text = " ".join(R.findings_text(better, "MTL", "CLS-only", "SEV-only"))
        self.assertIn("higher (+0.100)", text)
        worse = R.aggregate_seeds([mk("MTL", 0.60, 0.50), mk("CLS-only", 0.70, np.nan), mk("SEV-only", 0.5, 0.60)])
        self.assertIn("lower (-0.100)", " ".join(R.findings_text(worse, "MTL", "CLS-only", "SEV-only")))
        same = R.aggregate_seeds([mk("MTL", 0.700, 0.60), mk("CLS-only", 0.702, np.nan)])
        self.assertIn("about the same", " ".join(R.findings_text(same, "MTL", "CLS-only")))
        self.assertIn("at least 3 seeds", " ".join(R.findings_text(same, "MTL", "CLS-only")))

    def test_all_figures_render(self):
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            cm = np.array(self.res["classification"]["confusion_matrix"])
            R.plot_confusion(cm, L.CLS_NAMES, "All", t / "cm.png")
            R.plot_confusion(self.res["severity_el"]["confusion_matrix"], L.SEV_NAMES, "Sev", t / "sev.png", normalize=False)
            R.plot_per_class_f1(self.res["classification"]["overall"], "F1", t / "f1.png")
            R.plot_reliability(self.res["classification"]["ece"], "cal", t / "rel.png")
            hist = [{"epoch": i, "train_loss": 2 - i * .1, "train_cls_loss": 1 - i * .05, "train_sev_loss": 1 - i * .05,
                     "val_cls_macro_f1": .5 + i * .03, "val_sev_macro_f1": .4 + i * .03, "val_score": .45 + i * .03} for i in range(1, 8)]
            R.plot_history(hist, t / "hist.png")
            agg = R.aggregate_seeds([R.experiment_row("A", self.res), R.experiment_row("B", self.res)])
            R.plot_comparison(agg, {"cls_macro_f1": "cls", "sev_macro_f1": "sev"}, "cmp", t / "cmp.png")
            img = np.full((16, 16), .2, np.float32); img[4:8, 4:8] = 1
            sc = lambda b: b[:, 4:8, 4:8].mean(axis=(1, 2))
            good = np.zeros((16, 16), np.float32); good[4:8, 4:8] = 1
            faith = {"EL": {"gradcam": XE.aggregate([XE.deletion_insertion(img, good, sc, 10)]),
                            "random": XE.aggregate([XE.deletion_insertion(img, XE.random_cam((16, 16), np.random.default_rng(0)), sc, 10)])}}
            R.plot_xai_curves(faith, t / "xai.png")
            R.plot_saliency_gallery([{"gray": img, "cams": {"Grad-CAM": good, "Grad-CAM++": good}, "title": "x"}], t / "gal.png")
            R.plot_class_counts({"a": 3, "b": 9}, "counts", t / "counts.png")
            R.write_summary(t / "s.md", [("A", R.markdown_table(R.pretty_table(agg, {"cls_macro_f1": "F1"})))], "Test")
            R.dump_json(t / "r.json", self.res)
            for f in ("cm", "sev", "f1", "rel", "hist", "cmp", "xai", "gal", "counts"):
                self.assertGreater((t / f"{f}.png").stat().st_size, 2000, f)
            self.assertIn("| Experiment |", (t / "s.md").read_text())


if __name__ == "__main__":
    unittest.main()
