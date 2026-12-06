"""Torch-free tests for the training package. Run from the training folder:  python -m unittest discover -s tests -v"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent / "backend"))

from sgtrain import data as D, evaluation as E, export as X, labels as L, metrics as M, xai_eval as XE  # noqa: E402


def make_elpv(root: Path, probs, types=None):
    (root / "images").mkdir(parents=True)
    lines = []
    for i, p in enumerate(probs):
        Image.fromarray(np.full((30, 30), 50 + i, np.uint8)).save(root / "images" / f"cell{i:04d}.png")
        lines.append(f"images/cell{i:04d}.png {p} {(types or ['mono'] * len(probs))[i]}")
    (root / "labels.csv").write_text("\n".join(lines) + "\n")


def make_ir(root: Path, classes, as_list=False):
    (root / "images").mkdir(parents=True)
    recs = {}
    for i, c in enumerate(classes):
        Image.fromarray(np.full((24, 40), 10 + i, np.uint8)).save(root / "images" / f"{i}.jpg")
        recs[str(i)] = {"image_filepath": f"images/{i}.jpg", "anomaly_class": c}
    (root / "module_metadata.json").write_text(json.dumps(list(recs.values()) if as_list else recs))


class LabelTests(unittest.TestCase):
    def test_severity_levels(self):
        for p, lvl in ((0, 0), (0.0, 0), (0.3333333333333333, 1), (0.6666666666666666, 2), (1.0, 3), ("0.3333", 1)):
            self.assertEqual(L.el_severity_level(p), lvl)
        for bad in (0.5, 0.1, 1.5, -0.33):
            with self.assertRaises(ValueError):
                L.el_severity_level(bad)

    def test_el_class_threshold(self):
        self.assertEqual(L.el_class(0.0), L.CLS_NORMAL)
        self.assertEqual(L.el_class(0.3333), L.CLS_EL_DEFECT)
        self.assertEqual(L.el_class(0.3333, defect_min_prob=0.5), L.CLS_NORMAL)
        self.assertEqual(L.el_class(0.6667, defect_min_prob=0.5), L.CLS_EL_DEFECT)

    def test_ir_classes(self):
        self.assertEqual(L.ir_class("No-Anomaly"), 0)
        self.assertEqual(len({L.ir_class(c) for c in L.IR_CLASSES}), 11)
        self.assertEqual(L.CLS_NAMES[L.ir_class("Cracking")], "Cracking")
        with self.assertRaises(ValueError):
            L.ir_class("Short-Circuit")  # not in the dataset -> must not be silently accepted

    def test_modality_mask(self):
        m = L.cls_modality_mask()
        self.assertTrue(m[0, 0] and m[0, 1] and not m[0, 2:].any())
        self.assertTrue(m[1, 0] and not m[1, 1] and m[1, 2:].all())


class DataTests(unittest.TestCase):
    def test_elpv_index(self):
        with tempfile.TemporaryDirectory() as t:
            make_elpv(Path(t), ["0.0", "0.3333333333333333", "0.6666666666666666", "1.0"], ["mono", "poly", "mono", "poly"])
            ix = D.load_elpv_index(t)
            self.assertEqual(len(ix), 4)
            self.assertEqual(ix.sev.tolist(), [0, 1, 2, 3])
            self.assertEqual(ix.cls.tolist(), [0, 1, 1, 1])
            self.assertTrue((ix.modality == L.MODALITY_EL).all())
            self.assertEqual(D.load_gray(ix.paths[0]).dtype, np.uint8)

    def test_elpv_errors_are_explicit(self):
        with tempfile.TemporaryDirectory() as t:
            with self.assertRaises(D.DatasetNotFound):
                D.load_elpv_index(Path(t) / "nothing")
            make_elpv(Path(t) / "a", ["0.5"])
            with self.assertRaises(ValueError):
                D.load_elpv_index(Path(t) / "a")

    def test_ir_index_dict_list_and_folder_layouts(self):
        classes = ["No-Anomaly", "Cell", "Hot-Spot", "No-Anomaly", "Vegetation"]
        for as_list in (False, True):
            with tempfile.TemporaryDirectory() as t:
                make_ir(Path(t), classes, as_list)
                ix = D.load_ir_index(t)
                self.assertEqual(len(ix), 5)
                self.assertTrue((ix.sev == L.SEV_IGNORE).all())
                self.assertEqual(ix.cls[0], 0)
                self.assertEqual(L.CLS_NAMES[ix.cls[2]], "Hot-Spot")
        with tempfile.TemporaryDirectory() as t:
            for c in ("No-Anomaly", "Soiling"):
                (Path(t) / c).mkdir()
                Image.fromarray(np.zeros((24, 40), np.uint8)).save(Path(t) / c / "a.png")
            ix = D.load_ir_index(t)
            self.assertEqual(sorted(L.CLS_NAMES[c] for c in ix.cls), ["Normal", "Soiling"])

    def test_ir_cap_per_class_is_deterministic(self):
        with tempfile.TemporaryDirectory() as t:
            make_ir(Path(t), ["No-Anomaly"] * 10 + ["Cell"] * 6)
            a, b = D.load_ir_index(t, max_per_class=4, seed=1), D.load_ir_index(t, max_per_class=4, seed=1)
            self.assertEqual(len(a), 8)
            self.assertEqual(a.paths.tolist(), b.paths.tolist())

    def test_concat_and_subset(self):
        with tempfile.TemporaryDirectory() as t:
            make_elpv(Path(t) / "e", ["0.0", "1.0"]); make_ir(Path(t) / "i", ["Cell", "No-Anomaly", "Cell"])
            ix = D.Index.concat([D.load_elpv_index(Path(t) / "e"), D.load_ir_index(Path(t) / "i")])
            self.assertEqual(len(ix), 5)
            self.assertEqual(len(ix.subset(ix.modality == L.MODALITY_IR)), 3)

    def test_split_is_stratified_disjoint_and_reproducible(self):
        keys = np.array(["a"] * 100 + ["b"] * 30 + ["c"] * 3 + ["d"] * 1)
        s1, s2 = D.stratified_split(keys, seed=7), D.stratified_split(keys, seed=7)
        self.assertTrue((s1 == s2).all())
        self.assertFalse((s1 == D.stratified_split(keys, seed=8)).all())
        for k in "abc":
            self.assertEqual(set(s1[keys == k]), {0, 1, 2}, k)  # every stratum with >=3 members in all splits
        self.assertEqual(s1[keys == "d"].tolist(), [0])
        self.assertAlmostEqual((s1[keys == "a"] == 0).mean(), 0.70, delta=0.02)
        self.assertEqual(int((s1[keys == "a"] == 1).sum()), 15)

    def test_sampling_weights(self):
        mod = np.array([0] * 100 + [1] * 900)
        cls = np.array([0] * 50 + [1] * 50 + [0] * 800 + [2] * 100)
        w = D.sampling_weights(mod, cls, el_fraction=0.4, alpha=0.5)
        self.assertAlmostEqual(w[mod == 0].sum(), 0.4)
        self.assertAlmostEqual(w[mod == 1].sum(), 0.6)
        self.assertGreater(w[(mod == 1) & (cls == 2)][0], w[(mod == 1) & (cls == 0)][0])  # rare class up-weighted
        only_ir = D.sampling_weights(mod[100:], cls[100:], 0.4, 0.5)
        self.assertAlmostEqual(only_ir.sum(), 1.0)  # single modality -> share renormalised


class MetricTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.y = rng.integers(0, 5, 400)
        self.p = np.where(rng.random(400) < 0.7, self.y, rng.integers(0, 5, 400))

    def test_against_sklearn(self):
        from sklearn import metrics as sk
        cm = M.confusion_matrix(self.y, self.p, 5)
        self.assertTrue((cm == sk.confusion_matrix(self.y, self.p, labels=range(5))).all())
        s = M.summarize(cm)
        self.assertAlmostEqual(s["accuracy"], sk.accuracy_score(self.y, self.p))
        self.assertAlmostEqual(s["macro_f1"], sk.f1_score(self.y, self.p, average="macro"))
        self.assertAlmostEqual(s["macro_precision"], sk.precision_score(self.y, self.p, average="macro"))
        self.assertAlmostEqual(s["macro_recall"], sk.recall_score(self.y, self.p, average="macro"))
        self.assertAlmostEqual(s["weighted_f1"], sk.f1_score(self.y, self.p, average="weighted"))
        self.assertAlmostEqual(M.quadratic_weighted_kappa(cm), sk.cohen_kappa_score(self.y, self.p, weights="quadratic"))

    def test_absent_classes_do_not_pull_macro_down(self):
        cm = M.confusion_matrix([0, 0, 1, 1], [0, 0, 1, 1], 4)
        self.assertEqual(M.summarize(cm)["macro_f1"], 1.0)

    def test_auc_and_spearman_against_scipy_sklearn(self):
        from scipy.stats import spearmanr
        from sklearn.metrics import roc_auc_score
        rng = np.random.default_rng(1)
        yt = rng.integers(0, 2, 300); sc = np.round(rng.random(300) + 0.4 * yt, 1)  # ties on purpose
        self.assertAlmostEqual(M.roc_auc_binary(yt, sc), roc_auc_score(yt, sc))
        a, b = rng.random(200), rng.random(200); a[:50] = 0.3
        self.assertAlmostEqual(M.spearman(a, b), spearmanr(a, b)[0], places=9)
        self.assertTrue(np.isnan(M.roc_auc_binary(np.zeros(5), np.arange(5))))

    def test_ordinal_and_ece(self):
        cm = np.array([[5, 1, 0], [0, 4, 2], [0, 0, 6]])
        o = M.ordinal_summary(cm)
        self.assertAlmostEqual(o["mae_levels"], 3 / 18)
        self.assertEqual(o["within_one_level"], 1.0)
        probs = np.array([[0.9, 0.1]] * 10)
        self.assertAlmostEqual(M.expected_calibration_error(probs, np.array([0] * 10))["ece"], 0.1)
        self.assertAlmostEqual(M.expected_calibration_error(probs, np.array([0] * 9 + [1]))["ece"], 0.0)


class EvaluationTests(unittest.TestCase):
    def build(self):
        with tempfile.TemporaryDirectory() as t:
            make_elpv(Path(t) / "e", ["0.0", "0.0", "0.3333333333333333", "0.6666666666666666", "1.0", "1.0"])
            make_ir(Path(t) / "i", ["No-Anomaly", "No-Anomaly", "Cracking", "Soiling", "Hot-Spot"])
            return D.Index.concat([D.load_elpv_index(Path(t) / "e"), D.load_ir_index(Path(t) / "i")])

    def one_hot(self, idx, n, conf=8.0):
        z = np.zeros((len(idx), n)); z[np.arange(len(idx)), idx] = conf
        return z

    def test_perfect_and_cross_modality(self):
        ix = self.build()
        res = E.evaluate(self.one_hot(ix.cls, 13), self.one_hot(np.where(ix.sev < 0, 0, ix.sev), 4), ix)
        self.assertEqual(res["classification"]["overall"]["accuracy"], 1.0)
        self.assertEqual(res["classification"]["cross_modality_error_rate"], 0.0)
        self.assertEqual(res["severity_el"]["summary"]["accuracy"], 1.0)
        self.assertEqual(res["severity_el"]["summary"]["n"], 6)  # IR samples excluded from severity
        self.assertEqual(res["classification_by_modality"]["IR"]["fault_only_11_class"]["summary"]["accuracy"], 1.0)
        bad = ix.cls.copy(); bad[0] = L.ir_class("Soiling")      # an EL cell predicted as an IR fault class
        res2 = E.evaluate(self.one_hot(bad, 13), None, ix)
        self.assertAlmostEqual(res2["classification"]["cross_modality_error_rate"], 1 / len(ix))
        self.assertNotIn("severity_el", res2)

    def test_binary_view_and_score(self):
        ix = self.build()
        res = E.evaluate(self.one_hot(ix.cls, 13), self.one_hot(np.where(ix.sev < 0, 0, ix.sev), 4), ix)
        b = res["classification_by_modality"]["EL"]["binary_normal_vs_defective"]
        self.assertEqual((b["tp"], b["tn"], b["fp"], b["fn"]), (4, 2, 0, 0))
        self.assertEqual(b["auc"], 1.0)
        self.assertEqual(E.validation_score(res), 1.0)


class XaiMathTests(unittest.TestCase):
    def test_faithful_map_beats_random_and_inverted(self):
        h = w = 32
        img = np.full((h, w), 0.2, np.float32); img[8:16, 8:16] = 1.0           # the "defect"
        score = lambda batch: batch[:, 8:16, 8:16].mean(axis=(1, 2))             # model looks only at the defect
        good = np.zeros((h, w), np.float32); good[8:16, 8:16] = 1.0
        bad = 1.0 - good
        rg, rb = (XE.deletion_insertion(img, c, score, steps=16) for c in (good, bad))
        self.assertLess(rg["deletion_auc"], rb["deletion_auc"])
        self.assertGreater(rg["insertion_auc"], rb["insertion_auc"])
        rng = np.random.default_rng(0)
        rr = [XE.deletion_insertion(img, XE.random_cam((h, w), rng), score, 16) for _ in range(20)]
        agg = XE.aggregate(rr)
        self.assertLess(rg["deletion_auc"], agg["deletion_auc"])
        self.assertGreater(rg["insertion_auc"], agg["insertion_auc"])
        self.assertEqual(rg["deletion"].shape, (17,))
        self.assertAlmostEqual(rg["deletion"][0], rg["insertion"][-1])           # both ends equal the unmodified image score

    def test_shape_mismatch_rejected(self):
        with self.assertRaises(ValueError):
            XE.deletion_insertion(np.zeros((8, 8)), np.zeros((4, 4)), lambda b: b.mean(axis=(1, 2)))


class ExportTests(unittest.TestCase):
    def test_config_is_accepted_by_the_web_app(self):
        from app.models.model_config import parse_model_config
        for backbone, target_layer in (("resnet50", "layer4"), ("efficientnet_b0", "features.8")):
            cfg = X.build_app_config("test", "model/checkpoints/x.pth", backbone)
            parsed = parse_model_config(cfg)
            self.assertTrue(parsed.multitask)
            self.assertEqual(parsed.architecture, f"multitask_{backbone}")
            self.assertEqual(parsed.gradcam.target_layer, target_layer)
            self.assertEqual([c.name for c in parsed.heads["defect"].classes], L.CLS_NAMES)
            self.assertEqual([c.is_normal for c in parsed.heads["defect"].classes].count(True), 1)
            self.assertEqual([c.tier for c in parsed.heads["severity"].classes], L.SEV_TIERS)
            self.assertEqual(parsed.severity_applies_to_defect_classes, ["Normal", "EL defect"])
            with tempfile.TemporaryDirectory() as t:
                p = X.write_app_files(t, cfg)
                self.assertEqual(json.loads(p.read_text())["architecture"], f"multitask_{backbone}")


if __name__ == "__main__":
    unittest.main()
