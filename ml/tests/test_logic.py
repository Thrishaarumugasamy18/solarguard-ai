"""Tests for the torch-free parts of the ML package. Run:  python -m unittest discover -s tests -v"""
import sys, unittest
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ml"))
sys.path.insert(0, str(ROOT / "backend"))

from solarguard_mtl import labels as L, metrics as M, head_slicing as H  # noqa: E402


class LabelTests(unittest.TestCase):
    def test_el_levels(self):
        self.assertEqual(L.el_labels(0.0), (0, 0))
        self.assertEqual(L.el_labels(0.3333), (1, 1))
        self.assertEqual(L.el_labels(0.6667), (1, 2))
        self.assertEqual(L.el_labels(1.0), (1, 3))

    def test_ir_labels(self):
        self.assertEqual(L.ir_labels("No-Anomaly"), (0, 0, True))
        c, s, sup = L.ir_labels("Diode")
        self.assertEqual(L.CLASS_NAMES[c], "IR:Diode"); self.assertEqual(s, 3); self.assertTrue(sup)
        self.assertEqual(L.ir_labels("Soiling", "none")[2], False)
        with self.assertRaises(ValueError): L.ir_labels("Bogus")

    def test_rule_covers_every_class_and_masks_are_disjoint_except_normal(self):
        self.assertEqual(set(L.IR_SEVERITY_RULE), set(L.IR_ANOMALY_CLASSES) | {L.NO_ANOMALY})
        self.assertEqual(set(L.VALID_CLASSES[L.EL]) & set(L.VALID_CLASSES[L.IR]), {0})
        self.assertEqual(len(L.valid_class_mask(L.EL)), L.N_CLASSES)
        self.assertEqual(sum(L.valid_class_mask(L.IR)), 12)  # Normal + 11 anomalies
        self.assertEqual(sum(L.valid_class_mask(L.RGB)), 0)  # RGB has modality supervision only
        self.assertEqual(L.N_MODALITIES, 3)
        self.assertEqual(L.N_CLASSES, 13)


class MetricTests(unittest.TestCase):
    def test_hand_computed_prf(self):
        y = [0, 0, 0, 1, 1, 2]; p = [0, 0, 1, 1, 1, 0]
        r = M.summarize(y, p, 3)
        # class0: tp2 pred3 sup3 -> P=2/3 R=2/3 ; class1: tp2 pred3 sup2 -> P=2/3 R=1 ; class2: tp0 sup1 -> 0
        self.assertAlmostEqual(r["accuracy"], 4 / 6)
        self.assertAlmostEqual(r["precision_macro"], (2/3 + 2/3 + 0) / 3)
        self.assertAlmostEqual(r["recall_macro"], (2/3 + 1 + 0) / 3)
        f1 = [2/3, 0.8, 0.0]
        self.assertAlmostEqual(r["f1_macro"], sum(f1) / 3)
        self.assertAlmostEqual(r["f1_weighted"], (f1[0]*3 + f1[1]*2 + 0) / 6)

    def test_absent_classes_do_not_drag_macro(self):
        r = M.summarize([0, 0, 1, 1], [0, 0, 1, 1], 5)
        self.assertEqual(r["f1_macro"], 1.0); self.assertEqual(r["n_classes_present"], 2)

    def test_auroc(self):
        self.assertAlmostEqual(M.auroc_binary([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8]), 0.75)
        self.assertAlmostEqual(M.auroc_binary([0, 1], [0.5, 0.5]), 0.5)  # ties
        self.assertTrue(np.isnan(M.auroc_binary([1, 1], [0.2, 0.3])))

    def test_qwk_and_mae(self):
        self.assertAlmostEqual(M.quadratic_weighted_kappa([0, 1, 2, 3], [0, 1, 2, 3], 4), 1.0)
        self.assertLess(M.quadratic_weighted_kappa([0, 1, 2, 3], [3, 2, 1, 0], 4), 0)
        self.assertAlmostEqual(M.ordinal_mae([0, 3], [1, 1]), 1.5)

    def test_ece(self):
        e, _ = M.expected_calibration_error([1.0] * 10, [1] * 10); self.assertAlmostEqual(e, 0.0)
        e, _ = M.expected_calibration_error([0.9] * 10, [1] * 5 + [0] * 5); self.assertAlmostEqual(e, 0.4)

    def test_bootstrap_ci_brackets_point_estimate(self):
        rng = np.random.default_rng(0); y = rng.integers(0, 3, 300); p = np.where(rng.random(300) < 0.8, y, rng.integers(0, 3, 300))
        pt = M.summarize(y, p, 3)["f1_macro"]; lo, hi = M.bootstrap_ci(y, p, 3, n_boot=200)
        self.assertLessEqual(lo, pt); self.assertGreaterEqual(hi, pt); self.assertLess(hi - lo, 0.2)

    def test_stratified_split(self):
        strata = np.array([0] * 100 + [1] * 40 + [2] * 5 + [3] * 2)
        tr, va, te = M.stratified_split(strata, seed=1)
        self.assertEqual(len(set(tr) | set(va) | set(te)), len(strata))
        self.assertFalse(set(tr) & set(va) or set(tr) & set(te) or set(va) & set(te))
        for s in (0, 1, 2):  # every stratum with >=3 samples appears in val and test
            self.assertTrue((strata[va] == s).any() and (strata[te] == s).any())
        self.assertTrue((strata[tr] == 3).all() or (strata[tr] == 3).sum() == 2)  # tiny stratum stays in train
        self.assertAlmostEqual(len(tr) / len(strata), 0.7, delta=0.05)
        tr2, _, _ = M.stratified_split(strata, seed=1); self.assertTrue((tr == tr2).all())  # reproducible


class ExportTests(unittest.TestCase):
    def test_slice_linear(self):
        w = np.arange(13 * 4, dtype=float).reshape(13, 4); b = np.arange(13, dtype=float)
        w2, b2 = H.slice_linear(w, b, L.VALID_CLASSES[L.EL])
        self.assertEqual(w2.shape, (2, 4)); self.assertTrue((w2[1] == w[1]).all()); self.assertEqual(b2.tolist(), [0.0, 1.0])
        w3, b3 = H.slice_linear(w, b, L.VALID_CLASSES[L.IR]); self.assertEqual(w3.shape, (12, 4)); self.assertEqual(b3[1], 2.0)

    def test_exported_configs_pass_the_websites_own_validator(self):
        from app.models.model_config import parse_model_config
        for mod in (L.EL, L.IR):
            cfg = parse_model_config(H.website_config(mod, "model/checkpoints/x.pth", "t", ir_severity_note=True))
            self.assertTrue(cfg.multitask); self.assertEqual(cfg.architecture, "multitask_resnet50")
            self.assertEqual(len(cfg.heads["defect"].classes), 2 if mod == L.EL else 12)
            self.assertEqual([c.tier for c in cfg.heads["severity"].classes], L.SEVERITY_TIERS)
        ir = H.website_config(L.IR, "c", "t")["heads"]["defect"]["classes"]
        self.assertIn("Hot-Spot", [c["name"] for c in ir]); self.assertEqual(ir[0], {"name": "Normal", "is_normal": True})


if __name__ == "__main__":
    unittest.main()
