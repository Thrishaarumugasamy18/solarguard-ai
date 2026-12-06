"""Core tests that need neither PyTorch nor FastAPI.

Run from the backend folder:   python -m unittest discover -s tests -v
(pytest also works:             pytest)

A FakeModel stands in for the trained network ONLY inside these tests, to exercise the
pipeline around it (validation, tiering, saving, analytics, exports). The application
itself never fabricates predictions.
"""
from __future__ import annotations

import io
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
_TMP = tempfile.mkdtemp(prefix="solarguard_test_")
os.environ["DATA_DIR"] = _TMP

from app.config import settings  # noqa: E402
from app.database.repository import InspectionRepository  # noqa: E402
from app.models.model_config import ModelConfigError, parse_model_config  # noqa: E402
from app.services import analytics_service, recommendations as rec, report_service  # noqa: E402
from app.services.analysis_cache import AnalysisCache  # noqa: E402
from app.services.inspection_service import InspectionService  # noqa: E402
from app.services.model_service import (GradcamOutput, HeadPrediction, InferenceOutput,  # noqa: E402
                                        ModelNotReadyError, ModelService)
from app.utils.images import ImageValidationError, preprocess_array, validate_upload  # noqa: E402


def png(size=(64, 48), mode="L", value=120) -> bytes:
    buf = io.BytesIO()
    Image.new(mode, size, value).save(buf, "PNG")
    return buf.getvalue()


def cfg_dict(**over):
    base = {
        "model_name": "t", "checkpoint": "model/checkpoints/x.pth", "architecture": "multitask_resnet18",
        "input_size": [224, 224], "input_channels": 3,
        "heads": {
            "defect": {"classes": [{"name": "Normal", "is_normal": True}, {"name": "Defective"}]},
            "severity": {"classes": [{"name": "0.0", "tier": "normal"}, {"name": "0.33", "tier": "mild"},
                                     {"name": "0.67", "tier": "moderate"}, {"name": "1.0", "tier": "critical"}]},
        },
    }
    base.update(over)
    return base


class FakeModel:
    """Test double with the same surface as ModelService."""
    ready = True
    message = "fake"

    def __init__(self, defect_idx=1, sev_idx=3, with_severity=True, with_cam=True, severity_note=None):
        self.defect_idx, self.sev_idx, self.with_severity, self.with_cam = defect_idx, sev_idx, with_severity, with_cam
        self.severity_note = severity_note  # set together with with_severity=False to mimic 'severity withheld for this finding'

    def infer(self, image, display_rgb):
        defect = HeadPrediction("defect", self.defect_idx, ["Normal", "Defective"][self.defect_idx], 0.91,
                                [{"name": "Normal", "probability": 0.09}, {"name": "Defective", "probability": 0.91}],
                                is_normal=self.defect_idx == 0)
        heads = {"defect": defect}
        if self.with_severity:
            tiers = ["normal", "mild", "moderate", "critical"]
            heads["severity"] = HeadPrediction(
                "severity", self.sev_idx, ["0.0", "0.33", "0.67", "1.0"][self.sev_idx], 0.77,
                [{"name": n, "probability": 0.25} for n in ["0.0", "0.33", "0.67", "1.0"]],
                tier=tiers[self.sev_idx], dataset_label=["0.0", "0.33", "0.67", "1.0"][self.sev_idx])
        cam = GradcamOutput(False, "off")
        if self.with_cam:
            h, w = display_rgb.shape[:2]
            heat = np.zeros((h, w, 3), np.uint8)
            heat[..., 0] = 200
            cam = GradcamOutput(True, None, "gradcam", "defect", "layer4", heat, display_rgb.copy())
        return InferenceOutput(heads=heads, gradcam=cam, model_name="FakeModel", severity_note=self.severity_note)


class ModelConfigTests(unittest.TestCase):
    def test_valid_multitask(self):
        c = parse_model_config(cfg_dict())
        self.assertTrue(c.multitask)
        self.assertEqual(c.heads["severity"].classes[3].tier, "critical")

    def test_efficientnet_multitask_and_gradcam_target(self):
        c = parse_model_config(cfg_dict(
            architecture="multitask_efficientnet_b0",
            gradcam={"target_layer": "features.8"},
        ))
        self.assertTrue(c.multitask)
        self.assertEqual(c.gradcam.target_layer, "features.8")

    def test_severity_class_needs_tier(self):
        bad = cfg_dict()
        del bad["heads"]["severity"]["classes"][1]["tier"]
        with self.assertRaises(ModelConfigError):
            parse_model_config(bad)

    def test_defect_head_needs_normal_class(self):
        bad = cfg_dict()
        bad["heads"]["defect"]["classes"] = [{"name": "A"}, {"name": "B"}]
        with self.assertRaises(ModelConfigError):
            parse_model_config(bad)

    def test_multitask_needs_both_heads(self):
        bad = cfg_dict()
        del bad["heads"]["severity"]
        with self.assertRaises(ModelConfigError):
            parse_model_config(bad)

    def test_unknown_architecture(self):
        with self.assertRaises(ModelConfigError):
            parse_model_config(cfg_dict(architecture="vgg"))

    def test_checkpoint_required(self):
        with self.assertRaises(ModelConfigError):
            parse_model_config(cfg_dict(checkpoint=""))


class ModelServiceHonestyTests(unittest.TestCase):
    def test_missing_config_reports_not_configured(self):
        svc = ModelService(Path(_TMP) / "nope.json")
        svc.load()
        self.assertFalse(svc.ready)
        self.assertEqual(svc.state, "not_configured")
        with self.assertRaises(ModelNotReadyError):
            svc.infer(Image.new("RGB", (64, 64)), np.zeros((64, 64, 3), np.uint8))
        st = svc.status()
        self.assertFalse(st["tasks"]["severity"]["supported"])
        self.assertFalse(st["gradcam"]["available"])

    def test_missing_checkpoint_reports_exact_path(self):
        import json
        p = Path(_TMP) / "cfg.json"
        p.write_text(json.dumps(cfg_dict(checkpoint="model/checkpoints/missing.pth")))
        svc = ModelService(p)
        svc.load()
        self.assertEqual(svc.state, "checkpoint_missing")
        self.assertIn("missing.pth", svc.message)

    def test_invalid_json_config(self):
        p = Path(_TMP) / "bad.json"
        p.write_text("{not json")
        svc = ModelService(p)
        svc.load()
        self.assertEqual(svc.state, "invalid_config")


class ImageTests(unittest.TestCase):
    def test_accepts_png_and_rejects_bad_inputs(self):
        validate_upload("a.png", png(), 1_000_000)
        with self.assertRaises(ImageValidationError) as e:
            validate_upload("a.gif", png(), 1_000_000)
        self.assertEqual(e.exception.code, "unsupported_type")
        with self.assertRaises(ImageValidationError) as e:
            validate_upload("a.png", b"", 1_000_000)
        self.assertEqual(e.exception.code, "empty_file")
        with self.assertRaises(ImageValidationError) as e:
            validate_upload("a.png", b"not an image", 1_000_000)
        self.assertEqual(e.exception.code, "corrupt_image")
        with self.assertRaises(ImageValidationError) as e:
            validate_upload("a.png", png(), 10)
        self.assertEqual(e.exception.code, "file_too_large")
        with self.assertRaises(ImageValidationError) as e:
            validate_upload("a.png", png((8, 8)), 1_000_000)
        self.assertEqual(e.exception.code, "too_small")

    def test_extension_content_mismatch(self):
        buf = io.BytesIO()
        Image.new("RGB", (64, 64)).save(buf, "BMP")
        with self.assertRaises(ImageValidationError) as e:
            validate_upload("fake.png", buf.getvalue(), 1_000_000)
        self.assertEqual(e.exception.code, "format_mismatch")

    def test_preprocess_shape_and_normalisation(self):
        cfg = parse_model_config(cfg_dict(input_size=[100, 120]))
        arr = preprocess_array(Image.new("L", (300, 200), 255), cfg)
        self.assertEqual(arr.shape, (3, 100, 120))
        self.assertAlmostEqual(float(arr[0, 0, 0]), (1 - 0.485) / 0.229, places=4)

    def test_preprocess_single_channel(self):
        cfg = parse_model_config(cfg_dict(input_channels=1, mean=[0.5], std=[0.5]))
        arr = preprocess_array(Image.new("RGB", (64, 64), (255, 255, 255)), cfg)
        self.assertEqual(arr.shape, (1, 224, 224))
        self.assertAlmostEqual(float(arr[0, 0, 0]), 1.0, places=4)

    def test_16bit_grayscale_is_scaled(self):
        arr16 = (np.ones((64, 64), np.uint16) * 65535)
        im = Image.fromarray(arr16)
        cfg = parse_model_config(cfg_dict())
        out = preprocess_array(im, cfg)
        self.assertAlmostEqual(float(out[0, 0, 0]), (1 - 0.485) / 0.229, places=3)


class TierTests(unittest.TestCase):
    def test_defect_only_never_invents_severity(self):
        d = HeadPrediction("defect", 1, "Defective", 0.9, [], is_normal=False)
        tier, _ = rec.derive_tier(d, None)
        self.assertEqual(tier, "unrated")
        n = HeadPrediction("defect", 0, "Normal", 0.9, [], is_normal=True)
        self.assertEqual(rec.derive_tier(n, None)[0], "normal")

    def test_severity_tier_comes_from_mapping(self):
        d = HeadPrediction("defect", 1, "Defective", 0.9, [], is_normal=False)
        s = HeadPrediction("severity", 2, "0.67", 0.6, [], tier="moderate")
        self.assertEqual(rec.derive_tier(d, s)[0], "moderate")

    def test_head_disagreement_warns(self):
        d = HeadPrediction("defect", 0, "Normal", 0.9, [], is_normal=True)
        s = HeadPrediction("severity", 3, "1.0", 0.6, [], tier="critical")
        tier, warnings = rec.derive_tier(d, s)
        self.assertEqual(tier, "critical")
        self.assertTrue(warnings)

    def test_solar_ai_rgb_severity_is_a_labeled_defect_rule_proxy(self):
        from app.services.solar_ai_model import SolarAIModelService

        severity = SolarAIModelService._rgb_severity_proxy("Electrical-damage", 0.955)
        self.assertEqual(severity.class_name, "Critical")
        self.assertEqual(severity.tier, "critical")
        self.assertEqual(severity.source, "defect_class_rule")
        self.assertEqual(severity.confidence, 0.955)


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.db = Path(tempfile.mkdtemp(dir=_TMP)) / "t.db"
        self.repo = InspectionRepository(self.db)
        self.cache = AnalysisCache(8)

    def svc(self, model):
        return InspectionService(model, self.repo, self.cache)

    def test_analyze_without_ready_model_refuses(self):
        class NotReady:
            ready = False
            message = "no model"
        with self.assertRaises(ModelNotReadyError):
            self.svc(NotReady()).analyze("a.png", png())

    def test_analyze_validates_before_model(self):
        with self.assertRaises(ImageValidationError):
            self.svc(FakeModel()).analyze("a.txt", b"hello")

    def test_full_analyze_save_get_roundtrip(self):
        s = self.svc(FakeModel())
        r = s.analyze("cell_1.png", png())
        self.assertEqual(r["tier"], "critical")
        self.assertTrue(r["severity"]["available"])
        self.assertTrue(r["images"]["overlay"].startswith("data:image/png;base64,"))
        self.assertFalse(r["saved"])
        self.assertEqual(self.repo.count(), 0)  # nothing persisted until the engineer saves
        saved = s.save(r["id"], store_images=True, notes="check string 4")
        self.assertTrue(saved["saved"])
        self.assertEqual(saved["notes"], "check string 4")
        self.assertEqual(self.repo.count(), 1)
        self.assertIsNotNone(s.image_path(r["id"], "overlay"))
        # idempotent save
        s.save(r["id"])
        self.assertEqual(self.repo.count(), 1)
        # expired analysis
        with self.assertRaises(KeyError):
            s.save("INS-NOPE")

    def test_defect_only_model_reports_severity_unavailable(self):
        s = self.svc(FakeModel(with_severity=False, with_cam=False))
        r = s.analyze("c.png", png())
        self.assertFalse(r["severity"]["available"])
        self.assertEqual(r["severity"]["message"], rec.SEVERITY_UNAVAILABLE)
        self.assertEqual(r["tier"], "unrated")
        self.assertFalse(r["gradcam"]["available"])
        self.assertIsNone(r["images"]["heatmap"])

    def test_save_without_images_and_delete(self):
        s = self.svc(FakeModel(defect_idx=0, sev_idx=0))
        r = s.analyze("n.png", png())
        saved = s.save(r["id"], store_images=False)
        self.assertFalse(saved["images_stored"])
        self.assertIsNone(s.image_path(r["id"], "display"))
        self.assertEqual(saved["maintenance_status"], "not_required")
        self.assertTrue(s.delete(r["id"]))
        self.assertFalse(s.delete(r["id"]))

    def test_update_filters_and_sorting(self):
        s = self.svc(FakeModel())
        ids = []
        for name, sev in (("a.png", 3), ("b.png", 1), ("c.png", 2)):
            s.model = FakeModel(sev_idx=sev)
            ids.append(s.save(s.analyze(name, png(), batch_id="B1", batch_name="Row 1")["id"])["id"])
        self.repo.update(ids[0], {"maintenance_status": "resolved", "notes": "fixed", "planned_date": "2026-11-01"},
                         "2026-01-01T00:00:00+00:00")
        rows, total = self.repo.list({"tier": "critical"})
        self.assertEqual(total, 1)
        self.assertEqual(rows[0]["maintenance_status"], "resolved")
        rows, _ = self.repo.list({}, sort="tier", order="asc")
        self.assertEqual([r["tier"] for r in rows], ["critical", "moderate", "mild"])
        rows, total = self.repo.list({"q": "fixed"})
        self.assertEqual(total, 1)
        rows, total = self.repo.list({"batch_id": "B1"})
        self.assertEqual(total, 3)
        self.assertEqual(self.repo.batches()[0]["count"], 3)
        # SQL injection attempt is treated as plain text
        _, total = self.repo.list({"q": "'; DROP TABLE inspections;--"})
        self.assertEqual(total, 0)
        self.assertEqual(self.repo.count(), 3)
        # non-updatable columns are ignored
        self.repo.update(ids[1], {"tier": "normal", "id": "X"}, "2026-01-01T00:00:00+00:00")
        self.assertEqual(self.repo.get(ids[1])["tier"], "mild")

    def test_persistence_across_restart(self):
        s = self.svc(FakeModel())
        s.save(s.analyze("p.png", png())["id"])
        reopened = InspectionRepository(self.db)
        self.assertEqual(reopened.count(), 1)

    def test_analytics_counts_match_saved_rows(self):
        s = self.svc(FakeModel())
        for sev, d in ((3, 1), (2, 1), (0, 0), (0, 0), (1, 1)):
            s.model = FakeModel(defect_idx=d, sev_idx=sev)
            s.save(s.analyze("x.png", png())["id"])
        a = analytics_service.compute(self.repo.list_all())
        self.assertEqual((a["total"], a["normal"], a["defective"], a["critical"]), (5, 2, 3, 1))
        self.assertEqual({t["tier"]: t["count"] for t in a["severity_distribution"]}["moderate"], 1)
        self.assertEqual(len(a["priority_list"]), 2)
        self.assertEqual(a["priority_list"][0]["tier"], "critical")
        empty = analytics_service.compute([])
        self.assertEqual(empty["total"], 0)
        self.assertIsNone(empty["defect_rate"])

    def test_csv_export_and_formula_injection(self):
        s = self.svc(FakeModel())
        saved = s.save(s.analyze("=HYPERLINK(1).png", png())["id"])
        text = report_service.rows_to_csv(self.repo.list_all())
        lines = text.strip().splitlines()
        self.assertEqual(len(lines), 2)
        self.assertIn("Inspection ID", lines[0])
        self.assertIn(saved["id"], lines[1])
        self.assertIn("'=HYPERLINK", lines[1])  # neutralised
        self.assertIn("critical", lines[1])

    def test_csv_shows_severity_not_available(self):
        s = self.svc(FakeModel(with_severity=False))
        s.save(s.analyze("d.png", png())["id"])
        self.assertIn("Not available", report_service.rows_to_csv(self.repo.list_all()))

    def test_pdf_report_is_generated_from_saved_data(self):
        s = self.svc(FakeModel())
        saved = s.save(s.analyze("rep.png", png((200, 150))), "") if False else None
        r = s.analyze("rep.png", png((200, 150)))
        s.save(r["id"], notes="Needs <b>re-check</b> & photo")
        row = self.repo.get(r["id"])
        paths = {k: s.image_path(r["id"], k) for k in ("display", "heatmap", "overlay")}
        pdf = report_service.build_pdf(row, paths)
        self.assertTrue(pdf.startswith(b"%PDF"))
        self.assertGreater(len(pdf), 4000)
        # also works when images were not stored
        r2 = s.analyze("rep2.png", png())
        s.save(r2["id"], store_images=False)
        pdf2 = report_service.build_pdf(self.repo.get(r2["id"]), {})
        self.assertTrue(pdf2.startswith(b"%PDF"))


class SeverityScopeTests(unittest.TestCase):
    def test_config_applies_to_list(self):
        ok = parse_model_config(cfg_dict(severity_applies_to_defect_classes=["Normal"]))
        self.assertEqual(ok.severity_applies_to_defect_classes, ["Normal"])
        self.assertIsNone(parse_model_config(cfg_dict()).severity_applies_to_defect_classes)
        for bad in (["Nope"], [], "Normal"):
            with self.assertRaises(ModelConfigError):
                parse_model_config(cfg_dict(severity_applies_to_defect_classes=bad))
        single = cfg_dict(architecture="resnet18", severity_applies_to_defect_classes=["Normal"])
        del single["heads"]["severity"]
        with self.assertRaises(ModelConfigError):
            parse_model_config(single)

    def test_withheld_severity_is_explained_and_persisted(self):
        db = Path(tempfile.mkdtemp(dir=_TMP)) / "w.db"
        s = InspectionService(FakeModel(with_severity=False, severity_note="Severity is only estimated for EL findings."),
                              InspectionRepository(db), AnalysisCache(4))
        r = s.analyze("ir_module.png", png((40, 24)))
        self.assertFalse(r["severity"]["available"])
        self.assertEqual(r["severity"]["message"], "Severity is only estimated for EL findings.")
        self.assertIn("only estimated for EL", r["explanation"])
        self.assertEqual(r["tier"], "unrated")          # defect flagged, severity honestly not estimated
        saved = s.save(r["id"])
        self.assertEqual(saved["severity"]["message"], "Severity is only estimated for EL findings.")
        self.assertEqual(s.get_detail(r["id"])["tier"], "unrated")

    def test_tiny_thermal_crop_is_accepted_and_shown_large(self):
        from app.utils.images import make_display_image
        img = validate_upload("module.png", png((40, 24)), 1_000_000)   # 40x24 px, typical IR crop
        self.assertEqual(img.size, (40, 24))
        self.assertGreaterEqual(max(make_display_image(img).size), 320)
        with self.assertRaises(ImageValidationError):
            validate_upload("x.png", png((12, 12)), 1_000_000)

    def test_old_database_is_migrated(self):
        import sqlite3
        db = Path(tempfile.mkdtemp(dir=_TMP)) / "old.db"
        from app.database.repository import SCHEMA
        con = sqlite3.connect(db)
        con.executescript(SCHEMA.replace("    severity_note       TEXT,\n", ""))   # the schema of the previous version
        self.assertNotIn("severity_note", {r[1] for r in con.execute("PRAGMA table_info(inspections)")})
        con.commit(); con.close()
        repo = InspectionRepository(db)
        with repo._conn() as c:
            cols = {r["name"] for r in c.execute("PRAGMA table_info(inspections)")}
        self.assertIn("severity_note", cols)


if __name__ == "__main__":
    unittest.main()
