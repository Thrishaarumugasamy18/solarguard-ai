"""HTTP-level tests. They need FastAPI (pip install -r requirements.txt) and are skipped otherwise.

Run from the backend folder:  python -m unittest discover -s tests -v
A FakeModel replaces the trained network ONLY in these tests.
"""
from __future__ import annotations

import io
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

try:
    from fastapi.testclient import TestClient
    HAVE_FASTAPI = True
except Exception:  # pragma: no cover
    HAVE_FASTAPI = False

if HAVE_FASTAPI:
    os.environ["DATA_DIR"] = tempfile.mkdtemp(prefix="solarguard_api_")
    os.environ["AUTH_REQUIRED"] = "false"   # the inspection API tests run without signing in; see test_auth.py for auth
    from PIL import Image
    from app.main import app
    from app.services.model_service import model_service
    from app.state import service
    from test_core import FakeModel


def _png() -> bytes:
    buf = io.BytesIO()
    Image.new("L", (80, 60), 100).save(buf, "PNG")
    return buf.getvalue()


@unittest.skipUnless(HAVE_FASTAPI, "FastAPI is not installed")
class ApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)  # no context manager: the lifespan (real model load) is not run
        cls._real_model = service.model

    @classmethod
    def tearDownClass(cls):
        service.model = cls._real_model

    def use_fake(self, **kw):
        service.model = FakeModel(**kw)

    def test_health_and_model_status_without_model(self):
        service.model = model_service  # real service, never loaded -> honest "not ready"
        self.assertEqual(self.client.get("/api/health").json()["status"], "ok")
        st = self.client.get("/api/model-status").json()
        self.assertFalse(st["ready"])

    def test_predict_without_model_is_503_not_fake_result(self):
        service.model = model_service
        r = self.client.post("/api/predict", files={"file": ("a.png", _png(), "image/png")})
        self.assertEqual(r.status_code, 503)
        self.assertEqual(r.json()["error"]["code"], "model_not_ready")

    def test_predict_rejects_bad_files(self):
        self.use_fake()
        r = self.client.post("/api/predict", files={"file": ("a.txt", b"hello", "text/plain")})
        self.assertEqual(r.status_code, 415)
        r = self.client.post("/api/predict", files={"file": ("a.png", b"not an image", "image/png")})
        self.assertEqual(r.status_code, 400)
        self.assertEqual(r.json()["error"]["code"], "corrupt_image")

    def test_predict_save_patch_report_delete(self):
        self.use_fake()
        r = self.client.post("/api/predict", files={"file": ("cell.png", _png(), "image/png")})
        self.assertEqual(r.status_code, 200, r.text)
        body = r.json()
        self.assertEqual(body["tier"], "critical")
        self.assertFalse(body["saved"])
        iid = body["id"]
        self.assertEqual(self.client.get(f"/api/inspections/{iid}").status_code, 404)  # not saved yet

        s = self.client.post(f"/api/inspections/{iid}/save", json={"store_images": True, "notes": "hi"})
        self.assertEqual(s.status_code, 200, s.text)
        p = self.client.patch(f"/api/inspections/{iid}", json={"review_status": "reviewed", "planned_date": "2026-12-01"})
        self.assertEqual(p.json()["review_status"], "reviewed")
        bad = self.client.patch(f"/api/inspections/{iid}", json={"planned_date": "01/12/2026"})
        self.assertEqual(bad.status_code, 422)

        pdf = self.client.get(f"/api/reports/{iid}")
        self.assertEqual(pdf.status_code, 200)
        self.assertTrue(pdf.content.startswith(b"%PDF"))
        self.assertIn("critical", self.client.get("/api/inspections/export.csv").text)
        self.assertEqual(self.client.get("/api/analytics").json()["critical"], 1)

        self.assertEqual(self.client.delete(f"/api/inspections/{iid}").status_code, 200)
        self.assertEqual(self.client.delete(f"/api/inspections/{iid}").status_code, 404)

    def test_batch_continues_after_a_bad_file(self):
        self.use_fake(defect_idx=0, sev_idx=0)
        files = [("files", ("ok1.png", _png(), "image/png")), ("files", ("bad.png", b"zzz", "image/png")),
                 ("files", ("ok2.png", _png(), "image/png"))]
        r = self.client.post("/api/predict/batch", files=files, data={"batch_name": "unit"})
        self.assertEqual(r.status_code, 200, r.text)
        j = r.json()
        self.assertEqual((j["total"], j["completed"], j["failed"], j["normal"]), (3, 2, 1, 2))


if __name__ == "__main__":
    unittest.main()
