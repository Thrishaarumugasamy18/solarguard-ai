"""Tests for sign-in, roles and the attendance (login/logout) log.

The service tests need only the standard library. The HTTP tests need FastAPI and are skipped without it.
"""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("DATA_DIR", tempfile.mkdtemp(prefix="solarguard_auth_"))

from app.services.auth_service import AuthError, AuthService, hash_password, verify_password  # noqa: E402

try:
    from fastapi.testclient import TestClient
    HAVE_FASTAPI = True
except Exception:  # pragma: no cover
    HAVE_FASTAPI = False


def make() -> AuthService:
    svc = AuthService(Path(tempfile.mkdtemp(prefix="sg_auth_")) / "t.db", session_hours=1)
    svc.ensure_admin("boss", "bosspass123", "The Boss")
    return svc


class ServiceTests(unittest.TestCase):
    def test_password_hash_roundtrip(self):
        h = hash_password("correct horse")
        self.assertTrue(verify_password("correct horse", h))
        self.assertFalse(verify_password("wrong", h))
        self.assertNotIn("correct horse", h)
        self.assertNotEqual(h, hash_password("correct horse"))           # random salt

    def test_admin_bootstrap_is_idempotent_and_generates_password(self):
        svc = AuthService(Path(tempfile.mkdtemp()) / "a.db")
        created, gen = svc.ensure_admin("owner", None, "Owner")
        self.assertTrue(created); self.assertTrue(gen and len(gen) >= 8)
        self.assertEqual(svc.ensure_admin("other", "x" * 10, "Other"), (False, None))
        svc.login("owner", gen)                                           # generated password works

    def test_login_logout_writes_attendance(self):
        svc = make()
        svc.create_user("asha", "Asha K", "asha-pass-1")
        token, user = svc.login("ASHA", "asha-pass-1", "10.0.0.5", "pytest")   # username is case-insensitive
        self.assertEqual(user["role"], "employee")
        self.assertEqual(svc.authenticate(token)["username"], "asha")
        rows, total = svc.attendance()
        self.assertEqual(total, 1); self.assertTrue(rows[0]["open"]); self.assertEqual(rows[0]["ip"], "10.0.0.5")
        self.assertTrue(svc.logout(token))
        rows, _ = svc.attendance()
        self.assertFalse(rows[0]["open"]); self.assertEqual(rows[0]["logout_reason"], "manual")
        self.assertIsNone(svc.authenticate(token))                        # token dead after logout
        self.assertFalse(svc.logout(token))

    def test_bad_credentials_and_lockout(self):
        svc = make()
        with self.assertRaises(AuthError) as e: svc.login("nobody", "whatever1")
        self.assertEqual(e.exception.code, "invalid_credentials")
        for _ in range(5):
            with self.assertRaises(AuthError): svc.login("boss", "bad-password")
        with self.assertRaises(AuthError) as e: svc.login("boss", "bosspass123")   # locked even with the right password
        self.assertEqual(e.exception.code, "locked")

    def test_deactivate_closes_session_and_blocks_login(self):
        svc = make()
        u = svc.create_user("ravi", "Ravi S", "ravi-pass-1")
        token, _ = svc.login("ravi", "ravi-pass-1")
        svc.update_user(u["id"], active=False)
        self.assertIsNone(svc.authenticate(token))
        self.assertEqual(svc.attendance()[0][0]["logout_reason"], "account_changed")
        with self.assertRaises(AuthError) as e: svc.login("ravi", "ravi-pass-1")
        self.assertEqual(e.exception.code, "inactive")

    def test_force_logout_and_password_reset(self):
        svc = make()
        u = svc.create_user("mala", "Mala D", "mala-pass-1")
        t1, _ = svc.login("mala", "mala-pass-1"); t2, _ = svc.login("mala", "mala-pass-1")
        self.assertEqual(svc.force_logout(u["id"]), 2)
        self.assertTrue(all(not r["open"] for r in svc.attendance()[0]))
        self.assertTrue(all(r["logout_reason"] == "admin" for r in svc.attendance()[0]))
        svc.update_user(u["id"], password="brand-new-pass")
        with self.assertRaises(AuthError): svc.login("mala", "mala-pass-1")
        svc.login("mala", "brand-new-pass")

    def test_expired_session_is_closed_at_expiry_time(self):
        svc = make()
        svc.create_user("tim", "Tim", "tim-pass-123")
        token, _ = svc.login("tim", "tim-pass-123")
        past = (datetime.now(timezone.utc) - timedelta(minutes=5)).isoformat(timespec="seconds")
        with svc._conn() as c: c.execute("UPDATE sessions SET expires_at=?", (past,))
        self.assertIsNone(svc.authenticate(token))
        row = svc.attendance()[0][0]
        self.assertEqual(row["logout_reason"], "expired"); self.assertEqual(row["logout_at"], past)

    def test_cannot_remove_last_admin_and_validation(self):
        svc = make()
        admin = [u for u in svc.list_users() if u["role"] == "admin"][0]
        with self.assertRaises(AuthError) as e: svc.update_user(admin["id"], active=False)
        self.assertEqual(e.exception.code, "last_admin")
        with self.assertRaises(AuthError) as e: svc.update_user(admin["id"], role="employee")
        self.assertEqual(e.exception.code, "last_admin")
        for bad in ("ab", "Has Space", "-lead", "x" * 40):
            with self.assertRaises(AuthError): svc.create_user(bad, "N", "longenough1")
        with self.assertRaises(AuthError): svc.create_user("okuser", "N", "short")
        svc.create_user("okuser", "N", "longenough1")
        with self.assertRaises(AuthError) as e: svc.create_user("okuser", "N", "longenough1")
        self.assertEqual(e.exception.code, "username_taken")

    def test_attendance_filters_and_token_not_stored_plain(self):
        svc = make()
        a = svc.create_user("aa1", "A", "aaaaaaaa1"); svc.create_user("bb1", "B", "bbbbbbbb1")
        ta, _ = svc.login("aa1", "aaaaaaaa1"); svc.login("bb1", "bbbbbbbb1")
        self.assertEqual(svc.attendance(user_id=a["id"])[1], 1)
        self.assertEqual(svc.attendance(open_only=True)[1], 2)
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        self.assertEqual(svc.attendance(date_from=today, date_to=today)[1], 2)
        self.assertEqual(svc.attendance(date_to="2000-01-01")[1], 0)
        with svc._conn() as c:
            self.assertEqual(c.execute("SELECT COUNT(*) FROM sessions WHERE token_hash=?", (ta,)).fetchone()[0], 0)


@unittest.skipUnless(HAVE_FASTAPI, "FastAPI is not installed")
class HttpTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from app.config import settings
        from app.main import app
        from app.state import auth
        cls.settings, cls.auth = settings, auth
        object.__setattr__(settings, "auth_required", True)
        auth.ensure_admin("httpboss", "httpboss-pass", "HTTP Boss")
        cls.client = TestClient(app)

    @classmethod
    def tearDownClass(cls):
        object.__setattr__(cls.settings, "auth_required", False)

    def login(self, u, p):
        c = TestClient(self.client.app)
        return c, c.post("/api/auth/login", json={"username": u, "password": p})

    def test_inspections_require_login_but_status_is_public(self):
        c = TestClient(self.client.app)
        self.assertEqual(c.get("/api/inspections").status_code, 401)
        self.assertEqual(c.get("/api/health").status_code, 200)

    def test_employee_cannot_use_admin_endpoints_admin_can(self):
        admin, r = self.login("httpboss", "httpboss-pass"); self.assertEqual(r.status_code, 200)
        self.assertEqual(admin.post("/api/admin/users", json={"username": "emp1", "full_name": "Emp One", "password": "emp-pass-1"}).status_code, 201)
        emp, r = self.login("emp1", "emp-pass-1"); self.assertEqual(r.status_code, 200)
        self.assertEqual(emp.get("/api/admin/users").status_code, 403)
        self.assertEqual(emp.get("/api/admin/attendance").status_code, 403)
        self.assertEqual(emp.delete("/api/inspections?confirm=true").status_code, 403)
        self.assertEqual(emp.get("/api/inspections").status_code, 200)
        emp.post("/api/auth/logout")
        self.assertEqual(emp.get("/api/inspections").status_code, 401)
        rows = admin.get("/api/admin/attendance").json()["items"]
        self.assertTrue(any(x["username"] == "emp1" and x["logout_reason"] == "manual" for x in rows))
        self.assertIn("emp1", admin.get("/api/admin/attendance/export.csv").text)

    def test_admin_cannot_demote_self(self):
        admin, _ = self.login("httpboss", "httpboss-pass")
        me = admin.get("/api/auth/me").json()["user"]
        self.assertEqual(admin.patch(f"/api/admin/users/{me['id']}", json={"active": False}).status_code, 409)


if __name__ == "__main__":
    unittest.main()
