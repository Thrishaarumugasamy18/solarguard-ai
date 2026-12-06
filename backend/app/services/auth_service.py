"""Users, sessions and the login / logout (attendance) log.

* Two roles: ``admin`` (can manage employees and read the attendance log) and ``employee``.
* Passwords are stored only as salted PBKDF2-SHA256 hashes. Session tokens are random and only their
  SHA-256 hash is stored, so a copy of the database cannot be used to sign in.
* Every successful sign-in opens an attendance row; sign-out, session expiry, deactivation or an admin
  "force sign-out" closes it and records *why* (``logout_reason``).
* Standard library only (sqlite3), same database file as the inspections.
"""
from __future__ import annotations

import hashlib
import hmac
import re
import secrets
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterator, Optional

ROLES = ("admin", "employee")
PBKDF2_ROUNDS = 240_000
MIN_PASSWORD_LEN = 8
MAX_FAILED = 5                      # failed attempts ...
LOCK_MINUTES = 15                   # ... within this window lock the username temporarily
USERNAME_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{2,31}$")

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    username      TEXT NOT NULL UNIQUE,
    full_name     TEXT NOT NULL,
    role          TEXT NOT NULL CHECK (role IN ('admin','employee')),
    password_hash TEXT NOT NULL,
    active        INTEGER NOT NULL DEFAULT 1,
    created_at    TEXT NOT NULL,
    last_login_at TEXT
);
CREATE TABLE IF NOT EXISTS sessions (
    token_hash    TEXT PRIMARY KEY,
    user_id       INTEGER NOT NULL REFERENCES users(id),
    attendance_id INTEGER NOT NULL,
    created_at    TEXT NOT NULL,
    expires_at    TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS attendance (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id       INTEGER NOT NULL REFERENCES users(id),
    username      TEXT NOT NULL,
    full_name     TEXT NOT NULL,
    login_at      TEXT NOT NULL,
    logout_at     TEXT,
    logout_reason TEXT,
    ip            TEXT,
    user_agent    TEXT
);
CREATE TABLE IF NOT EXISTS login_failures (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    username   TEXT NOT NULL,
    at         TEXT NOT NULL,
    ip         TEXT
);
CREATE INDEX IF NOT EXISTS idx_att_user ON attendance(user_id);
CREATE INDEX IF NOT EXISTS idx_att_login ON attendance(login_at);
CREATE INDEX IF NOT EXISTS idx_fail_user ON login_failures(username, at);
"""


class AuthError(Exception):
    """Raised with a user-safe message and a machine code."""

    def __init__(self, message: str, code: str = "auth_error", status: int = 400):
        super().__init__(message)
        self.message, self.code, self.status = message, code, status


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).isoformat(timespec="seconds")


def _parse(s: str) -> datetime:
    return datetime.fromisoformat(s)


def hash_password(password: str, salt: bytes | None = None) -> str:
    salt = salt or secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, PBKDF2_ROUNDS)
    return f"pbkdf2_sha256${PBKDF2_ROUNDS}${salt.hex()}${digest.hex()}"


def verify_password(password: str, stored: str) -> bool:
    try:
        algo, rounds, salt_hex, digest_hex = stored.split("$")
        if algo != "pbkdf2_sha256":
            return False
        digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), bytes.fromhex(salt_hex), int(rounds))
        return hmac.compare_digest(digest.hex(), digest_hex)
    except Exception:
        return False


def _token_hash(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def public_user(row: sqlite3.Row | dict) -> dict[str, Any]:
    d = dict(row)
    return {"id": d["id"], "username": d["username"], "full_name": d["full_name"], "role": d["role"],
            "active": bool(d["active"]), "created_at": d["created_at"], "last_login_at": d.get("last_login_at")}


def check_password_strength(password: str) -> None:
    if len(password) < MIN_PASSWORD_LEN:
        raise AuthError(f"Password must be at least {MIN_PASSWORD_LEN} characters.", "weak_password")
    if len(password) > 128:
        raise AuthError("Password is too long (max 128 characters).", "weak_password")


class AuthService:
    def __init__(self, db_path: Path, session_hours: int = 12):
        self.db_path = Path(db_path)
        self.session_hours = session_hours
        self._lock = threading.Lock()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._conn() as c:
            c.executescript(SCHEMA)

    @contextmanager
    def _conn(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path, timeout=15)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA foreign_keys=ON")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    # ------------------------------------------------------------ bootstrap
    def ensure_admin(self, username: str, password: str | None, full_name: str) -> tuple[bool, str | None]:
        """Create the first admin if no admin exists. Returns (created, generated_password_or_None).

        If no password is configured a random one is generated and returned so the caller can print it
        ONCE. There is never a built-in default password."""
        with self._lock, self._conn() as c:
            if c.execute("SELECT 1 FROM users WHERE role='admin' LIMIT 1").fetchone():
                return False, None
            generated = None
            if not password:
                generated = password = secrets.token_urlsafe(9)
            check_password_strength(password)
            c.execute("INSERT INTO users (username, full_name, role, password_hash, active, created_at) "
                      "VALUES (?,?,?,?,1,?)", (username, full_name, "admin", hash_password(password), _iso(_now())))
            return True, generated

    # ---------------------------------------------------------------- login
    def _recent_failures(self, c: sqlite3.Connection, username: str) -> int:
        since = _iso(_now() - timedelta(minutes=LOCK_MINUTES))
        return c.execute("SELECT COUNT(*) FROM login_failures WHERE username=? AND at>=?", (username, since)).fetchone()[0]

    def login(self, username: str, password: str, ip: str | None = None, user_agent: str | None = None) -> tuple[str, dict]:
        username = (username or "").strip().lower()
        with self._lock, self._conn() as c:
            if self._recent_failures(c, username) >= MAX_FAILED:
                raise AuthError(f"Too many failed attempts. Try again in {LOCK_MINUTES} minutes.", "locked", 429)
            row = c.execute("SELECT * FROM users WHERE username=?", (username,)).fetchone()
            # verify even for unknown users so response time does not reveal which usernames exist
            ok = verify_password(password or "", row["password_hash"] if row else hash_password("x"))
            if not row or not ok:
                # commit the failure row BEFORE raising (the context manager rolls back on exceptions)
                c.execute("INSERT INTO login_failures (username, at, ip) VALUES (?,?,?)", (username, _iso(_now()), ip))
                c.commit()
                raise AuthError("Incorrect username or password.", "invalid_credentials", 401)
            if not row["active"]:
                raise AuthError("This account has been deactivated. Contact the administrator.", "inactive", 403)
            now = _now()
            c.execute("DELETE FROM login_failures WHERE username=?", (username,))
            cur = c.execute("INSERT INTO attendance (user_id, username, full_name, login_at, ip, user_agent) VALUES (?,?,?,?,?,?)",
                            (row["id"], row["username"], row["full_name"], _iso(now), ip, (user_agent or "")[:200]))
            token = secrets.token_urlsafe(32)
            c.execute("INSERT INTO sessions (token_hash, user_id, attendance_id, created_at, expires_at) VALUES (?,?,?,?,?)",
                      (_token_hash(token), row["id"], cur.lastrowid, _iso(now), _iso(now + timedelta(hours=self.session_hours))))
            c.execute("UPDATE users SET last_login_at=? WHERE id=?", (_iso(now), row["id"]))
            return token, public_user(dict(row, last_login_at=_iso(now)))

    # --------------------------------------------------------------- session
    def _close(self, c: sqlite3.Connection, attendance_id: int, when: datetime, reason: str) -> None:
        c.execute("UPDATE attendance SET logout_at=?, logout_reason=? WHERE id=? AND logout_at IS NULL",
                  (_iso(when), reason, attendance_id))

    def authenticate(self, token: str | None) -> dict | None:
        """Return the public user for a valid session token, else None. Expired sessions are closed here."""
        if not token:
            return None
        with self._lock, self._conn() as c:
            s = c.execute("SELECT * FROM sessions WHERE token_hash=?", (_token_hash(token),)).fetchone()
            if not s:
                return None
            exp = _parse(s["expires_at"])
            if exp <= _now():
                self._close(c, s["attendance_id"], exp, "expired")      # record the time it actually lapsed
                c.execute("DELETE FROM sessions WHERE token_hash=?", (s["token_hash"],))
                return None
            u = c.execute("SELECT * FROM users WHERE id=?", (s["user_id"],)).fetchone()
            if not u or not u["active"]:
                return None
            return public_user(u)

    def logout(self, token: str | None, reason: str = "manual") -> bool:
        if not token:
            return False
        with self._lock, self._conn() as c:
            s = c.execute("SELECT * FROM sessions WHERE token_hash=?", (_token_hash(token),)).fetchone()
            if not s:
                return False
            self._close(c, s["attendance_id"], _now(), reason)
            c.execute("DELETE FROM sessions WHERE token_hash=?", (s["token_hash"],))
            return True

    def force_logout(self, user_id: int, reason: str = "admin") -> int:
        """Admin action: end every open session of a user. Returns how many were closed."""
        with self._lock, self._conn() as c:
            rows = c.execute("SELECT * FROM sessions WHERE user_id=?", (user_id,)).fetchall()
            for s in rows:
                self._close(c, s["attendance_id"], _now(), reason)
            c.execute("DELETE FROM sessions WHERE user_id=?", (user_id,))
            return len(rows)

    def close_stale(self) -> int:
        """Close attendance rows of sessions that expired while nobody was calling the API."""
        n = 0
        with self._lock, self._conn() as c:
            for s in c.execute("SELECT * FROM sessions WHERE expires_at<=?", (_iso(_now()),)).fetchall():
                self._close(c, s["attendance_id"], _parse(s["expires_at"]), "expired")
                c.execute("DELETE FROM sessions WHERE token_hash=?", (s["token_hash"],))
                n += 1
        return n

    # ------------------------------------------------------------ user admin
    def list_users(self) -> list[dict]:
        self.close_stale()
        with self._conn() as c:
            rows = c.execute("SELECT * FROM users ORDER BY role, full_name COLLATE NOCASE").fetchall()
            open_ids = {r["user_id"] for r in c.execute("SELECT DISTINCT user_id FROM sessions")}
        return [dict(public_user(r), signed_in=r["id"] in open_ids) for r in rows]

    def create_user(self, username: str, full_name: str, password: str, role: str = "employee") -> dict:
        username = (username or "").strip().lower()
        full_name = re.sub(r"[\x00-\x1f]", "", full_name or "").strip()[:80]
        if not USERNAME_RE.match(username):
            raise AuthError("Username must be 3-32 characters: lowercase letters, digits, '.', '_' or '-'.", "invalid_username")
        if not full_name:
            raise AuthError("Full name is required.", "invalid_name")
        if role not in ROLES:
            raise AuthError("Role must be 'admin' or 'employee'.", "invalid_role")
        check_password_strength(password)
        try:
            with self._lock, self._conn() as c:
                cur = c.execute("INSERT INTO users (username, full_name, role, password_hash, active, created_at) VALUES (?,?,?,?,1,?)",
                                (username, full_name, role, hash_password(password), _iso(_now())))
                return public_user(c.execute("SELECT * FROM users WHERE id=?", (cur.lastrowid,)).fetchone())
        except sqlite3.IntegrityError:
            raise AuthError(f"Username '{username}' is already taken.", "username_taken", 409)

    def _active_admins(self, c: sqlite3.Connection, excluding: int | None = None) -> int:
        q = "SELECT COUNT(*) FROM users WHERE role='admin' AND active=1"
        args: tuple = ()
        if excluding is not None:
            q += " AND id<>?"
            args = (excluding,)
        return c.execute(q, args).fetchone()[0]

    def update_user(self, user_id: int, *, full_name: Optional[str] = None, role: Optional[str] = None,
                    active: Optional[bool] = None, password: Optional[str] = None) -> dict:
        with self._lock, self._conn() as c:
            u = c.execute("SELECT * FROM users WHERE id=?", (user_id,)).fetchone()
            if not u:
                raise AuthError("User not found.", "not_found", 404)
            demoting = u["role"] == "admin" and (role == "employee" or active is False)
            if demoting and self._active_admins(c, excluding=user_id) == 0:
                raise AuthError("There must always be at least one active administrator.", "last_admin", 409)
            sets: dict[str, Any] = {}
            if full_name is not None:
                name = re.sub(r"[\x00-\x1f]", "", full_name).strip()[:80]
                if not name:
                    raise AuthError("Full name cannot be empty.", "invalid_name")
                sets["full_name"] = name
            if role is not None:
                if role not in ROLES:
                    raise AuthError("Role must be 'admin' or 'employee'.", "invalid_role")
                sets["role"] = role
            if active is not None:
                sets["active"] = 1 if active else 0
            if password is not None:
                check_password_strength(password)
                sets["password_hash"] = hash_password(password)
            if sets:
                c.execute(f"UPDATE users SET {', '.join(f'{k}=:{k}' for k in sets)} WHERE id=:id", dict(sets, id=user_id))
        # deactivation, role change or password reset must not leave old sessions alive
        if active is False or password is not None or (role is not None and role != u["role"]):
            self.force_logout(user_id, reason="account_changed")
        with self._conn() as c:
            return public_user(c.execute("SELECT * FROM users WHERE id=?", (user_id,)).fetchone())

    def change_own_password(self, user_id: int, current: str, new: str) -> None:
        with self._conn() as c:
            u = c.execute("SELECT * FROM users WHERE id=?", (user_id,)).fetchone()
        if not u or not verify_password(current, u["password_hash"]):
            raise AuthError("Current password is incorrect.", "invalid_credentials", 401)
        self.update_user(user_id, password=new)

    # ------------------------------------------------------------ attendance
    def attendance(self, *, user_id: int | None = None, date_from: str | None = None, date_to: str | None = None,
                   open_only: bool = False, limit: int = 200, offset: int = 0) -> tuple[list[dict], int]:
        self.close_stale()
        where, args = [], []
        if user_id is not None:
            where.append("user_id=?"); args.append(user_id)
        if date_from:
            where.append("login_at>=?"); args.append(date_from)
        if date_to:
            where.append("login_at<?"); args.append(date_to if "T" in date_to else date_to + "T23:59:59.999")
        if open_only:
            where.append("logout_at IS NULL")
        clause = (" WHERE " + " AND ".join(where)) if where else ""
        with self._conn() as c:
            total = c.execute(f"SELECT COUNT(*) FROM attendance{clause}", args).fetchone()[0]
            rows = c.execute(f"SELECT * FROM attendance{clause} ORDER BY login_at DESC LIMIT ? OFFSET ?",
                             [*args, limit, offset]).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            end = _parse(d["logout_at"]) if d["logout_at"] else _now()
            d["duration_minutes"] = max(0, int((end - _parse(d["login_at"])).total_seconds() // 60))
            d["open"] = d["logout_at"] is None
            out.append(d)
        return out, total

    def attendance_all(self, **kw) -> list[dict]:
        rows, _ = self.attendance(limit=100000, **kw)
        return rows
