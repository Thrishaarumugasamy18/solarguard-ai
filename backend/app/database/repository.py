"""SQLite persistence for saved inspections.

Uses the standard-library ``sqlite3`` module behind a small repository class, so the rest of the
application never touches SQL. To move to PostgreSQL later, re-implement ``InspectionRepository``
(same method names) with SQLAlchemy/psycopg - no other module needs to change.
"""
from __future__ import annotations

import json
import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

SCHEMA = """
CREATE TABLE IF NOT EXISTS inspections (
    id                  TEXT PRIMARY KEY,
    created_at          TEXT NOT NULL,
    updated_at          TEXT NOT NULL,
    filename            TEXT NOT NULL,
    batch_id            TEXT,
    batch_name          TEXT,
    model_name          TEXT,
    predicted_class     TEXT,
    confidence          REAL,
    defect_available    INTEGER NOT NULL DEFAULT 0,
    defect_class        TEXT,
    defect_confidence   REAL,
    defect_probs        TEXT,
    severity_available  INTEGER NOT NULL DEFAULT 0,
    severity_class      TEXT,
    severity_confidence REAL,
    severity_probs      TEXT,
    severity_dataset_label TEXT,
    severity_source     TEXT,
    severity_note       TEXT,
    tier                TEXT NOT NULL,
    priority            TEXT,
    recommendation      TEXT,
    explanation         TEXT,
    gradcam_available   INTEGER NOT NULL DEFAULT 0,
    gradcam_method      TEXT,
    warnings            TEXT,
    review_status       TEXT NOT NULL DEFAULT 'unreviewed',
    maintenance_status  TEXT NOT NULL DEFAULT 'pending',
    planned_date        TEXT,
    notes               TEXT,
    maintenance_notes   TEXT,
    original_file       TEXT,
    display_file        TEXT,
    heatmap_file        TEXT,
    overlay_file        TEXT
);
CREATE INDEX IF NOT EXISTS idx_insp_created ON inspections(created_at);
CREATE INDEX IF NOT EXISTS idx_insp_tier ON inspections(tier);
CREATE INDEX IF NOT EXISTS idx_insp_batch ON inspections(batch_id);
"""

JSON_COLUMNS = {"defect_probs", "severity_probs", "warnings"}
BOOL_COLUMNS = {"defect_available", "severity_available", "gradcam_available"}
UPDATABLE = {"review_status", "maintenance_status", "planned_date", "notes", "maintenance_notes"}
SORT_COLUMNS = {
    "created_at": "created_at",
    "filename": "filename COLLATE NOCASE",
    "confidence": "confidence",
    "predicted_class": "predicted_class COLLATE NOCASE",
    "tier": ("CASE tier WHEN 'critical' THEN 0 WHEN 'moderate' THEN 1 WHEN 'mild' THEN 2 "
             "WHEN 'unrated' THEN 3 ELSE 4 END"),
    "maintenance_status": "maintenance_status",
    "review_status": "review_status",
}


class InspectionRepository:
    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        self._lock = threading.Lock()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._conn() as c:
            c.executescript(SCHEMA)
            cols = {r["name"] for r in c.execute("PRAGMA table_info(inspections)")}
            if "severity_note" not in cols:  # databases created by an earlier version
                c.execute("ALTER TABLE inspections ADD COLUMN severity_note TEXT")
            if "severity_source" not in cols:
                c.execute("ALTER TABLE inspections ADD COLUMN severity_source TEXT")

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

    # -------------------------------------------------------------- conversion
    @staticmethod
    def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
        d = dict(row)
        for k in JSON_COLUMNS:
            d[k] = json.loads(d[k]) if d.get(k) else ([] if k != "warnings" else [])
        for k in BOOL_COLUMNS:
            d[k] = bool(d.get(k))
        return d

    # ------------------------------------------------------------------- CRUD
    def insert(self, rec: dict[str, Any]) -> None:
        data = dict(rec)
        for k in JSON_COLUMNS:
            if k in data:
                data[k] = json.dumps(data[k])
        for k in BOOL_COLUMNS:
            if k in data:
                data[k] = 1 if data[k] else 0
        cols = ", ".join(data)
        marks = ", ".join(f":{k}" for k in data)
        with self._lock, self._conn() as c:
            c.execute(f"INSERT INTO inspections ({cols}) VALUES ({marks})", data)

    def exists(self, inspection_id: str) -> bool:
        with self._conn() as c:
            return c.execute("SELECT 1 FROM inspections WHERE id = ?", (inspection_id,)).fetchone() is not None

    def get(self, inspection_id: str) -> dict[str, Any] | None:
        with self._conn() as c:
            row = c.execute("SELECT * FROM inspections WHERE id = ?", (inspection_id,)).fetchone()
        return self._row_to_dict(row) if row else None

    def update(self, inspection_id: str, fields: dict[str, Any], now_iso: str) -> dict[str, Any] | None:
        clean = {k: v for k, v in fields.items() if k in UPDATABLE}
        if clean:
            sets = ", ".join(f"{k} = :{k}" for k in clean)
            clean.update(id=inspection_id, updated_at=now_iso)
            with self._lock, self._conn() as c:
                c.execute(f"UPDATE inspections SET {sets}, updated_at = :updated_at WHERE id = :id", clean)
        return self.get(inspection_id)

    def delete(self, inspection_id: str) -> dict[str, Any] | None:
        rec = self.get(inspection_id)
        if rec:
            with self._lock, self._conn() as c:
                c.execute("DELETE FROM inspections WHERE id = ?", (inspection_id,))
        return rec

    def delete_all(self) -> list[dict[str, Any]]:
        rows = self.list_all()
        with self._lock, self._conn() as c:
            c.execute("DELETE FROM inspections")
        return rows

    # ---------------------------------------------------------------- queries
    @staticmethod
    def _where(f: dict[str, Any]) -> tuple[str, list[Any]]:
        clauses: list[str] = []
        args: list[Any] = []
        if f.get("q"):
            like = f"%{str(f['q']).strip()}%"
            clauses.append("(id LIKE ? OR filename LIKE ? OR notes LIKE ? OR maintenance_notes LIKE ?)")
            args += [like, like, like, like]
        for col in ("predicted_class", "tier", "review_status", "maintenance_status"):
            if f.get(col):
                clauses.append(f"{col} = ?")
                args.append(f[col])
        if f.get("batch_id"):
            if f["batch_id"] == "none":
                clauses.append("batch_id IS NULL")
            else:
                clauses.append("batch_id = ?")
                args.append(f["batch_id"])
        if f.get("date_from"):
            clauses.append("substr(created_at, 1, 10) >= ?")
            args.append(f["date_from"])
        if f.get("date_to"):
            clauses.append("substr(created_at, 1, 10) <= ?")
            args.append(f["date_to"])
        return (" WHERE " + " AND ".join(clauses)) if clauses else "", args

    def list(self, filters: dict[str, Any], sort: str = "created_at", order: str = "desc",
             limit: int = 50, offset: int = 0) -> tuple[list[dict[str, Any]], int]:
        where, args = self._where(filters)
        sort_sql = SORT_COLUMNS.get(sort, SORT_COLUMNS["created_at"])
        direction = "ASC" if str(order).lower() == "asc" else "DESC"
        with self._conn() as c:
            total = c.execute(f"SELECT COUNT(*) FROM inspections{where}", args).fetchone()[0]
            rows = c.execute(
                f"SELECT * FROM inspections{where} ORDER BY {sort_sql} {direction}, created_at DESC "
                f"LIMIT ? OFFSET ?", [*args, limit, offset]).fetchall()
        return [self._row_to_dict(r) for r in rows], total

    def list_all(self, filters: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        where, args = self._where(filters or {})
        with self._conn() as c:
            rows = c.execute(f"SELECT * FROM inspections{where} ORDER BY created_at DESC", args).fetchall()
        return [self._row_to_dict(r) for r in rows]

    def batches(self) -> list[dict[str, Any]]:
        with self._conn() as c:
            rows = c.execute(
                "SELECT batch_id, MAX(batch_name) AS batch_name, COUNT(*) AS n, MIN(created_at) AS first_at "
                "FROM inspections WHERE batch_id IS NOT NULL GROUP BY batch_id ORDER BY first_at DESC").fetchall()
        return [{"id": r["batch_id"], "name": r["batch_name"] or r["batch_id"], "count": r["n"],
                 "first_at": r["first_at"]} for r in rows]

    def count(self) -> int:
        with self._conn() as c:
            return c.execute("SELECT COUNT(*) FROM inspections").fetchone()[0]
