"""Application settings, read from environment variables / the project .env file."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

# backend/app/config.py -> project root is three levels up
PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")


def _resolve(value: str | None, default: Path) -> Path:
    """Resolve a path from the environment; relative paths are relative to the project root."""
    if not value:
        return default
    p = Path(value).expanduser()
    return p if p.is_absolute() else (PROJECT_ROOT / p).resolve()


@dataclass(frozen=True)
class Settings:
    app_name: str
    app_subtitle: str
    project_title: str
    version: str
    model_config_path: Path
    data_dir: Path
    db_path: Path
    images_dir: Path
    cors_origins: list[str]
    max_upload_mb: int
    max_batch_files: int
    analysis_cache_size: int
    auth_required: bool
    session_hours: int
    admin_username: str
    admin_password: str | None
    admin_name: str
    cookie_secure: bool

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024


def load_settings() -> Settings:
    data_dir = _resolve(os.getenv("DATA_DIR"), PROJECT_ROOT / "data")
    origins = os.getenv(
        "CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173"
    )
    return Settings(
        app_name="SolarGuard AI",
        app_subtitle="Intelligent Solar Cell Inspection & Maintenance",
        project_title=(
            "XAI-Guided Multi-Task Deep Learning Framework for "
            "Solar Cell Defect Classification and Severity Estimation"
        ),
        version="1.0.0",
        model_config_path=_resolve(
            os.getenv("MODEL_CONFIG_PATH"), PROJECT_ROOT / "model" / "model_config.json"
        ),
        data_dir=data_dir,
        db_path=_resolve(os.getenv("DATABASE_PATH"), data_dir / "solarguard.db"),
        images_dir=data_dir / "images",
        cors_origins=[o.strip() for o in origins.split(",") if o.strip()],
        max_upload_mb=int(os.getenv("MAX_UPLOAD_MB", "10")),
        max_batch_files=int(os.getenv("MAX_BATCH_FILES", "100")),
        analysis_cache_size=int(os.getenv("ANALYSIS_CACHE_SIZE", "64")),
        auth_required=os.getenv("AUTH_REQUIRED", "true").strip().lower() not in ("0", "false", "no"),
        session_hours=max(1, int(os.getenv("SESSION_HOURS", "12"))),
        admin_username=(os.getenv("ADMIN_USERNAME") or "admin").strip().lower(),
        admin_password=os.getenv("ADMIN_PASSWORD") or None,
        admin_name=os.getenv("ADMIN_NAME") or "Administrator",
        cookie_secure=os.getenv("COOKIE_SECURE", "false").strip().lower() in ("1", "true", "yes"),
    )


settings = load_settings()
