"""Process-wide singletons (model loaded once, repository, cache)."""
from __future__ import annotations

from .config import settings
from .database.repository import InspectionRepository
from .services.analysis_cache import AnalysisCache
from .services.auth_service import AuthService
from .services.inspection_service import InspectionService
from .services.model_service import model_service

settings.data_dir.mkdir(parents=True, exist_ok=True)
settings.images_dir.mkdir(parents=True, exist_ok=True)

repo = InspectionRepository(settings.db_path)
cache = AnalysisCache(settings.analysis_cache_size)
service = InspectionService(model_service, repo, cache)

auth = AuthService(settings.db_path, session_hours=settings.session_hours)
