"""Request bodies (response shapes are plain dicts documented in README)."""
from __future__ import annotations

import re
from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator

ReviewStatus = Literal["unreviewed", "reviewed"]
MaintenanceStatus = Literal["not_required", "pending", "under_maintenance", "resolved"]


class InspectionUpdate(BaseModel):
    review_status: Optional[ReviewStatus] = None
    maintenance_status: Optional[MaintenanceStatus] = None
    planned_date: Optional[str] = Field(default=None, description="YYYY-MM-DD, or empty string to clear")
    notes: Optional[str] = Field(default=None, max_length=5000)
    maintenance_notes: Optional[str] = Field(default=None, max_length=5000)

    @field_validator("planned_date")
    @classmethod
    def _date(cls, v: Optional[str]) -> Optional[str]:
        if v in (None, ""):
            return v
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", v):
            raise ValueError("planned_date must be YYYY-MM-DD")
        from datetime import date
        date.fromisoformat(v)
        return v


class SaveRequest(BaseModel):
    store_images: bool = True
    notes: Optional[str] = Field(default=None, max_length=5000)
