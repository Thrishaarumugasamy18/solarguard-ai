"""Orchestrates analysis (validate -> infer -> recommend) and persistence of saved inspections."""
from __future__ import annotations

import io
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from ..config import settings
from ..database.repository import InspectionRepository
from ..utils.images import (ImageValidationError, data_url, make_display_image, png_bytes, validate_upload)
from . import recommendations as rec
from .analysis_cache import AnalysisCache, CachedAnalysis
from .model_service import InferenceError, ModelNotReadyError, ModelService, InferenceOutput


def now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def new_id(prefix: str = "INS") -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d")
    return f"{prefix}-{stamp}-{uuid.uuid4().hex[:6].upper()}"


def _head_dict(h) -> dict[str, Any] | None:
    if h is None:
        return None
    return {"class_name": h.class_name, "confidence": h.confidence, "probabilities": h.probabilities,
            "tier": h.tier, "is_normal": h.is_normal, "dataset_label": h.dataset_label, "source": h.source}


class InspectionService:
    def __init__(self, model: ModelService, repo: InspectionRepository, cache: AnalysisCache):
        self.model = model
        self.repo = repo
        self.cache = cache

    # ---------------------------------------------------------------- analyse
    def analyze(self, filename: str, data: bytes, batch_id: str | None = None,
                batch_name: str | None = None) -> dict[str, Any]:
        """Validate and analyse one image. Raises ImageValidationError / ModelNotReadyError / InferenceError."""
        img = validate_upload(filename, data, settings.max_upload_bytes)
        if not self.model.ready:
            raise ModelNotReadyError(self.model.message)

        display = make_display_image(img)
        out: InferenceOutput = self.model.infer(img, np.asarray(display))
        defect, severity = out.heads.get("defect"), out.heads.get("severity")
        tier, warnings = rec.derive_tier(defect, severity)
        info = rec.TIER_INFO[tier]
        cam = out.gradcam

        primary = defect or severity
        inspection_id = new_id()
        result: dict[str, Any] = {
            "id": inspection_id,
            "created_at": now_iso(),
            "filename": Path(filename).name,
            "batch_id": batch_id,
            "batch_name": batch_name,
            "status": "completed",
            "model_name": out.model_name,
            "predicted_class": primary.class_name if primary else None,
            "confidence": primary.confidence if primary else None,
            "defect": {"available": defect is not None, **(_head_dict(defect) or {}),
                       "message": None if defect else rec.DEFECT_UNAVAILABLE},
            "severity": {"available": severity is not None, **(_head_dict(severity) or {}),
                         "message": None if severity else (out.severity_note or rec.SEVERITY_UNAVAILABLE)},
            "tier": tier,
            "tier_label": info["label"],
            "priority": info["priority"],
            "recommendation": info["action"],
            "headline": info["headline"],
            "explanation": rec.engineer_explanation(defect, severity, tier, cam.available, out.severity_note),
            "gradcam": {"available": cam.available, "reason": cam.reason, "method": cam.method,
                        "target_head": cam.target_head, "target_layer": cam.target_layer,
                        "description": rec.GRADCAM_EXPLANATION if cam.available else None},
            "warnings": warnings + out.warnings,
            "review_status": "unreviewed",
            "maintenance_status": rec.default_maintenance_status(tier),
            "planned_date": None,
            "notes": None,
            "maintenance_notes": None,
            "disclaimer": rec.DISCLAIMER,
            "saved": False,
        }

        display_png = png_bytes(display)
        heat_png = png_bytes(Image.fromarray(cam.heatmap_rgb)) if cam.available and cam.heatmap_rgb is not None else None
        over_png = png_bytes(Image.fromarray(cam.overlay_rgb)) if cam.available and cam.overlay_rgb is not None else None
        self.cache.put(inspection_id, CachedAnalysis(
            result=result, original_bytes=data, original_ext=Path(filename).suffix.lower(),
            display_png=display_png, heatmap_png=heat_png, overlay_png=over_png))

        response = dict(result)
        response["images"] = {
            "original": data_url(display_png),
            "heatmap": data_url(heat_png) if heat_png else None,
            "overlay": data_url(over_png) if over_png else None,
        }
        return response

    # ------------------------------------------------------------------- save
    def save(self, inspection_id: str, store_images: bool = True, notes: str | None = None) -> dict[str, Any]:
        if self.repo.exists(inspection_id):
            return self.get_detail(inspection_id)  # idempotent
        cached = self.cache.get(inspection_id)
        if cached is None:
            raise KeyError("This analysis is no longer available. Please analyse the image again.")
        r = cached.result
        original = display = heat = over = None
        if store_images:
            folder = settings.images_dir / inspection_id
            folder.mkdir(parents=True, exist_ok=True)
            (folder / f"original{cached.original_ext}").write_bytes(cached.original_bytes)
            (folder / "display.png").write_bytes(cached.display_png)
            original, display = f"{inspection_id}/original{cached.original_ext}", f"{inspection_id}/display.png"
            if cached.heatmap_png:
                (folder / "heatmap.png").write_bytes(cached.heatmap_png)
                heat = f"{inspection_id}/heatmap.png"
            if cached.overlay_png:
                (folder / "overlay.png").write_bytes(cached.overlay_png)
                over = f"{inspection_id}/overlay.png"

        d, s = r["defect"], r["severity"]
        record = {
            "id": inspection_id, "created_at": r["created_at"], "updated_at": now_iso(),
            "filename": r["filename"], "batch_id": r.get("batch_id"), "batch_name": r.get("batch_name"),
            "model_name": r["model_name"], "predicted_class": r["predicted_class"], "confidence": r["confidence"],
            "defect_available": d["available"], "defect_class": d.get("class_name"),
            "defect_confidence": d.get("confidence"), "defect_probs": d.get("probabilities") or [],
            "severity_available": s["available"], "severity_class": s.get("class_name"),
            "severity_confidence": s.get("confidence"), "severity_probs": s.get("probabilities") or [],
            "severity_dataset_label": s.get("dataset_label"),
            "severity_source": s.get("source"),
            "severity_note": None if s["available"] else s.get("message"),
            "tier": r["tier"], "priority": r["priority"], "recommendation": r["recommendation"],
            "explanation": r["explanation"], "gradcam_available": r["gradcam"]["available"],
            "gradcam_method": r["gradcam"].get("method"), "warnings": r["warnings"],
            "review_status": "unreviewed", "maintenance_status": r["maintenance_status"],
            "planned_date": None, "notes": notes, "maintenance_notes": None,
            "original_file": original, "display_file": display, "heatmap_file": heat, "overlay_file": over,
        }
        self.repo.insert(record)
        self.cache.discard(inspection_id)
        return self.get_detail(inspection_id)

    # ----------------------------------------------------------------- detail
    def get_detail(self, inspection_id: str) -> dict[str, Any]:
        row = self.repo.get(inspection_id)
        if row is None:
            raise KeyError(inspection_id)
        return self.to_api(row)

    @staticmethod
    def to_api(row: dict[str, Any]) -> dict[str, Any]:
        """Shape a database row like an analysis result so the UI uses one type for both."""
        info = rec.TIER_INFO.get(row["tier"], rec.TIER_INFO["unrated"])
        has_images = bool(row.get("display_file"))
        base = f"/api/inspections/{row['id']}/image"
        return {
            "id": row["id"], "created_at": row["created_at"], "updated_at": row["updated_at"],
            "filename": row["filename"], "batch_id": row["batch_id"], "batch_name": row["batch_name"],
            "status": "completed", "model_name": row["model_name"],
            "predicted_class": row["predicted_class"], "confidence": row["confidence"],
            "defect": {"available": row["defect_available"], "class_name": row["defect_class"],
                       "confidence": row["defect_confidence"], "probabilities": row["defect_probs"],
                       "message": None if row["defect_available"] else rec.DEFECT_UNAVAILABLE},
            "severity": {"available": row["severity_available"], "class_name": row["severity_class"],
                         "confidence": row["severity_confidence"], "probabilities": row["severity_probs"],
                         "dataset_label": row["severity_dataset_label"],
                         "source": row.get("severity_source"),
                         "message": None if row["severity_available"] else (row.get("severity_note") or rec.SEVERITY_UNAVAILABLE)},
            "tier": row["tier"], "tier_label": info["label"], "priority": row["priority"] or info["priority"],
            "recommendation": row["recommendation"], "headline": info["headline"],
            "explanation": row["explanation"],
            "gradcam": {"available": row["gradcam_available"], "method": row["gradcam_method"],
                        "reason": None if row["gradcam_available"] else "No Grad-CAM was generated for this inspection.",
                        "description": rec.GRADCAM_EXPLANATION if row["gradcam_available"] else None},
            "warnings": row["warnings"],
            "review_status": row["review_status"], "maintenance_status": row["maintenance_status"],
            "planned_date": row["planned_date"], "notes": row["notes"],
            "maintenance_notes": row["maintenance_notes"],
            "disclaimer": rec.DISCLAIMER, "saved": True,
            "images": {
                "original": f"{base}/display" if has_images else None,
                "heatmap": f"{base}/heatmap" if row.get("heatmap_file") else None,
                "overlay": f"{base}/overlay" if row.get("overlay_file") else None,
            },
            "images_stored": has_images,
        }

    # ----------------------------------------------------------------- images
    def image_path(self, inspection_id: str, kind: str) -> Path | None:
        row = self.repo.get(inspection_id)
        if not row:
            return None
        column = {"original": "original_file", "display": "display_file",
                  "heatmap": "heatmap_file", "overlay": "overlay_file"}.get(kind)
        rel = row.get(column) if column else None
        if not rel:
            return None
        path = (settings.images_dir / rel).resolve()
        if settings.images_dir.resolve() not in path.parents or not path.is_file():
            return None
        return path

    def _remove_images(self, inspection_id: str) -> None:
        import shutil
        folder = (settings.images_dir / inspection_id).resolve()
        if settings.images_dir.resolve() in folder.parents and folder.is_dir():
            shutil.rmtree(folder, ignore_errors=True)

    def delete(self, inspection_id: str) -> bool:
        removed = self.repo.delete(inspection_id)
        if removed:
            self._remove_images(inspection_id)
        return removed is not None

    def delete_all(self) -> int:
        rows = self.repo.delete_all()
        for r in rows:
            self._remove_images(r["id"])
        return len(rows)

    def clear_images_only(self) -> int:
        """Remove stored image files but keep the records (privacy control in Settings)."""
        n = 0
        for r in self.repo.list_all():
            if r.get("display_file"):
                self._remove_images(r["id"])
                with self.repo._lock, self.repo._conn() as c:
                    c.execute("UPDATE inspections SET original_file=NULL, display_file=NULL, "
                              "heatmap_file=NULL, overlay_file=NULL WHERE id=?", (r["id"],))
                n += 1
        return n
