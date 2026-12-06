"""REST API. All routes are mounted under /api (see app/main.py)."""
from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response

from ..config import settings
from ..schemas.inspection import InspectionUpdate, SaveRequest
from ..services import analytics_service, report_service
from ..services.inspection_service import now_iso
from ..services.model_service import InferenceError, ModelNotReadyError, model_service
from ..state import repo, service
from ..utils.images import ImageValidationError
from .deps import require_admin, require_user

# Everything on `router` needs a signed-in user. `public` holds the few status endpoints the login page needs.
router = APIRouter(prefix="/api", dependencies=[Depends(require_user)])
public = APIRouter(prefix="/api")

STATUS_FOR_CODE = {"unsupported_type": 415, "file_too_large": 413}


def _err(status: int, code: str, message: str) -> JSONResponse:
    return JSONResponse(status_code=status, content={"error": {"code": code, "message": message}})


async def _read_limited(file: UploadFile) -> bytes:
    """Read an upload but stop early if it exceeds the configured limit."""
    limit = settings.max_upload_bytes
    chunks, size = [], 0
    while True:
        chunk = await file.read(1024 * 1024)
        if not chunk:
            break
        size += len(chunk)
        if size > limit:
            raise ImageValidationError(
                f"The file is larger than the {settings.max_upload_mb} MB limit.", "file_too_large")
        chunks.append(chunk)
    return b"".join(chunks)


def _clean_name(value: Optional[str], max_len: int = 80) -> Optional[str]:
    if not value:
        return None
    return re.sub(r"[\x00-\x1f]", "", value).strip()[:max_len] or None


async def _analyze_one(file: UploadFile, batch_id: Optional[str], batch_name: Optional[str],
                       save: bool, store_images: bool) -> dict:
    data = await _read_limited(file)
    result = service.analyze(file.filename or "upload", data, batch_id=batch_id, batch_name=batch_name)
    if save:
        saved = service.save(result["id"], store_images=store_images)
        # keep the inline images from the analysis so the UI need not refetch them
        saved["images"] = result["images"] if not store_images else saved["images"]
        return saved
    return result


def _handle(exc: Exception) -> JSONResponse:
    if isinstance(exc, ImageValidationError):
        return _err(STATUS_FOR_CODE.get(exc.code, 400), exc.code, exc.message)
    if isinstance(exc, ModelNotReadyError):
        return _err(503, "model_not_ready", str(exc))
    if isinstance(exc, InferenceError):
        return _err(500, "inference_failed", str(exc))
    raise exc


# ----------------------------------------------------------------------- status
@public.get("/health")
def health():
    return {"status": "ok", "app": settings.app_name, "version": settings.version,
            "time": now_iso(), "model_ready": model_service.ready, "model_state": model_service.state,
            "inspections_saved": repo.count()}


@public.get("/model-status")
def model_status():
    return model_service.status()


@router.post("/model/reload", dependencies=[Depends(require_admin)])
def model_reload():
    model_service.load()
    return model_service.status()


@public.get("/config")
def public_config():
    return {"app_name": settings.app_name, "subtitle": settings.app_subtitle,
            "project_title": settings.project_title, "max_upload_mb": settings.max_upload_mb,
            "max_batch_files": settings.max_batch_files, "allowed_types": ["JPG", "JPEG", "PNG"],
            "storage": {"database": str(settings.db_path), "images": str(settings.images_dir)}}


# ---------------------------------------------------------------------- predict
@router.post("/predict")
async def predict(
    file: UploadFile = File(...),
    save: bool = Form(False),
    store_images: bool = Form(True),
    batch_id: Optional[str] = Form(None),
    batch_name: Optional[str] = Form(None),
):
    try:
        return await _analyze_one(file, _clean_name(batch_id, 40), _clean_name(batch_name), save, store_images)
    except Exception as exc:
        return _handle(exc)


@router.post("/predict/batch")
async def predict_batch(
    files: list[UploadFile] = File(...),
    batch_name: Optional[str] = Form(None),
    save: bool = Form(True),
    store_images: bool = Form(True),
):
    if len(files) > settings.max_batch_files:
        return _err(400, "too_many_files", f"At most {settings.max_batch_files} images per batch.")
    if not service.model.ready:
        return _err(503, "model_not_ready", service.model.message)
    batch_id = "BATCH-" + datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    name = _clean_name(batch_name) or batch_id
    items = []
    for f in files:  # one bad image never stops the batch
        try:
            r = await _analyze_one(f, batch_id, name, save, store_images)
            r.pop("images", None)
            items.append({"filename": f.filename, "status": "completed", "result": r})
        except Exception as exc:
            resp = _handle(exc)
            import json
            items.append({"filename": f.filename, "status": "failed",
                          "error": json.loads(resp.body)["error"]})
    done = [i["result"] for i in items if i["status"] == "completed"]
    return {"batch_id": batch_id, "batch_name": name, "total": len(items), "completed": len(done),
            "failed": len(items) - len(done),
            "normal": sum(1 for r in done if r["tier"] == "normal"),
            "defective": sum(1 for r in done if r["tier"] != "normal"),
            "critical": sum(1 for r in done if r["tier"] == "critical"), "items": items}


@router.post("/inspections/{inspection_id}/save")
def save_inspection(inspection_id: str, body: SaveRequest):
    try:
        return service.save(inspection_id, store_images=body.store_images, notes=body.notes)
    except KeyError as exc:
        return _err(404, "analysis_expired", str(exc.args[0]))


# ------------------------------------------------------------------ inspections
def _filters(q, predicted_class, tier, review_status, maintenance_status, batch_id, date_from, date_to):
    return {"q": q, "predicted_class": predicted_class, "tier": tier, "review_status": review_status,
            "maintenance_status": maintenance_status, "batch_id": batch_id,
            "date_from": date_from, "date_to": date_to}


@router.get("/inspections")
def list_inspections(
    q: Optional[str] = None, predicted_class: Optional[str] = None, tier: Optional[str] = None,
    review_status: Optional[str] = None, maintenance_status: Optional[str] = None,
    batch_id: Optional[str] = None, date_from: Optional[str] = None, date_to: Optional[str] = None,
    sort: str = "created_at", order: str = "desc",
    limit: int = Query(50, ge=1, le=500), offset: int = Query(0, ge=0),
):
    rows, total = repo.list(_filters(q, predicted_class, tier, review_status, maintenance_status,
                                     batch_id, date_from, date_to), sort, order, limit, offset)
    return {"total": total, "limit": limit, "offset": offset,
            "items": [service.to_api(r) for r in rows], "batches": repo.batches()}


@router.get("/inspections/export.csv")
def export_csv(
    q: Optional[str] = None, predicted_class: Optional[str] = None, tier: Optional[str] = None,
    review_status: Optional[str] = None, maintenance_status: Optional[str] = None,
    batch_id: Optional[str] = None, date_from: Optional[str] = None, date_to: Optional[str] = None,
):
    rows = repo.list_all(_filters(q, predicted_class, tier, review_status, maintenance_status,
                                  batch_id, date_from, date_to))
    csv_text = report_service.rows_to_csv(rows)
    name = f"solarguard_inspections_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    return Response("﻿" + csv_text, media_type="text/csv; charset=utf-8",
                    headers={"Content-Disposition": f'attachment; filename="{name}"'})


@router.get("/inspections/{inspection_id}")
def get_inspection(inspection_id: str):
    try:
        return service.get_detail(inspection_id)
    except KeyError:
        return _err(404, "not_found", "Inspection not found.")


@router.patch("/inspections/{inspection_id}")
def update_inspection(inspection_id: str, body: InspectionUpdate):
    fields = body.model_dump(exclude_unset=True)
    if "planned_date" in fields and fields["planned_date"] == "":
        fields["planned_date"] = None
    if repo.update(inspection_id, fields, now_iso()) is None:
        return _err(404, "not_found", "Inspection not found.")
    return service.get_detail(inspection_id)


@router.delete("/inspections/{inspection_id}")
def delete_inspection(inspection_id: str):
    if not service.delete(inspection_id):
        return _err(404, "not_found", "Inspection not found.")
    return {"deleted": inspection_id}


@router.delete("/inspections", dependencies=[Depends(require_admin)])
def delete_all(confirm: bool = Query(False)):
    if not confirm:
        return _err(400, "confirmation_required", "Pass ?confirm=true to delete every saved inspection.")
    return {"deleted": service.delete_all()}


@router.post("/storage/clear-images", dependencies=[Depends(require_admin)])
def clear_images():
    return {"images_removed_for": service.clear_images_only()}


@router.get("/inspections/{inspection_id}/image/{kind}")
def inspection_image(inspection_id: str, kind: str):
    path = service.image_path(inspection_id, kind)
    if path is None:
        return _err(404, "image_not_found", "No stored image of that kind for this inspection.")
    return FileResponse(path, headers={"Cache-Control": "private, max-age=3600"})


# ---------------------------------------------------------------- analytics etc
@router.get("/analytics")
def analytics(date_from: Optional[str] = None, date_to: Optional[str] = None,
              batch_id: Optional[str] = None, tier: Optional[str] = None):
    rows = repo.list_all({"date_from": date_from, "date_to": date_to, "batch_id": batch_id, "tier": tier})
    data = analytics_service.compute(rows, model_service.status())
    data["batch_options"] = repo.batches()
    return data


@router.get("/reports/{inspection_id}")
def report(inspection_id: str, format: str = Query("pdf", pattern="^(pdf|json)$")):
    row = repo.get(inspection_id)
    if row is None:
        return _err(404, "not_found", "Inspection not found. Save the inspection before creating a report.")
    if format == "json":
        return service.to_api(row)
    paths = {k: service.image_path(inspection_id, k) for k in ("display", "heatmap", "overlay")}
    pdf = report_service.build_pdf(row, paths)
    return Response(pdf, media_type="application/pdf",
                    headers={"Content-Disposition": f'attachment; filename="SolarGuard_{inspection_id}.pdf"'})
