"""Sign-in / sign-out and the administrator endpoints (employees + attendance log)."""
from __future__ import annotations

import csv
import io
from datetime import datetime
from typing import Optional

from fastapi import APIRouter, Depends, Query, Request
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, Field

from ..config import settings
from ..services.auth_service import AuthError
from ..state import auth
from .deps import COOKIE_NAME, current_user, require_admin, require_user, token_from

router = APIRouter(prefix="/api")


class LoginBody(BaseModel):
    username: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=128)


class NewUser(BaseModel):
    username: str = Field(max_length=32)
    full_name: str = Field(max_length=80)
    password: str = Field(max_length=128)
    role: str = "employee"


class UserPatch(BaseModel):
    full_name: Optional[str] = Field(None, max_length=80)
    role: Optional[str] = None
    active: Optional[bool] = None
    password: Optional[str] = Field(None, max_length=128)


class PasswordChange(BaseModel):
    current_password: str = Field(max_length=128)
    new_password: str = Field(max_length=128)


def auth_error_response(exc: AuthError) -> JSONResponse:
    return JSONResponse(status_code=exc.status, content={"error": {"code": exc.code, "message": exc.message}})


# ------------------------------------------------------------------ session
@router.get("/auth/me")
def me(request: Request):
    if not settings.auth_required:
        return {"auth_required": False, "user": {"id": 0, "username": "local", "full_name": "Local user",
                                                 "role": "admin", "active": True}}
    return {"auth_required": True, "user": current_user(request)}


@router.post("/auth/login")
def login(body: LoginBody, request: Request):
    ip = request.client.host if request.client else None
    token, user = auth.login(body.username, body.password, ip, request.headers.get("user-agent"))
    resp = JSONResponse({"auth_required": True, "user": user})
    resp.set_cookie(COOKIE_NAME, token, max_age=settings.session_hours * 3600, httponly=True,
                    samesite="lax", secure=settings.cookie_secure, path="/")
    return resp


@router.post("/auth/logout")
def logout(request: Request):
    auth.logout(token_from(request), "manual")
    resp = JSONResponse({"ok": True})
    resp.delete_cookie(COOKIE_NAME, path="/")
    return resp


@router.post("/auth/change-password")
def change_password(body: PasswordChange, user: dict = Depends(require_user)):
    auth.change_own_password(user["id"], body.current_password, body.new_password)
    resp = JSONResponse({"ok": True, "message": "Password changed. Please sign in again."})
    resp.delete_cookie(COOKIE_NAME, path="/")
    return resp


# -------------------------------------------------------------------- admin
@router.get("/admin/users")
def list_users(_: dict = Depends(require_admin)):
    return {"items": auth.list_users()}


@router.post("/admin/users", status_code=201)
def create_user(body: NewUser, _: dict = Depends(require_admin)):
    return auth.create_user(body.username, body.full_name, body.password, body.role)


@router.patch("/admin/users/{user_id}")
def update_user(user_id: int, body: UserPatch, admin: dict = Depends(require_admin)):
    if user_id == admin["id"] and (body.active is False or (body.role and body.role != "admin")):
        raise AuthError("You cannot deactivate or demote your own account.", "self_change", 409)
    return auth.update_user(user_id, **body.model_dump(exclude_unset=True))


@router.post("/admin/users/{user_id}/force-logout")
def force_logout(user_id: int, _: dict = Depends(require_admin)):
    return {"closed_sessions": auth.force_logout(user_id, "admin")}


@router.get("/admin/attendance")
def attendance(user_id: Optional[int] = None, date_from: Optional[str] = None, date_to: Optional[str] = None,
               open_only: bool = False, limit: int = Query(100, ge=1, le=500), offset: int = Query(0, ge=0),
               _: dict = Depends(require_admin)):
    rows, total = auth.attendance(user_id=user_id, date_from=date_from, date_to=date_to,
                                  open_only=open_only, limit=limit, offset=offset)
    return {"total": total, "limit": limit, "offset": offset, "items": rows}


@router.get("/admin/attendance/export.csv")
def attendance_csv(user_id: Optional[int] = None, date_from: Optional[str] = None, date_to: Optional[str] = None,
                   _: dict = Depends(require_admin)):
    rows = auth.attendance_all(user_id=user_id, date_from=date_from, date_to=date_to)
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["username", "full_name", "login_at_utc", "logout_at_utc", "duration_minutes", "logout_reason", "ip"])
    for r in rows:
        # prefix cells that start with =,+,-,@ so spreadsheets never run them as formulas
        safe = lambda v: ("'" + v) if isinstance(v, str) and v[:1] in ("=", "+", "-", "@") else v
        w.writerow([safe(r["username"]), safe(r["full_name"]), r["login_at"], r["logout_at"] or "",
                    r["duration_minutes"], r["logout_reason"] or ("still signed in" if r["open"] else ""), r["ip"] or ""])
    name = f"attendance_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    return Response("\ufeff" + buf.getvalue(), media_type="text/csv; charset=utf-8",
                    headers={"Content-Disposition": f'attachment; filename="{name}"'})
