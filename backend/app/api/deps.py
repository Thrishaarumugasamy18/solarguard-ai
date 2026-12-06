"""FastAPI dependencies for authentication / authorisation."""
from __future__ import annotations

from typing import Optional

from fastapi import Request

from ..config import settings
from ..services.auth_service import AuthError
from ..state import auth

COOKIE_NAME = "sg_session"

# Used only when AUTH_REQUIRED=false (local demos / automated tests): everyone acts as this admin.
_OPEN_USER = {"id": 0, "username": "local", "full_name": "Local user", "role": "admin", "active": True,
              "created_at": "", "last_login_at": None}


def token_from(request: Request) -> Optional[str]:
    header = request.headers.get("authorization", "")
    if header.lower().startswith("bearer "):
        return header[7:].strip() or None
    return request.cookies.get(COOKIE_NAME)


def current_user(request: Request) -> Optional[dict]:
    return auth.authenticate(token_from(request))


def require_user(request: Request) -> dict:
    if not settings.auth_required:
        return _OPEN_USER
    user = current_user(request)
    if not user:
        raise AuthError("Please sign in to continue.", "not_authenticated", 401)
    return user


def require_admin(request: Request) -> dict:
    user = require_user(request)
    if user["role"] != "admin":
        raise AuthError("Administrator access is required.", "forbidden", 403)
    return user
