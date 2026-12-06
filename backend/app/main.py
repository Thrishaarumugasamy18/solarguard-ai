"""SolarGuard AI - FastAPI application entry point.

Run from the backend folder:
    uvicorn app.main:app --reload --port 8000
"""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from .api.auth_routes import auth_error_response, router as auth_router
from .api.routes import public, router
from .services.auth_service import AuthError
from .config import PROJECT_ROOT, settings
from .state import auth
from .services.model_service import model_service

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    created, generated = auth.ensure_admin(settings.admin_username, settings.admin_password, settings.admin_name)
    if created:
        log = logging.getLogger("solarguard")
        log.warning("First start: administrator account '%s' created.", settings.admin_username)
        if generated:
            log.warning("No ADMIN_PASSWORD set - generated one-time password: %s  (sign in and change it; set ADMIN_PASSWORD in .env to choose your own)", generated)
    auth.close_stale()
    model_service.load()  # load the trained model ONCE, at start-up
    yield


app = FastAPI(title=f"{settings.app_name} API", version=settings.version,
              description=settings.app_subtitle, lifespan=lifespan)

app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origins, allow_credentials=False,
                   allow_methods=["*"], allow_headers=["*"])


@app.exception_handler(RequestValidationError)
async def validation_handler(_request: Request, exc: RequestValidationError):
    first = exc.errors()[0] if exc.errors() else {}
    where = ".".join(str(p) for p in first.get("loc", []) if p != "body")
    return JSONResponse(status_code=422, content={"error": {
        "code": "invalid_request", "message": f"Invalid request{' (' + where + ')' if where else ''}: "
                                              f"{first.get('msg', 'please check the submitted values')}."}})


@app.exception_handler(AuthError)
async def auth_handler(_request: Request, exc: AuthError):
    return auth_error_response(exc)


@app.exception_handler(Exception)
async def unhandled(_request: Request, exc: Exception):
    logging.getLogger("solarguard").exception("Unhandled error")
    return JSONResponse(status_code=500, content={"error": {
        "code": "server_error", "message": "Something went wrong on the server. See the backend console for details."}})


app.include_router(public)
app.include_router(auth_router)
app.include_router(router)

# Optional: serve the built frontend (npm run build) from the same port.
_dist = PROJECT_ROOT / "frontend" / "dist"
if _dist.is_dir():
    app.mount("/assets", StaticFiles(directory=_dist / "assets"), name="assets")

    @app.get("/{full_path:path}", include_in_schema=False)
    def spa(full_path: str):
        if full_path.startswith("api/"):
            return JSONResponse(status_code=404, content={"error": {"code": "not_found", "message": "Unknown API route."}})
        candidate = (_dist / full_path).resolve()
        if full_path and _dist.resolve() in candidate.parents and candidate.is_file():
            return FileResponse(candidate)
        return FileResponse(_dist / "index.html")
