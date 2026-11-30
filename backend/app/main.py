import logging
import tempfile
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app import __version__
from app.api.router import api_router
from app.core.config import get_settings
from app.core.security import BodySizeLimitMiddleware, SecurityHeadersMiddleware
from app.db.init_db import init_db

settings = get_settings()
log = logging.getLogger("rfsi")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    settings.upload_dir.mkdir(parents=True, exist_ok=True)
    tempfile.tempdir = str(settings.upload_dir)  # multipart spool files go here, auto-deleted
    init_db()
    yield


app = FastAPI(
    title=settings.app_name,
    version=__version__,
    description="RF Signal Modulation Classification with Reliability and Uncertainty Analysis.",
    lifespan=lifespan,
    # Interactive docs are a development convenience; hidden in production.
    docs_url=None if settings.is_production else "/docs",
    redoc_url=None if settings.is_production else "/redoc",
    openapi_url=None if settings.is_production else "/openapi.json",
)


@app.exception_handler(Exception)
async def unhandled_exception(request: Request, exc: Exception) -> JSONResponse:
    """Never leak stack traces / DB errors to clients; full details go to the server log."""
    log.exception("Unhandled error on %s %s", request.method, request.url.path)
    return JSONResponse(status_code=500, content={"detail": "Internal server error"})


# Middleware order: the last added runs first (outermost).
app.add_middleware(
    BodySizeLimitMiddleware,
    max_json_bytes=settings.max_json_body_bytes,
    max_multipart_bytes=settings.upload_body_limit,
    large_paths={f"{settings.api_prefix}/datasets/upload": settings.max_dataset_upload_bytes},
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_origin_regex=settings.cors_origin_regex,
    allow_credentials=False,  # no cookies or HTTP auth are used
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type", "X-API-Key"],
    max_age=600,
)
app.add_middleware(SecurityHeadersMiddleware)

app.include_router(api_router, prefix=settings.api_prefix)


@app.get("/", include_in_schema=False)
def root() -> dict[str, str]:
    return {"name": settings.app_name, "api": settings.api_prefix}
