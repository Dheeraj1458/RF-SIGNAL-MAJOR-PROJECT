"""Dataset upload: RadioML 2016.10a as a configurable input.

POST /api/datasets/upload?filename=<name>      raw request body = the file (application/octet-stream)

Accepted formats (the only ones the pipeline can ingest):
    .pkl       RML2016.10a_dict.pkl - pickle; first byte must be a pickle opcode
    .tar.bz2   RML2016.10a.tar.bz2  - DeepSig archive; must start with the bzip2 "BZh" header;
               only the RML2016.10a_dict.pkl member is extracted (safely, by name)

The body is streamed straight to disk (never held in memory), size-limited by
MAX_DATASET_UPLOAD_BYTES, then the file is registered as a dataset. The actual
structure (keys, shapes, 11 classes, finite values) is validated by the safe
loader during the pipeline's ingestion stage.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

from fastapi import APIRouter, HTTPException, Query, Request, status
from sqlalchemy import select

from app.core.config import get_settings
from app.core.security import HEAVY, audit
from app.db.session import SessionLocal
from app.models import Dataset
from app.schemas.dataset import DatasetRead

router = APIRouter()

EXTENSIONS = (".tar.bz2", ".pkl")
PICKLE_FIRST_BYTES = {0x80, ord("("), ord("}"), ord("]"), ord("c")}  # protocol 2+ / protocol 0-1 opcodes
MEMBER_NAME = "RML2016.10a_dict.pkl"


def upload_spec() -> dict:
    s = get_settings()
    return {
        "extensions": list(EXTENSIONS),
        "accept": ",".join(EXTENSIONS),
        "max_bytes": s.max_dataset_upload_bytes,
        "expected": "RadioML 2016.10a: dict {(modulation, snr_db): float32 array (n, 2, 128)}, 11 classes",
        "notes": [
            ".pkl = RML2016.10a_dict.pkl; .tar.bz2 = DeepSig's RML2016.10a.tar.bz2 archive",
            "Structure, class names and values are validated during ingestion; invalid files fail that stage.",
        ],
    }


@router.get("/upload-spec")
def dataset_upload_spec() -> dict:
    return upload_spec()


def _safe_name(filename: str) -> tuple[str, str]:
    base = re.split(r"[\\/]", filename or "")[-1].strip()
    lower = base.lower()
    ext = next((e for e in EXTENSIONS if lower.endswith(e)), None)
    if ext is None:
        raise HTTPException(status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
                            f"Unsupported dataset format; upload one of: {', '.join(EXTENSIONS)}")
    stem = re.sub(r"[^A-Za-z0-9._-]", "_", base[: -len(ext)])[:100].strip("._") or "dataset"
    return stem, ext


def _unique(directory: Path, stem: str, ext: str) -> Path:
    p = directory / f"{stem}{ext}"
    k = 1
    while p.exists():
        p = directory / f"{stem}_{k}{ext}"
        k += 1
    return p


def _check_magic(ext: str, head: bytes) -> None:
    if ext == ".pkl" and (not head or head[0] not in PICKLE_FIRST_BYTES):
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "File content is not a Python pickle")
    if ext == ".tar.bz2" and not head.startswith(b"BZh"):
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "File content is not a bzip2 archive")


@router.post("/upload", response_model=DatasetRead, status_code=status.HTTP_201_CREATED, dependencies=HEAVY)
async def upload_dataset(
    request: Request,
    filename: str = Query(min_length=1, max_length=200),
    name: str | None = Query(default=None, max_length=120),
) -> Dataset:
    settings = get_settings()
    stem, ext = _safe_name(filename)
    limit = settings.max_dataset_upload_bytes
    declared = request.headers.get("content-length")
    if declared and declared.isdigit() and int(declared) > limit:
        raise HTTPException(status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, f"Dataset exceeds {limit // 2**20} MB limit")

    dest_dir = settings.dataset_dir
    dest_dir.mkdir(parents=True, exist_ok=True)
    part = dest_dir / f".upload_{os.getpid()}_{id(request)}.part"
    size, head = 0, b""
    try:
        with open(part, "wb") as out:
            async for chunk in request.stream():
                if not chunk:
                    continue
                if len(head) < 8:
                    head += chunk[: 8 - len(head)]
                    if len(head) >= 3:
                        _check_magic(ext, head)
                size += len(chunk)
                if size > limit:
                    raise HTTPException(status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, f"Dataset exceeds {limit // 2**20} MB limit")
                out.write(chunk)
        if size == 0:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "Uploaded file is empty")
        _check_magic(ext, head)

        if ext == ".tar.bz2":
            from scripts.download_radioml import extract_member

            tmp_dir = dest_dir / f".extract_{part.stem}"
            tmp_dir.mkdir(exist_ok=True)
            try:
                extracted = extract_member(part, tmp_dir, MEMBER_NAME)
            except (FileNotFoundError, OSError, EOFError) as exc:
                raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY,
                                    f"Archive does not contain a readable {MEMBER_NAME}") from exc
            final = _unique(dest_dir, Path(MEMBER_NAME).stem, ".pkl")
            extracted.replace(final)
            tmp_dir.rmdir()
            part.unlink(missing_ok=True)
        else:
            final = _unique(dest_dir, stem, ext)
            part.replace(final)
    finally:
        part.unlink(missing_ok=True)

    with SessionLocal() as db:
        display = (name or final.stem)[:120]
        base_display, k = display, 1
        while db.scalar(select(Dataset).where(Dataset.name == display)) is not None:
            display = f"{base_display} ({k})"
            k += 1
        ds = Dataset(name=display, file_path=final.name, file_format="pkl", source="uploaded via dashboard",
                     description=f"Uploaded as {filename[:120]} ({size} bytes)")
        db.add(ds)
        db.commit()
        db.refresh(ds)
    audit(request, "dataset.upload", dataset_id=ds.id, file=final.name, bytes=size)
    return ds
