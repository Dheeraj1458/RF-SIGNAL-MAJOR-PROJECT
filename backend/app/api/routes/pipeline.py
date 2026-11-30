"""Dataset pipeline API.

POST /api/pipeline/runs                 {dataset_id, overrides?}  -> 202, starts the background job
GET  /api/pipeline/runs                 recent runs
GET  /api/pipeline/runs/{id}            snapshot
GET  /api/pipeline/runs/{id}/events     Server-Sent Events: `snapshot` on every change, then `end`
POST /api/pipeline/runs/{id}/cancel     request cancellation
GET  /api/pipeline/stages               the seven stage labels
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Path, Request, status
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ValidationError
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.routes.settings import load_settings
from app.core.security import HEAVY, WRITE, audit
from app.data.store import resolve_dataset_file
from app.db.session import SessionLocal, get_db
from app.ml.runtime import tensorflow_available, unavailable_reason
from app.models import Dataset, PipelineRun
from app.schemas.settings import AppSettings, AppSettingsUpdate
from app.services.dataset_pipeline import (
    STAGES,
    TERMINAL,
    create_run,
    execute,
    queue_full,
    request_pipeline_cancel,
    run_snapshot,
    scheduler_state,
    submit,
)

router = APIRouter()
RunId = Path(ge=1, le=2**63 - 1)


class PipelineStart(BaseModel):
    dataset_id: int
    overrides: AppSettingsUpdate | None = None


def _get(db: Session, run_id: int) -> PipelineRun:
    r = db.get(PipelineRun, run_id)
    if r is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"Pipeline run {run_id} not found")
    return r


@router.get("/stages")
def pipeline_stages() -> list[dict]:
    return [{"index": i, "key": k, "label": label} for i, (k, label) in enumerate(STAGES)]


@router.post("/runs", status_code=status.HTTP_202_ACCEPTED, dependencies=HEAVY)
def start_pipeline(payload: PipelineStart, background: BackgroundTasks, request: Request, db: Session = Depends(get_db)) -> dict:
    if not tensorflow_available():
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, unavailable_reason())
    if queue_full():
        raise HTTPException(status.HTTP_409_CONFLICT, "Too many queued runs; wait for some to finish or cancel one")
    ds = db.get(Dataset, payload.dataset_id)
    if ds is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Dataset not found")
    if ds.status in {"ingesting", "generating"}:
        raise HTTPException(status.HTTP_409_CONFLICT, f"Dataset is {ds.status}; wait until it is ready")
    try:
        resolve_dataset_file(ds.file_path or "")
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, str(exc)) from exc
    config = load_settings(db).model_dump()
    if payload.overrides:
        try:
            config = AppSettings(**{**config, **payload.overrides.model_dump(exclude_none=True)}).model_dump()
        except ValidationError as exc:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY,
                                exc.errors(include_url=False, include_input=False, include_context=False)) from None
    run = create_run(db, ds.id, config)
    how = submit(run.id, lambda rid: background.add_task(execute, rid))
    audit(request, "pipeline.start", run_id=run.id, dataset_id=ds.id, scheduled=how)
    db.refresh(run)
    return run_snapshot(run)


@router.get("/scheduler")
def pipeline_scheduler() -> dict:
    """Runs currently executing / waiting, and the parallel-run limit."""
    return scheduler_state()


@router.get("/runs")
def list_runs(limit: int = 20, db: Session = Depends(get_db)) -> list[dict]:
    limit = max(1, min(limit, 100))
    return [run_snapshot(r) for r in db.scalars(select(PipelineRun).order_by(PipelineRun.id.desc()).limit(limit))]


@router.get("/runs/{run_id}")
def get_run(run_id: int = RunId, db: Session = Depends(get_db)) -> dict:
    return run_snapshot(_get(db, run_id))


@router.post("/runs/{run_id}/cancel", dependencies=WRITE)
def cancel_run(request: Request, run_id: int = RunId, db: Session = Depends(get_db)) -> dict:
    r = _get(db, run_id)
    if r.status in TERMINAL or not request_pipeline_cancel(run_id):
        raise HTTPException(status.HTTP_409_CONFLICT, f"Run is '{r.status}', not running")
    audit(request, "pipeline.cancel", run_id=run_id)
    return run_snapshot(r)


@router.get("/runs/{run_id}/events")
async def run_events(request: Request, run_id: int = RunId, db: Session = Depends(get_db)) -> StreamingResponse:
    _get(db, run_id)  # 404 before the stream starts

    def snapshot() -> dict:
        with SessionLocal() as s:
            return run_snapshot(s.get(PipelineRun, run_id))

    async def events() -> AsyncIterator[str]:
        last, idle = None, 0.0
        while True:
            if await request.is_disconnected():
                return
            snap = await asyncio.to_thread(snapshot)
            body = json.dumps(snap, separators=(",", ":"))
            if body != last:
                yield f"event: snapshot\ndata: {body}\n\n"
                last, idle = body, 0.0
            elif idle >= 15:
                yield ": keep-alive\n\n"
                idle = 0.0
            if snap["status"] in TERMINAL:
                yield f"event: end\ndata: {json.dumps({'status': snap['status']})}\n\n"
                return
            await asyncio.sleep(0.5)
            idle += 0.5

    return StreamingResponse(
        events(), media_type="text/event-stream",
        headers={"Cache-Control": "no-cache, no-transform", "X-Accel-Buffering": "no", "Connection": "keep-alive"},
    )
