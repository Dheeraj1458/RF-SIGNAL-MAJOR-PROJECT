"""Live analysis pipeline over Server-Sent Events.

POST /api/analysis/run   (multipart/form-data)
    file          I/Q upload (.npy / .csv)            -- or --
    dataset_id + index   a stored dataset frame
    model_id      optional (default: latest trained model)
    segment, mc_passes, normalization  (as elsewhere)

Response: text/event-stream with events
    start     {stages: [{key, label}], total}
    stage     {index, key, label, status: processing|completed|failed, summary?, error?, duration_ms?, progress}
    error     {index, key, label, message}                 (stream ends)
    complete  {progress: 100, result: {...}}               (only after all 7 stages succeeded)

Request-level problems (no trained model, TensorFlow missing, malformed form) are
answered with a normal JSON error BEFORE the stream starts.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import AsyncIterator

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool

from app.api.routes.aliases import _model
from app.api.routes.models import _predictor_for
from app.core.security import INFERENCE
from app.data.uploads import MAX_BYTES, SignalFormatError
from app.db.session import get_db
from app.ml.preprocessing import IncompatibleSignalError
from app.schemas.signal import NormalizationName
from app.services.analysis_pipeline import STAGE_FUNCS, STAGES, AnalysisContext, StageError

router = APIRouter()
log = logging.getLogger(__name__)

_USER_ERRORS = (SignalFormatError, IncompatibleSignalError, StageError)


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, separators=(',', ':'))}\n\n"


@router.get("/stages")
def pipeline_stages() -> list[dict]:
    return [{"index": i, "key": k, "label": label} for i, (k, label) in enumerate(STAGES)]


@router.post("/run", dependencies=INFERENCE)
async def run_analysis(
    file: UploadFile | None = File(None),
    dataset_id: int | None = Form(None, ge=1),
    index: int | None = Form(None, ge=0),
    model_id: int = Form(..., ge=1),  # the user must select a trained model
    segment: bool = Form(False),
    mc_passes: int = Form(0, ge=0, le=200),
    normalization: NormalizationName = Form("none"),
    db: Session = Depends(get_db),
) -> StreamingResponse:
    # ---- pre-flight: problems with the request itself, not with a pipeline stage
    if (file is None) == (index is None):
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "Provide either a file or a dataset sample index")
    if mc_passes == 1:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "mc_passes must be 0 (off) or >= 2")
    rec = _model(db, model_id)
    predictor = _predictor_for(rec)  # 409 untrained / 503 no TensorFlow
    content = await file.read(MAX_BYTES + 1) if file is not None else None
    ctx = AnalysisContext(
        model_id=rec.id,
        model_name=rec.name,
        predictor=predictor,
        source="upload" if file is not None else "dataset",
        filename=file.filename if file is not None else None,
        content=content,
        dataset_id=(dataset_id or rec.dataset_id) if file is None else None,
        index=index,
        segment=segment,
        mc_passes=mc_passes,
        normalization=normalization,
    )
    total = len(STAGES)

    async def events() -> AsyncIterator[str]:
        yield _sse("start", {"stages": [{"key": k, "label": label} for k, label in STAGES], "total": total})
        for i, (key, label) in enumerate(STAGES):
            yield _sse("stage", {"index": i, "key": key, "label": label, "status": "processing",
                                 "progress": round(100 * i / total)})
            t0 = time.perf_counter()
            try:
                summary = await run_in_threadpool(STAGE_FUNCS[key], ctx)
            except _USER_ERRORS as exc:
                message = str(exc)
            except Exception:  # noqa: BLE001 - details go to the log, not the client
                log.exception("Analysis stage %s failed", key)
                message = f"Internal error during {label.lower()}"
            else:
                yield _sse("stage", {
                    "index": i, "key": key, "label": label, "status": "completed", "summary": summary,
                    "duration_ms": round(1000 * (time.perf_counter() - t0), 1),
                    "progress": round(100 * (i + 1) / total) if i + 1 < total else 99,
                })
                continue
            yield _sse("stage", {"index": i, "key": key, "label": label, "status": "failed", "error": message,
                                 "progress": round(100 * i / total)})
            yield _sse("error", {"index": i, "key": key, "label": label, "message": message})
            return
        # 100 % is reported only here, after every stage has genuinely succeeded.
        yield _sse("complete", {"progress": 100, "result": ctx.state["result"]})

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache, no-transform", "X-Accel-Buffering": "no", "Connection": "keep-alive"},
    )
