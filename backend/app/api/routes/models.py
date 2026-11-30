import json

import numpy as np
from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, HTTPException, Query, Request, Response, UploadFile, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.security import HEAVY, INFERENCE, WRITE, audit, safe_filename
from app.data.store import load_processed, load_split
from app.data.uploads import MAX_BYTES, SignalFormatError, parse_signal_file
from app.db.session import get_db
from app.ml import artifacts
from app.ml.predictor import clear_cache, format_prediction, get_predictor
from app.ml.preprocessing import IncompatibleSignalError, frames_from_signal
from app.ml.runtime import MLUnavailableError, runtime_info, tensorflow_available, unavailable_reason
from app.ml.training import TrainConfig, any_running, create_model_record, is_running, request_cancel, run_training
from app.models import Dataset, DataSplit, EvaluationRun, ModelRecord
from app.reliability.assessment import assess
from app.reliability.service import latest_calibration, mc_for_frames
from app.services.history import record_prediction
from app.services.report import build_report, report_markdown
from app.schemas.evaluation import EvaluationRead
from app.schemas.model_record import (
    ModelRead,
    RuntimeInfo,
    SamplePrediction,
    SamplePredictRequest,
    TrainRequest,
    UploadPrediction,
)

router = APIRouter()

COMPAT_NOTE = (
    "The upload's sample rate and samples-per-symbol cannot be verified against the training data; "
    "predictions are only meaningful for signals captured like RadioML 2016.10a frames."
)


def _get(db: Session, model_id: int) -> ModelRecord:
    rec = db.get(ModelRecord, model_id)
    if rec is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Model not found")
    return rec


def _predictor_for(rec: ModelRecord):
    if rec.status != "trained":
        raise HTTPException(status.HTTP_409_CONFLICT, f"Model is '{rec.status}', not trained")
    try:
        return get_predictor(rec.id)
    except MLUnavailableError as exc:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, f"{exc}. Re-train the model.") from exc


# --------------------------------------------------------------------------- runtime / listing
@router.get("/runtime", response_model=RuntimeInfo)
def ml_runtime() -> RuntimeInfo:
    return RuntimeInfo(**runtime_info(), training_in_progress=any_running())


@router.get("", response_model=list[ModelRead])
def list_models(db: Session = Depends(get_db)) -> list[ModelRecord]:
    return list(db.scalars(select(ModelRecord).order_by(ModelRecord.created_at.desc())))


# --------------------------------------------------------------------------- training
@router.post("/train", response_model=ModelRead, status_code=status.HTTP_202_ACCEPTED, dependencies=HEAVY)
def train_model(
    payload: TrainRequest, background: BackgroundTasks, request: Request, db: Session = Depends(get_db)
) -> ModelRecord:
    if not tensorflow_available():
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, unavailable_reason())
    if any_running():
        raise HTTPException(status.HTTP_409_CONFLICT, "Another training job is already running")
    ds = db.get(Dataset, payload.dataset_id)
    if ds is None or ds.status != "ready":
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "Dataset not found or not ingested")
    sp = db.get(DataSplit, payload.split_id)
    if sp is None or sp.dataset_id != ds.id:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "Split not found for this dataset")
    if not sp.leakage_report or not json.loads(sp.leakage_report).get("passed"):
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "Split failed its leakage check; create a clean split first")

    cfg = TrainConfig(**payload.model_dump(exclude={"dataset_id", "split_id", "name"}))
    rec = create_model_record(db, ds.id, sp.id, payload.name or f"CNN1D · {ds.name} · split {sp.id}", cfg)
    background.add_task(run_training, rec.id)
    audit(request, "model.train", model_id=rec.id, dataset_id=ds.id, split_id=sp.id)
    return rec


@router.get("/{model_id}", response_model=ModelRead)
def get_model(model_id: int, db: Session = Depends(get_db)) -> ModelRecord:
    return _get(db, model_id)


@router.post("/{model_id}/cancel", response_model=ModelRead, dependencies=WRITE)
def cancel_training(model_id: int, request: Request, db: Session = Depends(get_db)) -> ModelRecord:
    rec = _get(db, model_id)
    if not request_cancel(model_id):
        raise HTTPException(status.HTTP_409_CONFLICT, "Model is not currently training")
    audit(request, "model.cancel", model_id=model_id)
    return rec


@router.delete("/{model_id}", status_code=status.HTTP_204_NO_CONTENT, dependencies=WRITE)
def delete_model(model_id: int, request: Request, db: Session = Depends(get_db)) -> Response:
    rec = _get(db, model_id)
    if is_running(model_id) or rec.status in {"queued", "training"}:
        raise HTTPException(status.HTTP_409_CONFLICT, "Cancel training before deleting")
    db.delete(rec)
    db.commit()
    clear_cache()
    artifacts.remove(model_id)
    audit(request, "model.delete", model_id=model_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get("/{model_id}/evaluation", response_model=EvaluationRead)
def model_evaluation(model_id: int, db: Session = Depends(get_db)) -> EvaluationRun:
    _get(db, model_id)
    ev = db.scalar(
        select(EvaluationRun)
        .where(EvaluationRun.model_id == model_id, EvaluationRun.subset == "test")
        .order_by(EvaluationRun.created_at.desc())
    )
    if ev is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "No evaluation stored for this model")
    return ev


# --------------------------------------------------------------------------- prediction
def predict_dataset_sample(db: Session, rec: ModelRecord, payload: SamplePredictRequest) -> dict:
    """Classify one stored dataset frame; records the prediction in the history table."""
    predictor = _predictor_for(rec)
    dataset_id = payload.dataset_id or rec.dataset_id
    ds = db.get(Dataset, dataset_id) if dataset_id else None
    if ds is None or ds.status != "ready":
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "Dataset not found or not ingested")
    data = load_processed(ds.id)
    if not 0 <= payload.index < data.X.shape[0]:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Sample index out of range")
    if data.classes != predictor.classes:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "Dataset label set differs from the model's label mapping")
    if payload.mc_passes == 1:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "mc_passes must be 0 (off) or >= 2")
    frame = np.asarray(data.X[payload.index])
    try:
        probs = predictor.predict_proba(frame[None])[0]
        mc = mc_for_frames(predictor, frame[None], payload.mc_passes) if payload.mc_passes >= 2 else None
    except IncompatibleSignalError as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, str(exc)) from exc
    reliability = assess(probs, latest_calibration(db, rec.id), mc)

    subset, warning = None, None
    if ds.id == rec.dataset_id and rec.split_id:
        try:
            parts = load_split(ds.id, rec.split_id)
            subset = next((n for n, ix in parts.items() if np.any(ix == payload.index)), None)
        except FileNotFoundError:
            pass
        if subset in {"train", "val"}:
            warning = f"This frame is in the model's {subset} split; its prediction does not measure generalisation."
    elif ds.id != rec.dataset_id:
        warning = "Sample comes from a different dataset than the model was trained on."

    pred = format_prediction(probs, predictor.classes)
    true_class = data.classes[int(data.labels[payload.index])]
    snr = int(data.snrs[payload.index])
    correct = pred["predicted_class"] == true_class
    history = record_prediction(
        db, rec, "dataset", pred, reliability,
        input_info={
            "source": "dataset", "dataset_id": ds.id, "dataset_name": ds.name, "sample_index": payload.index,
            "layout": "real (2, N) dataset frame", "n_samples": int(frame.shape[1]), "split_subset": subset,
            "preprocessing": predictor.preprocessing.to_dict(), "mc_passes": payload.mc_passes, "warning": warning,
        },
        dataset_id=ds.id, sample_index=payload.index, split_subset=subset, snr_db=snr,
        true_class=true_class, correct=correct, n_samples=int(frame.shape[1]), n_windows=1,
    )
    return {
        "model_id": rec.id,
        "dataset_id": ds.id,
        "index": payload.index,
        "true_class": true_class,
        "snr_db": snr,
        "correct": correct,
        "split_subset": subset,
        "warning": warning,
        "prediction": pred,
        "reliability": reliability,
        "history_id": history.id,
    }


def predict_uploaded_file(
    db: Session, rec: ModelRecord, filename: str | None, content: bytes, segment: bool, mc_passes: int
) -> dict:
    """Validate + classify an uploaded I/Q file (never stored); records the prediction."""
    predictor = _predictor_for(rec)
    if mc_passes == 1:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "mc_passes must be 0 (off) or >= 2")
    name = safe_filename(filename)
    try:
        parsed = parse_signal_file(filename or "", content)
        frames, info = frames_from_signal(parsed.iq, predictor.preprocessing, segment=segment)
        probs = predictor.predict_proba(frames)
        mc = mc_for_frames(predictor, frames, mc_passes) if mc_passes >= 2 else None
    except (SignalFormatError, IncompatibleSignalError) as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, str(exc)) from exc

    L = predictor.preprocessing.frame_length
    mean_probs = probs.mean(axis=0)
    pred = format_prediction(mean_probs, predictor.classes)
    reliability = assess(mean_probs, latest_calibration(db, rec.id), mc)
    notes = [COMPAT_NOTE]
    if info["discarded_samples"]:
        notes.append(f"{info['discarded_samples']} trailing samples did not fill a {L}-sample window and were ignored.")
    history = record_prediction(
        db, rec, "upload", pred, reliability,
        input_info={
            "source": "upload", "filename": name, "layout": parsed.layout, "n_samples": info["n_samples"],
            "n_windows": info["n_windows"], "discarded_samples": info["discarded_samples"],
            "aggregation": "mean of per-window softmax probabilities" if info["n_windows"] > 1 else None,
            "preprocessing": predictor.preprocessing.to_dict(), "mc_passes": mc_passes, "notes": notes,
        },
        filename=name, n_samples=info["n_samples"], n_windows=info["n_windows"],
    )
    return {
        "model_id": rec.id,
        "filename": name,
        "layout": parsed.layout,
        **{k: info[k] for k in ("n_samples", "n_windows", "discarded_samples")},
        "aggregation": "mean of per-window softmax probabilities" if info["n_windows"] > 1 else None,
        "preprocessing": predictor.preprocessing.to_dict(),
        "notes": notes,
        "prediction": pred,
        "reliability": reliability,
        "history_id": history.id,
        "windows": [
            {
                "window": w,
                "start_sample": w * L,
                "predicted_class": predictor.classes[int(np.argmax(p))],
                "confidence": float(np.max(p)),
            }
            for w, p in enumerate(probs)
        ],
    }


@router.post(
    "/{model_id}/predict/sample", response_model=SamplePrediction, response_model_by_alias=True, dependencies=INFERENCE
)
def predict_sample(model_id: int, payload: SamplePredictRequest, db: Session = Depends(get_db)) -> dict:
    return predict_dataset_sample(db, _get(db, model_id), payload)


@router.post(
    "/{model_id}/predict/upload", response_model=UploadPrediction, response_model_by_alias=True, dependencies=INFERENCE
)
async def predict_upload(
    model_id: int,
    file: UploadFile = File(...),
    segment: bool = Form(False),
    mc_passes: int = Form(0, ge=0, le=200),
    db: Session = Depends(get_db),
) -> dict:
    rec = _get(db, model_id)
    content = await file.read(MAX_BYTES + 1)
    return predict_uploaded_file(db, rec, file.filename, content, segment, mc_passes)


# --------------------------------------------------------------------------- report export
@router.get("/{model_id}/report")
def export_report(
    model_id: int,
    format: str = Query(default="markdown", pattern="^(markdown|json)$"),  # noqa: A002
    db: Session = Depends(get_db),
) -> Response:
    """Downloadable evaluation report built from stored results only."""
    report = build_report(db, _get(db, model_id))
    if format == "json":
        return Response(
            content=json.dumps(report, indent=2),
            media_type="application/json",
            headers={"Content-Disposition": f'attachment; filename="model_{model_id}_report.json"'},
        )
    return Response(
        content=report_markdown(report),
        media_type="text/markdown; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="model_{model_id}_report.md"'},
    )
