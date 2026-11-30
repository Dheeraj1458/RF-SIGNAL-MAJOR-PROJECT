"""Top-level convenience endpoints required for the project demonstration.

They delegate to the same implementations as the resource-style routes, so
there is exactly one code path for each operation:

    POST /api/predict              -> /api/models/{id}/predict/sample | /predict/upload
    POST /api/analyze-signal       -> /api/signals/analyze
    GET  /api/model-metrics        -> stored test evaluation of a model
    GET  /api/reliability-metrics  -> latest calibration run of a model
    GET  /api/snr-analysis         -> SNR-wise accuracy + reliability
    GET  /api/modulation-classes   -> the 11 supported RadioML 2016.10a classes
    GET  /api/health               -> (defined in health.py)

Without `model_id`, the most recently trained model is used.
"""

from __future__ import annotations

import json

from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import ValidationError
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.routes.models import predict_dataset_sample, predict_uploaded_file
from app.api.routes.signals import analyze_upload
from app.core.security import INFERENCE
from app.data.radioml import RADIOML2016_CLASSES
from app.data.uploads import MAX_BYTES
from app.db.session import get_db
from app.models import CalibrationRun, EvaluationRun, ModelRecord
from app.schemas.model_record import ModelRead, SamplePredictRequest
from app.schemas.signal import UploadAnalysis

router = APIRouter()

MODULATION_INFO = {
    "8PSK": ("digital", "Phase-shift keying", "8 phases, 3 bits/symbol"),
    "AM-DSB": ("analog", "Amplitude modulation", "Double-sideband AM"),
    "AM-SSB": ("analog", "Amplitude modulation", "Single-sideband AM"),
    "BPSK": ("digital", "Phase-shift keying", "2 phases, 1 bit/symbol"),
    "CPFSK": ("digital", "Frequency-shift keying", "Continuous-phase FSK"),
    "GFSK": ("digital", "Frequency-shift keying", "Gaussian-filtered FSK"),
    "PAM4": ("digital", "Pulse-amplitude modulation", "4 amplitude levels, 2 bits/symbol"),
    "QAM16": ("digital", "Quadrature amplitude modulation", "16-point grid, 4 bits/symbol"),
    "QAM64": ("digital", "Quadrature amplitude modulation", "64-point grid, 6 bits/symbol"),
    "QPSK": ("digital", "Phase-shift keying", "4 phases, 2 bits/symbol"),
    "WBFM": ("analog", "Frequency modulation", "Wideband FM"),
}


def _model(db: Session, model_id: int | None) -> ModelRecord:
    if model_id is not None:
        rec = db.get(ModelRecord, model_id)
        if rec is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "Model not found")
        return rec
    rec = db.scalar(
        select(ModelRecord).where(ModelRecord.status == "trained").order_by(ModelRecord.trained_at.desc())
    )
    if rec is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "No trained model available")
    return rec


def _evaluation(db: Session, model_id: int) -> dict | None:
    ev = db.scalar(select(EvaluationRun).where(EvaluationRun.model_id == model_id, EvaluationRun.subset == "test")
                   .order_by(EvaluationRun.id.desc()))
    return json.loads(ev.metrics) if ev else None


def _calibration(db: Session, model_id: int) -> CalibrationRun | None:
    return db.scalar(select(CalibrationRun).where(CalibrationRun.model_id == model_id).order_by(CalibrationRun.id.desc()))


@router.get("/modulation-classes")
def modulation_classes() -> list[dict]:
    return [
        {"index": i, "name": c, "type": MODULATION_INFO[c][0], "family": MODULATION_INFO[c][1], "description": MODULATION_INFO[c][2]}
        for i, c in enumerate(RADIOML2016_CLASSES)
    ]


@router.post("/predict", dependencies=INFERENCE)
async def predict(request: Request, db: Session = Depends(get_db)) -> dict:
    """Classify a signal.

    * JSON body `{"index": int, "model_id"?: int, "dataset_id"?: int, "mc_passes"?: int}` -> dataset frame
    * multipart form `file` (+ `model_id`, `segment`, `mc_passes`)                        -> uploaded I/Q file
    """
    ctype = request.headers.get("content-type", "")
    if ctype.startswith("application/json"):
        try:
            body = await request.json()
            if not isinstance(body, dict):
                raise ValueError
        except ValueError:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "Body must be a JSON object") from None
        model_id = body.pop("model_id", None)
        try:
            payload = SamplePredictRequest(**body)
        except ValidationError as exc:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, exc.errors(include_url=False, include_input=False)) from None
        rec = _model(db, int(model_id) if model_id is not None else None)
        return {"source": "dataset", **predict_dataset_sample(db, rec, payload)}

    if ctype.startswith("multipart/form-data"):
        form = await request.form()
        upload = form.get("file")
        if upload is None or isinstance(upload, str):
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "Form field 'file' is required")
        try:
            model_id = int(form["model_id"]) if form.get("model_id") else None
            mc_passes = int(form.get("mc_passes") or 0)
        except ValueError:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "model_id and mc_passes must be integers") from None
        if not 0 <= mc_passes <= 200:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "mc_passes must be between 0 and 200")
        segment = str(form.get("segment", "false")).lower() in {"1", "true", "yes", "on"}
        rec = _model(db, model_id)
        content = await upload.read(MAX_BYTES + 1)
        return {"source": "upload", **predict_uploaded_file(db, rec, upload.filename, content, segment, mc_passes)}

    raise HTTPException(status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, "Use application/json or multipart/form-data")


router.add_api_route(
    "/analyze-signal", analyze_upload, methods=["POST"], response_model=UploadAnalysis,
    dependencies=INFERENCE, summary="Validate and analyse an uploaded I/Q file",
)


@router.get("/model-metrics")
def model_metrics(model_id: int | None = None, db: Session = Depends(get_db)) -> dict:
    rec = _model(db, model_id)
    ev = _evaluation(db, rec.id)
    return {
        "model": ModelRead.model_validate(rec).model_dump(mode="json", exclude={"history"}),
        "training_history": json.loads(rec.history) if rec.history else None,
        "test_evaluation": ev,
        "available": ev is not None,
    }


@router.get("/reliability-metrics")
def reliability_metrics(model_id: int | None = None, db: Session = Depends(get_db)) -> dict:
    rec = _model(db, model_id)
    cal = _calibration(db, rec.id)
    if cal is None:
        return {"model_id": rec.id, "calibrated": False, "calibration": None}
    return {
        "model_id": rec.id,
        "calibrated": True,
        "calibration": {
            "id": cal.id,
            "created_at": cal.created_at.isoformat(),
            "temperature": cal.temperature,
            "config": json.loads(cal.config),
            "thresholds": json.loads(cal.thresholds),
            "metrics": json.loads(cal.metrics),
        },
    }


@router.get("/snr-analysis")
def snr_analysis(model_id: int | None = None, db: Session = Depends(get_db)) -> dict:
    rec = _model(db, model_id)
    ev = _evaluation(db, rec.id)
    cal = _calibration(db, rec.id)
    by_snr = {s["snr_db"]: {"snr_db": s["snr_db"], "n": s["n"], "accuracy": s["accuracy"]} for s in (ev or {}).get("snr_accuracy", [])}
    if cal is not None:
        for g in json.loads(cal.metrics)["analysis"]["by_snr"]:
            row = by_snr.setdefault(g["snr_db"], {"snr_db": g["snr_db"], "n": g["n"], "accuracy": g["accuracy"]})
            row.update({
                "mean_raw_confidence": g["mean_raw_confidence"],
                "mean_calibrated_confidence": g["mean_calibrated_confidence"],
                "mean_entropy": g["mean_entropy"],
                "uncertain_fraction": g["uncertain_fraction"],
                "accuracy_by_level": {lv: v["accuracy"] for lv, v in g["levels"].items()},
            })
    if not by_snr:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "No evaluation results for this model")
    return {
        "model_id": rec.id,
        "calibrated": cal is not None,
        "class_snr_accuracy": (ev or {}).get("class_snr_accuracy"),
        "classes": (ev or {}).get("classes"),
        "snr": [by_snr[k] for k in sorted(by_snr)],
    }
