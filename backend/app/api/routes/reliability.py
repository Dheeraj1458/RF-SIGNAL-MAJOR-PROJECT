from fastapi import APIRouter, Depends, HTTPException, Request, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.security import HEAVY, INFERENCE, audit
from app.db.session import get_db
from app.ml.runtime import MLUnavailableError
from app.models import CalibrationRun, ModelRecord
from app.reliability.assessment import assess
from app.reliability.service import CalibrationConfig, latest_calibration, run_calibration
from app.reliability.thresholds import ThresholdConfig
from app.schemas.reliability import AssessRequest, CalibrationRead, CalibrationRequest

router = APIRouter()


def _trained(db: Session, model_id: int) -> ModelRecord:
    rec = db.get(ModelRecord, model_id)
    if rec is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Model not found")
    if rec.status != "trained":
        raise HTTPException(status.HTTP_409_CONFLICT, f"Model is '{rec.status}', not trained")
    return rec


@router.post(
    "/models/{model_id}/calibrate", response_model=CalibrationRead, status_code=status.HTTP_201_CREATED, dependencies=HEAVY
)
def calibrate(model_id: int, payload: CalibrationRequest, request: Request, db: Session = Depends(get_db)) -> CalibrationRun:
    """Fit temperature + thresholds on the validation split; report on the test split."""
    rec = _trained(db, model_id)
    if rec.dataset_id is None or rec.split_id is None:
        raise HTTPException(status.HTTP_409_CONFLICT, "Model's dataset or split no longer exists")
    cfg = CalibrationConfig(
        n_bins=payload.n_bins,
        thresholds=ThresholdConfig(
            target_high_accuracy=payload.target_high_accuracy,
            target_moderate_accuracy=payload.target_moderate_accuracy,
            margin_high=payload.margin_high,
            entropy_low=payload.entropy_low,
            mutual_info_low=payload.mutual_info_low,
            min_count=payload.min_count,
        ),
        mc_passes=payload.mc_passes,
        mc_samples=payload.mc_samples,
        seed=payload.seed,
    )
    audit(request, "model.calibrate", model_id=model_id, mc_passes=payload.mc_passes)
    try:
        return run_calibration(db, rec, cfg)
    except MLUnavailableError as exc:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from exc


@router.get("/models/{model_id}/calibration", response_model=CalibrationRead)
def get_latest_calibration(model_id: int, db: Session = Depends(get_db)) -> CalibrationRun:
    run = db.scalar(
        select(CalibrationRun).where(CalibrationRun.model_id == model_id).order_by(CalibrationRun.id.desc())
    )
    if run is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Model has not been calibrated")
    return run


@router.get("/models/{model_id}/calibrations", response_model=list[CalibrationRead])
def list_calibrations(model_id: int, db: Session = Depends(get_db)) -> list[CalibrationRun]:
    return list(
        db.scalars(select(CalibrationRun).where(CalibrationRun.model_id == model_id).order_by(CalibrationRun.id.desc()))
    )


@router.post("/models/{model_id}/assess", dependencies=INFERENCE)
def assess_probabilities(model_id: int, payload: AssessRequest, db: Session = Depends(get_db)) -> dict:
    """Reliability assessment of an arbitrary probability vector with the model's latest calibration."""
    rec = _trained(db, model_id)
    if rec.num_classes and len(payload.probabilities) != rec.num_classes:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, f"Expected {rec.num_classes} probabilities")
    return assess(payload.probabilities, latest_calibration(db, model_id))
