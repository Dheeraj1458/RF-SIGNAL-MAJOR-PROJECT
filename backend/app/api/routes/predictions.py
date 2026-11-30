import json
from datetime import datetime
from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Path, Query, Request, Response, status
from pydantic import BaseModel, ConfigDict, field_validator
from sqlalchemy import Integer, cast, delete, func, or_, select
from sqlalchemy.orm import Session

from app.core.security import WRITE, audit
from app.db.session import get_db
from app.models import ModelRecord, PredictionRecord
from app.services.history import run_to_csv, run_to_dict, to_csv

router = APIRouter()


class PredictionRead(BaseModel):
    model_config = ConfigDict(from_attributes=True, protected_namespaces=())

    id: int
    created_at: datetime
    model_id: int | None
    model_name: str
    source: str
    dataset_id: int | None
    sample_index: int | None
    split_subset: str | None
    filename: str | None
    n_samples: int | None
    n_windows: int | None
    snr_db: int | None
    true_class: str | None
    correct: bool | None
    predicted_class: str
    confidence: float
    calibrated_confidence: float | None
    entropy_normalized: float
    margin: float
    mutual_information: float | None
    mc_passes: int | None
    reliability_level: str
    calibration_id: int | None
    top3: list[dict[str, Any]]

    @field_validator("top3", mode="before")
    @classmethod
    def parse(cls, v: Any) -> Any:
        return json.loads(v) if isinstance(v, str) else v


class PredictionPage(BaseModel):
    total: int
    offset: int
    items: list[PredictionRead]


Level = Query(default=None, pattern="^(high|moderate|low|unavailable)$")
Source = Query(default=None, pattern="^(dataset|upload)$")
Modulation = Query(default=None, min_length=1, max_length=20)
Search = Query(default=None, max_length=100, description="matches run id, class, file name or model name")
RunId = Path(ge=1, le=2**63 - 1, description="run (prediction) id")


def _filtered(
    model_id: int | None = None,
    level: str | None = None,
    source: str | None = None,
    modulation: str | None = None,
    q: str | None = None,
):
    stmt = select(PredictionRecord)
    if model_id is not None:
        stmt = stmt.where(PredictionRecord.model_id == model_id)
    if level is not None:
        stmt = stmt.where(PredictionRecord.reliability_level == level)
    if source is not None:
        stmt = stmt.where(PredictionRecord.source == source)
    if modulation is not None:
        stmt = stmt.where(PredictionRecord.predicted_class == modulation)
    if q and q.strip():
        term = q.strip()
        like = "%" + term.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"
        conds = [
            PredictionRecord.predicted_class.ilike(like, escape="\\"),
            PredictionRecord.true_class.ilike(like, escape="\\"),
            PredictionRecord.filename.ilike(like, escape="\\"),
            PredictionRecord.model_name.ilike(like, escape="\\"),
        ]
        digits = term.upper().removeprefix("RUN-").lstrip("#")
        if digits.isdigit() and len(digits) <= 18:
            conds.append(PredictionRecord.id == int(digits))
        stmt = stmt.where(or_(*conds))
    return stmt


def _get_run(db: Session, run_id: int) -> PredictionRecord:
    row = db.get(PredictionRecord, run_id)
    if row is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"Run {run_id} not found")
    return row


@router.get("", response_model=PredictionPage)
def list_predictions(
    model_id: int | None = None,
    level: str | None = Level,
    source: str | None = Source,
    modulation: str | None = Modulation,
    q: str | None = Search,
    sort: Literal["date", "confidence"] = "date",
    order: Literal["asc", "desc"] = "desc",
    offset: int = Query(default=0, ge=0),
    limit: int = Query(default=50, ge=1, le=500),
    db: Session = Depends(get_db),
) -> dict:
    stmt = _filtered(model_id, level, source, modulation, q)
    total = db.scalar(select(func.count()).select_from(stmt.subquery())) or 0
    col = PredictionRecord.confidence if sort == "confidence" else PredictionRecord.created_at
    primary = col.asc() if order == "asc" else col.desc()
    tiebreak = PredictionRecord.id.asc() if order == "asc" else PredictionRecord.id.desc()
    rows = db.scalars(stmt.order_by(primary, tiebreak).offset(offset).limit(limit)).all()
    return {"total": total, "offset": offset, "items": rows}


@router.get("/summary")
def prediction_summary(model_id: int | None = None, db: Session = Depends(get_db)) -> dict:
    sub = _filtered(model_id).subquery()
    by_level = dict(db.execute(select(sub.c.reliability_level, func.count()).group_by(sub.c.reliability_level)).all())
    by_class = dict(db.execute(select(sub.c.predicted_class, func.count()).group_by(sub.c.predicted_class)).all())
    labelled = db.execute(
        select(func.count(), func.sum(cast(sub.c.correct, Integer))).where(sub.c.correct.is_not(None))
    ).one()
    means = db.execute(select(func.avg(sub.c.confidence), func.avg(sub.c.calibrated_confidence))).one()
    return {
        "mean_confidence": float(means[0]) if means[0] is not None else None,
        "mean_calibrated_confidence": float(means[1]) if means[1] is not None else None,
        "total": sum(by_level.values()),
        "by_reliability_level": by_level,
        "by_predicted_class": by_class,
        "labelled": int(labelled[0] or 0),
        "labelled_correct": int(labelled[1] or 0),
    }


@router.get("/export.csv")
def export_predictions(
    model_id: int | None = None,
    level: str | None = Level,
    source: str | None = Source,
    modulation: str | None = Modulation,
    q: str | None = Search,
    db: Session = Depends(get_db),
) -> Response:
    rows = db.scalars(_filtered(model_id, level, source, modulation, q).order_by(PredictionRecord.id)).all()
    return Response(
        content=to_csv(rows),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="prediction_history.csv"'},
    )


@router.get("/{run_id}")
def get_run(run_id: int = RunId, db: Session = Depends(get_db)) -> dict:
    """Full details of one run (probability distribution, reliability, input information)."""
    row = _get_run(db, run_id)
    return run_to_dict(row, db.get(ModelRecord, row.model_id) if row.model_id else None)


@router.get("/{run_id}/download")
def download_run(
    run_id: int = RunId,
    format: Literal["json", "csv"] = "json",  # noqa: A002
    db: Session = Depends(get_db),
) -> Response:
    """Download ONLY this run, as JSON or CSV."""
    row = _get_run(db, run_id)
    model = db.get(ModelRecord, row.model_id) if row.model_id else None
    name = f"run_{row.id:06d}"
    if format == "csv":
        return Response(content=run_to_csv(row, model), media_type="text/csv; charset=utf-8",
                        headers={"Content-Disposition": f'attachment; filename="{name}.csv"'})
    return Response(content=json.dumps(run_to_dict(row, model), indent=2), media_type="application/json",
                    headers={"Content-Disposition": f'attachment; filename="{name}.json"'})


@router.delete("/{run_id}", status_code=status.HTTP_204_NO_CONTENT, dependencies=WRITE)
def delete_prediction(run_id: int = RunId, db: Session = Depends(get_db)) -> Response:
    db.delete(_get_run(db, run_id))
    db.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.delete("", dependencies=WRITE)
def clear_predictions(request: Request, model_id: int | None = None, db: Session = Depends(get_db)) -> dict:
    stmt = delete(PredictionRecord)
    if model_id is not None:
        stmt = stmt.where(PredictionRecord.model_id == model_id)
    n = db.execute(stmt).rowcount
    db.commit()
    audit(request, "predictions.clear", model_id=model_id, deleted=n)
    return {"deleted": n}
