from fastapi import APIRouter, Depends
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.session import get_db
from app.models import EvaluationRun
from app.schemas.evaluation import EvaluationRead

router = APIRouter()


@router.get("", response_model=list[EvaluationRead])
def list_evaluations(model_id: int | None = None, db: Session = Depends(get_db)) -> list[EvaluationRun]:
    """Stored evaluation results. Empty until real evaluations are run (Stage 3+)."""
    q = select(EvaluationRun).order_by(EvaluationRun.created_at.desc())
    if model_id is not None:
        q = q.where(EvaluationRun.model_id == model_id)
    return list(db.scalars(q))
