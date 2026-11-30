from sqlalchemy import ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base, TimestampMixin


class EvaluationRun(TimestampMixin, Base):
    """Results of evaluating a model on a split. Only written by real evaluation code (Stage 3+)."""

    __tablename__ = "evaluation_runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    model_id: Mapped[int] = mapped_column(ForeignKey("models.id", ondelete="CASCADE"), index=True)
    split_id: Mapped[int | None] = mapped_column(ForeignKey("data_splits.id", ondelete="SET NULL"), default=None)
    subset: Mapped[str] = mapped_column(String(10), default="test")  # train | val | test
    metrics: Mapped[str] = mapped_column(Text)  # JSON
    notes: Mapped[str | None] = mapped_column(Text, default=None)
