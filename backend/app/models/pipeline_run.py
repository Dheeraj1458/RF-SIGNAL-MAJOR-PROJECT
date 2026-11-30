from datetime import datetime

from sqlalchemy import DateTime, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base, TimestampMixin


class PipelineRun(TimestampMixin, Base):
    """One end-to-end dataset pipeline execution (ingest -> split -> train -> evaluate -> calibrate -> results)."""

    __tablename__ = "pipeline_runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    dataset_id: Mapped[int | None] = mapped_column(ForeignKey("datasets.id", ondelete="SET NULL"), index=True)
    status: Mapped[str] = mapped_column(String(12), default="queued")  # queued|running|completed|failed|cancelled
    current_stage: Mapped[int] = mapped_column(Integer, default=0)
    progress: Mapped[int] = mapped_column(Integer, default=0)
    stages: Mapped[str] = mapped_column(Text)  # JSON [{key, label, status, started_at, finished_at, duration_ms, summary, error}]
    detail: Mapped[str | None] = mapped_column(Text, default=None)  # JSON live detail (e.g. epoch progress)
    config: Mapped[str] = mapped_column(Text)  # JSON settings snapshot used for this run
    split_id: Mapped[int | None] = mapped_column(Integer, default=None)
    model_id: Mapped[int | None] = mapped_column(Integer, default=None)
    calibration_id: Mapped[int | None] = mapped_column(Integer, default=None)
    summary: Mapped[str | None] = mapped_column(Text, default=None)  # JSON headline results
    error_message: Mapped[str | None] = mapped_column(Text, default=None)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), default=None)
