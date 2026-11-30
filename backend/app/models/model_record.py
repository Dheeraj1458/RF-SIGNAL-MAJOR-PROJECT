from datetime import datetime

from sqlalchemy import DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base, TimestampMixin


class ModelRecord(TimestampMixin, Base):
    """A classifier. status: queued -> training -> trained | failed | cancelled.

    Only a model whose training finished and whose artifacts were saved is ever
    marked `trained`.
    """

    __tablename__ = "models"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(120), index=True)
    architecture: Mapped[str] = mapped_column(String(60))
    version: Mapped[str] = mapped_column(String(30), default="0.1.0")
    status: Mapped[str] = mapped_column(String(20), default="untrained")
    file_path: Mapped[str | None] = mapped_column(String(500), default=None)
    notes: Mapped[str | None] = mapped_column(Text, default=None)
    dataset_id: Mapped[int | None] = mapped_column(
        ForeignKey("datasets.id", ondelete="SET NULL"), default=None
    )
    split_id: Mapped[int | None] = mapped_column(
        ForeignKey("data_splits.id", ondelete="SET NULL"), default=None
    )

    config: Mapped[str | None] = mapped_column(Text, default=None)  # JSON TrainConfig
    progress: Mapped[str | None] = mapped_column(Text, default=None)  # JSON {epoch, epochs, phase}
    history: Mapped[str | None] = mapped_column(Text, default=None)  # JSON per-epoch metrics
    summary: Mapped[str | None] = mapped_column(Text, default=None)  # JSON headline test metrics
    error_message: Mapped[str | None] = mapped_column(Text, default=None)

    input_length: Mapped[int | None] = mapped_column(Integer, default=None)
    num_classes: Mapped[int | None] = mapped_column(Integer, default=None)
    best_epoch: Mapped[int | None] = mapped_column(Integer, default=None)
    training_seconds: Mapped[float | None] = mapped_column(Float, default=None)
    trained_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), default=None)
