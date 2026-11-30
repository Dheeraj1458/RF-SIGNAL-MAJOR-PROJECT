from datetime import datetime

from sqlalchemy import DateTime, Float, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base, TimestampMixin


class Dataset(TimestampMixin, Base):
    """A registered RF dataset. Statistics are filled in by ingestion, read from the file."""

    __tablename__ = "datasets"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(120), unique=True, index=True)
    description: Mapped[str | None] = mapped_column(Text, default=None)
    source: Mapped[str | None] = mapped_column(String(255), default=None)
    file_path: Mapped[str | None] = mapped_column(String(500), default=None)
    file_format: Mapped[str | None] = mapped_column(String(20), default=None)
    # registered -> ingesting -> ready | error
    status: Mapped[str] = mapped_column(String(20), default="registered")
    error_message: Mapped[str | None] = mapped_column(Text, default=None)

    num_samples: Mapped[int | None] = mapped_column(Integer, default=None)
    num_classes: Mapped[int | None] = mapped_column(Integer, default=None)
    sample_length: Mapped[int | None] = mapped_column(Integer, default=None)
    snr_min_db: Mapped[float | None] = mapped_column(Float, default=None)
    snr_max_db: Mapped[float | None] = mapped_column(Float, default=None)

    statistics: Mapped[str | None] = mapped_column(Text, default=None)  # JSON, see app.data.statistics
    processed_path: Mapped[str | None] = mapped_column(String(500), default=None)
    ingested_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), default=None)
