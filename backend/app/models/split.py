from sqlalchemy import Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base, TimestampMixin


class DataSplit(TimestampMixin, Base):
    """A persisted train/val/test partition of an ingested dataset."""

    __tablename__ = "data_splits"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    dataset_id: Mapped[int] = mapped_column(ForeignKey("datasets.id", ondelete="CASCADE"), index=True)
    name: Mapped[str] = mapped_column(String(120))
    strategy: Mapped[str] = mapped_column(String(40))
    seed: Mapped[int] = mapped_column(Integer)

    train_ratio: Mapped[float] = mapped_column(Float)
    val_ratio: Mapped[float] = mapped_column(Float)
    test_ratio: Mapped[float] = mapped_column(Float)
    train_count: Mapped[int] = mapped_column(Integer)
    val_count: Mapped[int] = mapped_column(Integer)
    test_count: Mapped[int] = mapped_column(Integer)

    leakage_report: Mapped[str] = mapped_column(Text)  # JSON
    normalization_stats: Mapped[str] = mapped_column(Text)  # JSON, fitted on train only
    file_path: Mapped[str] = mapped_column(String(500))
