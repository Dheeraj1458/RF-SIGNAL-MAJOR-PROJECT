from sqlalchemy import Boolean, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base, TimestampMixin


class PredictionRecord(TimestampMixin, Base):
    """One classification performed through the API.

    Stores outcome, confidence, uncertainty and reliability plus light signal
    metadata. Signal samples are NOT stored: dataset frames are referenced by
    (dataset_id, sample_index); uploads keep only a sanitised filename and size.
    """

    __tablename__ = "predictions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    model_id: Mapped[int | None] = mapped_column(ForeignKey("models.id", ondelete="SET NULL"), index=True)
    model_name: Mapped[str] = mapped_column(String(120))
    source: Mapped[str] = mapped_column(String(10))  # dataset | upload

    # signal metadata (where available)
    dataset_id: Mapped[int | None] = mapped_column(Integer, default=None)
    sample_index: Mapped[int | None] = mapped_column(Integer, default=None)
    split_subset: Mapped[str | None] = mapped_column(String(10), default=None)
    filename: Mapped[str | None] = mapped_column(String(120), default=None)
    n_samples: Mapped[int | None] = mapped_column(Integer, default=None)
    n_windows: Mapped[int | None] = mapped_column(Integer, default=None)
    snr_db: Mapped[int | None] = mapped_column(Integer, default=None)
    true_class: Mapped[str | None] = mapped_column(String(20), default=None)
    correct: Mapped[bool | None] = mapped_column(Boolean, default=None)

    # outcome
    predicted_class: Mapped[str] = mapped_column(String(20), index=True)
    confidence: Mapped[float] = mapped_column(Float)  # raw softmax
    calibrated_confidence: Mapped[float | None] = mapped_column(Float, default=None)
    entropy_normalized: Mapped[float] = mapped_column(Float)
    margin: Mapped[float] = mapped_column(Float)
    mutual_information: Mapped[float | None] = mapped_column(Float, default=None)
    mc_passes: Mapped[int | None] = mapped_column(Integer, default=None)
    reliability_level: Mapped[str] = mapped_column(String(12), index=True)
    calibration_id: Mapped[int | None] = mapped_column(Integer, default=None)
    top3: Mapped[str] = mapped_column(Text)  # JSON [{class, probability}]
    # Full results of the run (nullable so rows from before this column existed stay valid).
    probabilities: Mapped[str | None] = mapped_column(Text, default=None)  # JSON [{class, probability}] x all classes
    reliability_detail: Mapped[str | None] = mapped_column(Text, default=None)  # JSON: assess() output
    input_info: Mapped[str | None] = mapped_column(Text, default=None)  # JSON: layout, windows, preprocessing
