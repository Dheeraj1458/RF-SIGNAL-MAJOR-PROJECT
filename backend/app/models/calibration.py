from sqlalchemy import Float, ForeignKey, Integer, Text
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base, TimestampMixin


class CalibrationRun(TimestampMixin, Base):
    """Temperature scaling + validated reliability thresholds for one model.

    Fitted on the model's validation split; evaluated on its test split.
    The most recent run is applied to new predictions.
    """

    __tablename__ = "calibration_runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    model_id: Mapped[int] = mapped_column(ForeignKey("models.id", ondelete="CASCADE"), index=True)
    temperature: Mapped[float] = mapped_column(Float)
    config: Mapped[str] = mapped_column(Text)  # JSON request (bins, targets, MC settings)
    thresholds: Mapped[str] = mapped_column(Text)  # JSON, see app.reliability.thresholds
    metrics: Mapped[str] = mapped_column(Text)  # JSON: calibration reports + condition analysis
