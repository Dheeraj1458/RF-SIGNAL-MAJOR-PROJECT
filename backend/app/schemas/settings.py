"""Project settings (stored in the `settings` table; defaults in app.db.init_db.DEFAULT_SETTINGS).

Core dataset requirements (modulation_classes, sample_length) describe RadioML 2016.10a
and the model input contract; they are reported but cannot be changed through the API,
so every uploaded dataset is held to the same requirements.
"""

from typing import Annotated, Literal

from pydantic import BaseModel, Field, model_validator

Ratio = Annotated[float, Field(gt=0, lt=1)]


class AppSettings(BaseModel):
    # --- core dataset requirements (read-only) ------------------------------------
    modulation_classes: list[Annotated[str, Field(min_length=1, max_length=32)]] = Field(min_length=1, max_length=64)
    sample_length: int = Field(ge=16, le=8192)

    # --- dataset & split ----------------------------------------------------------
    split_strategy: Literal["stratified_random", "stratified_contiguous"] = "stratified_random"
    split_seed: int = Field(default=42, ge=0, le=2**31 - 1)
    train_ratio: Ratio = 0.70
    val_ratio: Ratio = 0.15
    test_ratio: Ratio = 0.15

    # --- model training -----------------------------------------------------------
    epochs: int = Field(default=40, ge=1, le=500)
    batch_size: int = Field(ge=8, le=8192)
    learning_rate: float = Field(default=1e-3, gt=0, le=1)
    patience: int = Field(default=8, ge=1, le=100)
    dropout: float = Field(default=0.5, ge=0, lt=1)
    normalization: Literal["none", "unit_energy", "max_abs"] = "unit_energy"
    train_seed: int = Field(default=42, ge=0, le=2**31 - 1)

    # --- pipeline: calibration & reliability --------------------------------------
    calibration_bins: int = Field(default=15, ge=5, le=50)
    target_high_accuracy: float = Field(default=0.90, gt=0, le=1)
    target_moderate_accuracy: float = Field(default=0.60, gt=0, le=1)
    calibration_mc_passes: int = Field(default=30, ge=0, le=200)
    calibration_mc_samples: int = Field(default=2000, ge=10, le=50000)
    export_samples_per_cell: int = Field(default=2, ge=0, le=20)

    # --- execution options (Signal Analyzer) --------------------------------------
    mc_dropout_passes: int = Field(ge=2, le=200)
    segment_long_signals: bool = False
    analysis_normalization: Literal["none", "unit_energy", "max_abs"] = "none"
    max_parallel_runs: int = Field(default=2, ge=1, le=4)  # training pipelines executing at the same time

    # legacy (kept for older databases; reliability uses validated thresholds instead)
    confidence_threshold: float = Field(default=0.7, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def consistent(self) -> "AppSettings":
        if abs(self.train_ratio + self.val_ratio + self.test_ratio - 1.0) > 1e-6:
            raise ValueError("train_ratio + val_ratio + test_ratio must equal 1.0")
        if self.target_moderate_accuracy > self.target_high_accuracy:
            raise ValueError("target_moderate_accuracy must not exceed target_high_accuracy")
        if self.calibration_mc_passes == 1:
            raise ValueError("calibration_mc_passes must be 0 (off) or >= 2")
        if self.calibration_mc_passes * self.calibration_mc_samples > 1_000_000:
            raise ValueError("calibration_mc_passes x calibration_mc_samples must not exceed 1,000,000")
        return self


EDITABLE_FIELDS = tuple(k for k in AppSettings.model_fields if k not in {"modulation_classes", "sample_length"})


class AppSettingsUpdate(BaseModel):
    """Partial update. Core dataset requirements are deliberately not accepted here."""

    model_config = {"extra": "forbid"}

    split_strategy: Literal["stratified_random", "stratified_contiguous"] | None = None
    split_seed: int | None = Field(default=None, ge=0, le=2**31 - 1)
    train_ratio: Ratio | None = None
    val_ratio: Ratio | None = None
    test_ratio: Ratio | None = None
    epochs: int | None = Field(default=None, ge=1, le=500)
    batch_size: int | None = Field(default=None, ge=8, le=8192)
    learning_rate: float | None = Field(default=None, gt=0, le=1)
    patience: int | None = Field(default=None, ge=1, le=100)
    dropout: float | None = Field(default=None, ge=0, lt=1)
    normalization: Literal["none", "unit_energy", "max_abs"] | None = None
    train_seed: int | None = Field(default=None, ge=0, le=2**31 - 1)
    calibration_bins: int | None = Field(default=None, ge=5, le=50)
    target_high_accuracy: float | None = Field(default=None, gt=0, le=1)
    target_moderate_accuracy: float | None = Field(default=None, gt=0, le=1)
    calibration_mc_passes: int | None = Field(default=None, ge=0, le=200)
    calibration_mc_samples: int | None = Field(default=None, ge=10, le=50000)
    export_samples_per_cell: int | None = Field(default=None, ge=0, le=20)
    mc_dropout_passes: int | None = Field(default=None, ge=2, le=200)
    segment_long_signals: bool | None = None
    analysis_normalization: Literal["none", "unit_energy", "max_abs"] | None = None
    max_parallel_runs: int | None = Field(default=None, ge=1, le=4)
    confidence_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
