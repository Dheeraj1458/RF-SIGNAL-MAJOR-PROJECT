import json
from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class CalibrationRequest(BaseModel):
    n_bins: int = Field(default=15, ge=5, le=50)
    target_high_accuracy: float = Field(default=0.90, gt=0, le=1)
    target_moderate_accuracy: float = Field(default=0.60, gt=0, le=1)
    margin_high: float = Field(default=0.20, ge=0, le=1)
    entropy_low: float = Field(default=0.80, gt=0, le=1)
    mutual_info_low: float = Field(default=0.10, gt=0, le=5)
    min_count: int = Field(default=50, ge=1, le=100000)
    mc_passes: int = Field(default=0, ge=0, le=200)
    mc_samples: int = Field(default=2000, ge=10, le=50000)
    seed: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def ordered_targets(self) -> "CalibrationRequest":
        if self.target_moderate_accuracy > self.target_high_accuracy:
            raise ValueError("target_moderate_accuracy must not exceed target_high_accuracy")
        if self.mc_passes == 1:
            raise ValueError("mc_passes must be 0 (off) or >= 2")
        if self.mc_passes * self.mc_samples > 1_000_000:
            raise ValueError("mc_passes x mc_samples must not exceed 1,000,000 forward passes")
        return self


class CalibrationRead(BaseModel):
    model_config = ConfigDict(from_attributes=True, protected_namespaces=())

    id: int
    model_id: int
    temperature: float
    config: dict[str, Any]
    thresholds: dict[str, Any]
    metrics: dict[str, Any]
    created_at: datetime

    @field_validator("config", "thresholds", "metrics", mode="before")
    @classmethod
    def parse_json(cls, v: Any) -> Any:
        return json.loads(v) if isinstance(v, str) else v


class AssessRequest(BaseModel):
    probabilities: list[float] = Field(min_length=2, max_length=1000)

    @field_validator("probabilities")
    @classmethod
    def is_distribution(cls, v: list[float]) -> list[float]:
        if any(p < 0 for p in v) or abs(sum(v) - 1.0) > 1e-3:
            raise ValueError("probabilities must be non-negative and sum to 1")
        return v
