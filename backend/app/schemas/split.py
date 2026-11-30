import json
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class SplitCreate(BaseModel):
    name: str | None = Field(default=None, max_length=120)
    strategy: Literal["stratified_random", "stratified_contiguous"] = "stratified_random"
    seed: int = Field(default=42, ge=0, le=2**31 - 1)
    train_ratio: float = Field(default=0.7, gt=0, lt=1)
    val_ratio: float = Field(default=0.15, gt=0, lt=1)
    test_ratio: float = Field(default=0.15, gt=0, lt=1)

    @model_validator(mode="after")
    def ratios_sum_to_one(self) -> "SplitCreate":
        total = self.train_ratio + self.val_ratio + self.test_ratio
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"train_ratio + val_ratio + test_ratio must equal 1.0 (got {total:.4f})")
        return self


class SplitRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    dataset_id: int
    name: str
    strategy: str
    seed: int
    train_ratio: float
    val_ratio: float
    test_ratio: float
    train_count: int
    val_count: int
    test_count: int
    leakage_report: dict[str, Any]
    normalization_stats: dict[str, Any]
    created_at: datetime

    @field_validator("leakage_report", "normalization_stats", mode="before")
    @classmethod
    def parse_json(cls, v: Any) -> Any:
        return json.loads(v) if isinstance(v, str) else v
