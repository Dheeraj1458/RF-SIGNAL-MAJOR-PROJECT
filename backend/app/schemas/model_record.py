import json
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class ModelRead(BaseModel):
    model_config = ConfigDict(from_attributes=True, protected_namespaces=())

    id: int
    name: str
    architecture: str
    version: str
    status: str
    file_path: str | None
    notes: str | None
    dataset_id: int | None
    split_id: int | None = None
    config: dict[str, Any] | None = None
    progress: dict[str, Any] | None = None
    history: dict[str, list[float]] | None = None
    summary: dict[str, Any] | None = None
    error_message: str | None = None
    input_length: int | None = None
    num_classes: int | None = None
    best_epoch: int | None = None
    training_seconds: float | None = None
    trained_at: datetime | None = None
    created_at: datetime
    updated_at: datetime

    @field_validator("config", "progress", "history", "summary", mode="before")
    @classmethod
    def parse_json(cls, v: Any) -> Any:
        return json.loads(v) if isinstance(v, str) else v

    @field_validator("file_path", mode="before")
    @classmethod
    def basename_only(cls, v: Any) -> Any:
        return v.replace("\\", "/").rsplit("/", 1)[-1] if isinstance(v, str) else v


class TrainRequest(BaseModel):
    dataset_id: int
    split_id: int
    name: str | None = Field(default=None, max_length=120)
    epochs: int = Field(default=40, ge=1, le=500)
    batch_size: int = Field(default=256, ge=8, le=4096)
    learning_rate: float = Field(default=1e-3, gt=0, le=1)
    patience: int = Field(default=8, ge=1, le=100)
    dropout: float = Field(default=0.5, ge=0, lt=1)
    seed: int = Field(default=42, ge=0, le=2**31 - 1)
    normalization: Literal["none", "unit_energy", "max_abs"] = "unit_energy"


class RuntimeInfo(BaseModel):
    tensorflow_available: bool
    tensorflow_version: str | None
    python_version: str
    reason: str | None
    training_in_progress: bool


class ClassProbability(BaseModel):
    model_config = ConfigDict(populate_by_name=True)
    class_: str = Field(alias="class", serialization_alias="class")
    probability: float


class RankedClass(ClassProbability):
    rank: int


class Prediction(BaseModel):
    model_config = ConfigDict(populate_by_name=True)
    predicted_class: str
    predicted_index: int
    confidence: float
    top_k: list[RankedClass]
    probabilities: list[ClassProbability]


class SamplePredictRequest(BaseModel):
    dataset_id: int | None = None  # defaults to the model's training dataset
    index: int = Field(ge=0)
    mc_passes: int = Field(default=0, ge=0, le=200)  # 0 = no Monte-Carlo dropout


class SamplePrediction(BaseModel):
    model_id: int
    dataset_id: int
    index: int
    true_class: str
    snr_db: int
    correct: bool
    split_subset: Literal["train", "val", "test"] | None
    warning: str | None
    prediction: Prediction
    reliability: dict[str, Any]
    history_id: int | None = None


class WindowPrediction(BaseModel):
    window: int
    start_sample: int
    predicted_class: str
    confidence: float


class UploadPrediction(BaseModel):
    model_id: int
    filename: str
    layout: str
    n_samples: int
    n_windows: int
    discarded_samples: int
    aggregation: str | None
    preprocessing: dict[str, Any]
    notes: list[str]
    prediction: Prediction
    reliability: dict[str, Any]
    history_id: int | None = None
    windows: list[WindowPrediction]
