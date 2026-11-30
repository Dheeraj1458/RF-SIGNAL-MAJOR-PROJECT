from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field


class DatasetBase(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    description: str | None = None
    source: str | None = Field(default=None, max_length=255)
    file_path: str | None = Field(default=None, max_length=500)
    file_format: str | None = Field(default=None, max_length=20)


class DatasetCreate(DatasetBase):
    pass


class DatasetRead(DatasetBase):
    model_config = ConfigDict(from_attributes=True)

    id: int
    status: str
    error_message: str | None
    num_samples: int | None
    num_classes: int | None
    sample_length: int | None
    snr_min_db: float | None
    snr_max_db: float | None
    ingested_at: datetime | None
    created_at: datetime
    updated_at: datetime


class DatasetFile(BaseModel):
    name: str
    size_bytes: int
    extension: str
    registered: bool


class SampleRef(BaseModel):
    index: int
    modulation: str
    snr_db: int


class SampleList(BaseModel):
    total: int
    offset: int
    items: list[SampleRef]
