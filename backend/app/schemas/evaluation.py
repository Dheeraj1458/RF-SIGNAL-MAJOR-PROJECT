import json
from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, field_validator


class EvaluationRead(BaseModel):
    model_config = ConfigDict(from_attributes=True, protected_namespaces=())

    id: int
    model_id: int
    split_id: int | None
    subset: str
    metrics: dict[str, Any]
    notes: str | None
    created_at: datetime

    @field_validator("metrics", mode="before")
    @classmethod
    def parse_json(cls, v: Any) -> Any:
        return json.loads(v) if isinstance(v, str) else v
