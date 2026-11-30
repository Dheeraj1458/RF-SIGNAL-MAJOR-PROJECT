from pydantic import BaseModel


class HealthResponse(BaseModel):
    status: str
    version: str
    database: bool = True
    tensorflow: bool = False


class PackageStatus(BaseModel):
    name: str
    installed: bool
    version: str | None


class DatabaseStatus(BaseModel):
    connected: bool
    backend: str
    tables: list[str]


class SystemStatus(BaseModel):
    app_name: str
    version: str
    environment: str
    python_version: str
    database: DatabaseStatus
    dataset_count: int
    model_count: int
    trained_model_count: int = 0
    calibration_count: int = 0
    prediction_count: int = 0
    ml_stack: list[PackageStatus]
