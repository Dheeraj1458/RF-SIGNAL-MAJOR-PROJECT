import platform
from importlib import metadata

from fastapi import APIRouter, Depends
from sqlalchemy import func, inspect, select, text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app import __version__
from app.core.config import get_settings
from app.db.session import engine, get_db
from app.models import CalibrationRun, Dataset, ModelRecord, PredictionRecord
from app.schemas.system import DatabaseStatus, PackageStatus, SystemStatus

router = APIRouter()

# Distribution names checked via package metadata (no heavy imports such as TensorFlow).
ML_PACKAGES = ["numpy", "scipy", "scikit-learn", "tensorflow"]


def _package_status(name: str) -> PackageStatus:
    try:
        return PackageStatus(name=name, installed=True, version=metadata.version(name))
    except metadata.PackageNotFoundError:
        return PackageStatus(name=name, installed=False, version=None)


@router.get("/status", response_model=SystemStatus)
def system_status(db: Session = Depends(get_db)) -> SystemStatus:
    settings = get_settings()
    try:
        db.execute(text("SELECT 1"))
        tables = sorted(inspect(engine).get_table_names())
        dataset_count = db.scalar(select(func.count()).select_from(Dataset)) or 0
        model_count = db.scalar(select(func.count()).select_from(ModelRecord)) or 0
        trained = db.scalar(select(func.count()).select_from(ModelRecord).where(ModelRecord.status == "trained")) or 0
        calibrations = db.scalar(select(func.count()).select_from(CalibrationRun)) or 0
        predictions = db.scalar(select(func.count()).select_from(PredictionRecord)) or 0
        connected = True
    except SQLAlchemyError:
        tables, dataset_count, model_count, connected = [], 0, 0, False
        trained = calibrations = predictions = 0

    return SystemStatus(
        app_name=settings.app_name,
        version=__version__,
        environment=settings.app_env,
        python_version=platform.python_version(),
        database=DatabaseStatus(
            connected=connected,
            backend=engine.url.get_backend_name(),
            tables=tables,
        ),
        dataset_count=dataset_count,
        model_count=model_count,
        trained_model_count=trained,
        calibration_count=calibrations,
        prediction_count=predictions,
        ml_stack=[_package_status(name) for name in ML_PACKAGES],
    )
