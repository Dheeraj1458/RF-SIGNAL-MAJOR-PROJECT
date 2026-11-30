from fastapi import APIRouter

from app.api.routes import (
    aliases,
    analysis,
    dataset_sources,
    dataset_upload,
    datasets,
    evaluations,
    health,
    models,
    pipeline,
    predictions,
    reliability,
    settings,
    signals,
    system,
)

api_router = APIRouter()
api_router.include_router(health.router, tags=["health"])
api_router.include_router(aliases.router, tags=["demo endpoints"])
api_router.include_router(system.router, prefix="/system", tags=["system"])
# upload routes first: "/datasets/upload-spec" must not be captured by "/datasets/{dataset_id}"
api_router.include_router(dataset_upload.router, prefix="/datasets", tags=["datasets"])
api_router.include_router(dataset_sources.router, tags=["training data & inputs"])
api_router.include_router(datasets.router, prefix="/datasets", tags=["datasets"])
api_router.include_router(signals.router, prefix="/signals", tags=["signals"])
api_router.include_router(analysis.router, prefix="/analysis", tags=["analysis pipeline"])
api_router.include_router(models.router, prefix="/models", tags=["models"])
api_router.include_router(evaluations.router, prefix="/evaluations", tags=["evaluations"])
api_router.include_router(reliability.router, prefix="/reliability", tags=["reliability"])
api_router.include_router(predictions.router, prefix="/predictions", tags=["prediction history"])
api_router.include_router(pipeline.router, prefix="/pipeline", tags=["dataset pipeline"])
api_router.include_router(settings.router, prefix="/settings", tags=["settings"])
