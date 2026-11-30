import json
from pathlib import Path

import numpy as np
from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Query, Request, Response, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.security import HEAVY, INFERENCE, WRITE, audit
from app.data.ingest import SUPPORTED_INGEST_FORMATS, run_ingestion
from app.data.splits import leakage_report, make_splits
from app.data.store import (
    load_processed,
    load_split,
    remove_processed,
    resolve_dataset_file,
    save_split,
    split_path,
)
from app.db.session import get_db
from app.dsp.analysis import analyze_frame
from app.dsp.normalization import ChannelStandardizer
from app.models import Dataset, DataSplit
from app.schemas.dataset import DatasetCreate, DatasetFile, DatasetRead, SampleList, SampleRef
from app.schemas.signal import NormalizationName, SampleAnalysis
from app.schemas.split import SplitCreate, SplitRead

router = APIRouter()

RAW_EXTENSIONS = {".pkl", ".hdf5", ".h5", ".npy", ".npz", ".mat", ".csv", ".dat"}


# --------------------------------------------------------------------------- helpers
def _get(db: Session, dataset_id: int) -> Dataset:
    ds = db.get(Dataset, dataset_id)
    if ds is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Dataset not found")
    return ds


def _require_ready(ds: Dataset) -> None:
    if ds.status != "ready":
        raise HTTPException(status.HTTP_409_CONFLICT, f"Dataset is '{ds.status}', not ingested yet")


def _get_split(db: Session, dataset_id: int, split_id: int) -> DataSplit:
    sp = db.get(DataSplit, split_id)
    if sp is None or sp.dataset_id != dataset_id:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Split not found")
    return sp


# --------------------------------------------------------------------------- files & CRUD
@router.get("/files", response_model=list[DatasetFile])
def list_dataset_files(db: Session = Depends(get_db)) -> list[DatasetFile]:
    """Raw files present in DATASET_DIR (where RadioML pickles should be placed)."""
    base = get_settings().dataset_dir
    registered = {Path(p).name for p in db.scalars(select(Dataset.file_path)) if p}
    files = [
        DatasetFile(name=f.name, size_bytes=f.stat().st_size, extension=f.suffix.lower(), registered=f.name in registered)
        for f in sorted(base.iterdir())
        if f.is_file() and f.suffix.lower() in RAW_EXTENSIONS
    ] if base.is_dir() else []
    return files


@router.get("", response_model=list[DatasetRead])
def list_datasets(db: Session = Depends(get_db)) -> list[Dataset]:
    return list(db.scalars(select(Dataset).order_by(Dataset.created_at.desc())))


@router.get("/{dataset_id}", response_model=DatasetRead)
def get_dataset(dataset_id: int, db: Session = Depends(get_db)) -> Dataset:
    return _get(db, dataset_id)


@router.post("", response_model=DatasetRead, status_code=status.HTTP_201_CREATED, dependencies=WRITE)
def register_dataset(payload: DatasetCreate, db: Session = Depends(get_db)) -> Dataset:
    if db.scalar(select(Dataset).where(Dataset.name == payload.name)) is not None:
        raise HTTPException(status.HTTP_409_CONFLICT, "A dataset with this name already exists")
    data = payload.model_dump()
    if payload.file_path:
        try:
            resolved = resolve_dataset_file(payload.file_path)
        except (ValueError, FileNotFoundError) as exc:
            raise HTTPException(status.HTTP_400_BAD_REQUEST, str(exc)) from exc
        data["file_path"] = resolved.name
        data["file_format"] = data.get("file_format") or resolved.suffix.lstrip(".").lower()
    dataset = Dataset(**data)
    db.add(dataset)
    db.commit()
    db.refresh(dataset)
    return dataset


@router.delete("/{dataset_id}", status_code=status.HTTP_204_NO_CONTENT, dependencies=WRITE)
def delete_dataset(dataset_id: int, request: Request, db: Session = Depends(get_db)) -> Response:
    ds = _get(db, dataset_id)
    if ds.status in {"ingesting", "generating"}:
        raise HTTPException(status.HTTP_409_CONFLICT, f"Cannot delete while the dataset is {ds.status}")
    db.delete(ds)
    db.commit()
    remove_processed(dataset_id)  # raw file in DATASET_DIR is never touched
    audit(request, "dataset.delete", dataset_id=dataset_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


# --------------------------------------------------------------------------- ingestion & stats
@router.post("/{dataset_id}/ingest", response_model=DatasetRead, status_code=status.HTTP_202_ACCEPTED, dependencies=HEAVY)
def ingest_dataset(
    dataset_id: int, background: BackgroundTasks, request: Request, db: Session = Depends(get_db)
) -> Dataset:
    ds = _get(db, dataset_id)
    if ds.status in {"ingesting", "generating"}:
        raise HTTPException(status.HTTP_409_CONFLICT, f"Dataset is {ds.status}")
    if db.scalar(select(Dataset.id).where(Dataset.status == "ingesting")) is not None:
        # one at a time: a full RadioML load needs ~1 GB of RAM
        raise HTTPException(status.HTTP_409_CONFLICT, "Another dataset is being ingested; wait for it to finish")
    if ds.file_format not in SUPPORTED_INGEST_FORMATS:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "Only RadioML 2016.10a .pkl files can be ingested")
    try:
        resolve_dataset_file(ds.file_path or "")
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, str(exc)) from exc
    ds.status = "ingesting"
    ds.error_message = None
    db.commit()
    db.refresh(ds)
    background.add_task(run_ingestion, dataset_id)
    audit(request, "dataset.ingest", dataset_id=dataset_id)
    return ds


@router.get("/{dataset_id}/statistics")
def dataset_statistics(dataset_id: int, db: Session = Depends(get_db)) -> dict:
    ds = _get(db, dataset_id)
    _require_ready(ds)
    return json.loads(ds.statistics or "{}")


# --------------------------------------------------------------------------- sample selection
@router.get("/{dataset_id}/samples", response_model=SampleList)
def list_samples(
    dataset_id: int,
    modulation: str | None = None,
    snr_db: int | None = None,
    split_id: int | None = None,
    subset: str | None = Query(default=None, pattern="^(train|val|test)$"),
    offset: int = Query(default=0, ge=0),
    limit: int = Query(default=50, ge=1, le=500),
    db: Session = Depends(get_db),
) -> SampleList:
    ds = _get(db, dataset_id)
    _require_ready(ds)
    p = load_processed(dataset_id)

    mask = np.ones(p.labels.shape[0], dtype=bool)
    if modulation is not None:
        if modulation not in p.classes:
            raise HTTPException(status.HTTP_400_BAD_REQUEST, f"Unknown modulation '{modulation}'")
        mask &= p.labels == p.classes.index(modulation)
    if snr_db is not None:
        mask &= p.snrs == snr_db
    if subset is not None:
        if split_id is None:
            raise HTTPException(status.HTTP_400_BAD_REQUEST, "subset requires split_id")
        _get_split(db, dataset_id, split_id)
        member = np.zeros_like(mask)
        member[load_split(dataset_id, split_id)[subset]] = True
        mask &= member

    idx = np.flatnonzero(mask)
    page = idx[offset : offset + limit]
    return SampleList(
        total=int(idx.size),
        offset=offset,
        items=[SampleRef(index=int(i), modulation=p.classes[int(p.labels[i])], snr_db=int(p.snrs[i])) for i in page],
    )


@router.get("/{dataset_id}/samples/{index}", response_model=SampleAnalysis, dependencies=INFERENCE)
def analyze_sample(
    dataset_id: int,
    index: int,
    normalization: NormalizationName = "none",
    psd_nperseg: int = Query(default=64, ge=8, le=1024),
    spec_nperseg: int = Query(default=16, ge=4, le=256),
    db: Session = Depends(get_db),
) -> SampleAnalysis:
    ds = _get(db, dataset_id)
    _require_ready(ds)
    p = load_processed(dataset_id)
    if not 0 <= index < p.X.shape[0]:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Sample index out of range")
    frame = np.asarray(p.X[index])
    return SampleAnalysis(
        dataset_id=dataset_id,
        index=index,
        modulation=p.classes[int(p.labels[index])],
        snr_db=int(p.snrs[index]),
        analysis=analyze_frame(frame, normalization, psd_nperseg, spec_nperseg),
    )


# --------------------------------------------------------------------------- splits
@router.get("/{dataset_id}/splits", response_model=list[SplitRead])
def list_splits(dataset_id: int, db: Session = Depends(get_db)) -> list[DataSplit]:
    _get(db, dataset_id)
    return list(db.scalars(select(DataSplit).where(DataSplit.dataset_id == dataset_id).order_by(DataSplit.id)))


@router.post("/{dataset_id}/splits", response_model=SplitRead, status_code=status.HTTP_201_CREATED, dependencies=HEAVY)
def create_split(dataset_id: int, payload: SplitCreate, db: Session = Depends(get_db)) -> DataSplit:
    ds = _get(db, dataset_id)
    _require_ready(ds)
    p = load_processed(dataset_id)

    ratios = (payload.train_ratio, payload.val_ratio, payload.test_ratio)
    splits = make_splits(p.labels, p.snrs, ratios, payload.seed, payload.strategy)
    report = leakage_report(p.X, splits)
    # Dataset-level normalisation statistics: fitted on TRAIN frames only.
    standardizer = ChannelStandardizer().fit(p.X, indices=splits["train"])

    record = DataSplit(
        dataset_id=dataset_id,
        name=payload.name or f"{payload.strategy} · seed {payload.seed}",
        strategy=payload.strategy,
        seed=payload.seed,
        train_ratio=ratios[0],
        val_ratio=ratios[1],
        test_ratio=ratios[2],
        train_count=int(splits["train"].size),
        val_count=int(splits["val"].size),
        test_count=int(splits["test"].size),
        leakage_report=json.dumps(report),
        normalization_stats=json.dumps(standardizer.to_dict()),
        file_path="",
    )
    db.add(record)
    db.flush()  # assigns record.id
    record.file_path = str(save_split(dataset_id, record.id, splits))
    db.commit()
    db.refresh(record)
    return record


@router.delete("/{dataset_id}/splits/{split_id}", status_code=status.HTTP_204_NO_CONTENT, dependencies=WRITE)
def delete_split(dataset_id: int, split_id: int, db: Session = Depends(get_db)) -> Response:
    sp = _get_split(db, dataset_id, split_id)
    db.delete(sp)
    db.commit()
    split_path(dataset_id, split_id).unlink(missing_ok=True)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
