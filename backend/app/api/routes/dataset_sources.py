"""Training-data sources and the input-signal library.

POST /api/datasets/generate   synthetic RadioML-format dataset (background job, status "generating")
POST /api/datasets/combine    merge several ingested datasets into one training dataset (background)
GET  /api/samples             input-signal library: exported test frames + generated inputs
POST /api/samples/generate    generate held-out input signals (different seed) as .npy / .csv files
GET  /api/samples/{group}/{file}   download one input file
"""

from __future__ import annotations

import csv
import hashlib
import logging
import re
from datetime import datetime, timezone

import numpy as np
from fastapi import APIRouter, BackgroundTasks, HTTPException, Request, status
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, model_validator
from sqlalchemy import select

from app.core.config import get_settings
from app.core.security import HEAVY, INFERENCE, audit
from app.data.radioml import RADIOML2016_CLASSES
from app.data.store import load_processed
from app.data.synthetic import ChannelConfig, GeneratorConfig, generate_dataset, generate_frames, write_radioml_pickle
from app.data.uploads import parse_signal_file
from app.db.session import SessionLocal
from app.models import Dataset
from app.schemas.dataset import DatasetRead

router = APIRouter()
log = logging.getLogger(__name__)


class ChannelIn(BaseModel):
    timing_offset: bool = True
    multipath: bool = True
    cfo_max: float = Field(default=0.005, ge=0, le=0.05)
    phase_offset: bool = True


class GenerateDatasetIn(BaseModel):
    name: str | None = Field(default=None, max_length=120)
    frames_per_cell: int = Field(default=500, ge=10, le=2000)
    snr_min: int = Field(default=-20, ge=-30, le=40)
    snr_max: int = Field(default=18, ge=-30, le=40)
    snr_step: int = Field(default=2, ge=1, le=20)
    seed: int = Field(default=2024, ge=0, le=2**31 - 1)
    channel: ChannelIn = ChannelIn()

    @model_validator(mode="after")
    def check(self) -> "GenerateDatasetIn":
        if self.snr_max < self.snr_min:
            raise ValueError("snr_max must be >= snr_min")
        cells = len(range(self.snr_min, self.snr_max + 1, self.snr_step)) * len(RADIOML2016_CLASSES)
        if cells * self.frames_per_cell > 600_000:
            raise ValueError("At most 600,000 frames per generated dataset")
        return self

    def snrs(self) -> list[int]:
        return list(range(self.snr_min, self.snr_max + 1, self.snr_step))


class CombineIn(BaseModel):
    dataset_ids: list[int] = Field(min_length=2, max_length=10)
    name: str | None = Field(default=None, max_length=120)


class GenerateInputsIn(BaseModel):
    per_cell: int = Field(default=2, ge=1, le=20)
    snrs: list[int] = Field(default_factory=lambda: [-10, 0, 10, 18], min_length=1, max_length=20)
    classes: list[str] | None = None
    seed: int = Field(default=777, ge=0, le=2**31 - 1)
    channel: ChannelIn = ChannelIn()

    @model_validator(mode="after")
    def check(self) -> "GenerateInputsIn":
        bad = [c for c in (self.classes or []) if c not in RADIOML2016_CLASSES]
        if bad:
            raise ValueError(f"Unknown classes {bad}")
        if any(not -30 <= s <= 40 for s in self.snrs):
            raise ValueError("SNRs must be within -30..40 dB")
        return self


def _unique_name(db, base: str) -> str:
    name, k = base[:120], 1
    while db.scalar(select(Dataset).where(Dataset.name == name)) is not None:
        name = f"{base[:110]} ({k})"
        k += 1
    return name


def _register(name: str, description: str, source: str) -> Dataset:
    with SessionLocal() as db:
        ds = Dataset(name=_unique_name(db, name), description=description, source=source,
                     file_format="pkl", status="generating")
        db.add(ds)
        db.commit()
        db.refresh(ds)
        return ds


def _finish(dataset_id: int, file_name: str | None, error: str | None = None) -> None:
    with SessionLocal() as db:
        ds = db.get(Dataset, dataset_id)
        if ds is None:
            return
        if error:
            ds.status, ds.error_message = "error", error[:2000]
        else:
            ds.status, ds.file_path, ds.error_message = "registered", file_name, None
        db.commit()


def _generate_job(dataset_id: int, cfg: GeneratorConfig) -> None:
    try:
        data = generate_dataset(cfg)
        name = f"synthetic_{dataset_id}.pkl"
        write_radioml_pickle(data, get_settings().dataset_dir / name)
        _finish(dataset_id, name)
    except Exception as exc:  # noqa: BLE001
        log.exception("Dataset generation %s failed", dataset_id)
        _finish(dataset_id, None, f"Generation failed: {type(exc).__name__}: {exc}")


def _combine_job(dataset_id: int, source_ids: list[int]) -> None:
    try:
        merged: dict[tuple[str, int], list[np.ndarray]] = {}
        for sid in source_ids:
            p = load_processed(sid)
            for c, cls in enumerate(p.classes):
                for snr in np.unique(p.snrs):
                    m = (p.labels == c) & (p.snrs == snr)
                    if m.any():
                        merged.setdefault((cls, int(snr)), []).append(np.asarray(p.X[np.flatnonzero(m)], dtype=np.float32))
        data = {k: np.concatenate(v) for k, v in merged.items()}
        name = f"combined_{dataset_id}.pkl"
        write_radioml_pickle(data, get_settings().dataset_dir / name)
        _finish(dataset_id, name)
    except Exception as exc:  # noqa: BLE001
        log.exception("Dataset combine %s failed", dataset_id)
        _finish(dataset_id, None, f"Combine failed: {type(exc).__name__}: {exc}")


@router.post("/datasets/generate", response_model=DatasetRead, status_code=status.HTTP_202_ACCEPTED, dependencies=HEAVY)
def generate_training_dataset(payload: GenerateDatasetIn, background: BackgroundTasks, request: Request) -> Dataset:
    cfg = GeneratorConfig(frames_per_cell=payload.frames_per_cell, snrs=payload.snrs(), seed=payload.seed,
                          channel=ChannelConfig(**payload.channel.model_dump()))
    total = cfg.frames_per_cell * len(cfg.snrs) * len(cfg.classes)
    ds = _register(
        payload.name or f"Synthetic RF ({total:,} frames, seed {cfg.seed})",
        f"Generated by the built-in RF signal simulator: {cfg.to_dict()}",
        "synthetic RF signal generator (simulated, not over-the-air)",
    )
    background.add_task(_generate_job, ds.id, cfg)
    audit(request, "dataset.generate", dataset_id=ds.id, frames=total)
    return ds


@router.post("/datasets/combine", response_model=DatasetRead, status_code=status.HTTP_202_ACCEPTED, dependencies=HEAVY)
def combine_datasets(payload: CombineIn, background: BackgroundTasks, request: Request) -> Dataset:
    ids = list(dict.fromkeys(payload.dataset_ids))
    if len(ids) < 2:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "Select at least two different datasets")
    lengths, names = set(), []
    with SessionLocal() as db:
        for i in ids:
            d = db.get(Dataset, i)
            if d is None or d.status != "ready":
                raise HTTPException(status.HTTP_409_CONFLICT, f"Dataset {i} must be ingested (status ready) before combining")
            lengths.add(d.sample_length)
            names.append(d.name)
    if len(lengths) != 1:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "Datasets have different frame lengths")
    ds = _register(payload.name or f"Combined: {' + '.join(names)}"[:120], f"Merged from datasets {ids}", f"combined {ids}")
    background.add_task(_combine_job, ds.id, ids)
    audit(request, "dataset.combine", dataset_id=ds.id, sources=ids)
    return ds


# ----------------------------------------------------------------------------- input-signal library
_SAFE = re.compile(r"^[A-Za-z0-9._+-]{1,160}$")


@router.get("/samples")
def list_samples() -> list[dict]:
    """Groups of ready-to-upload input signals, each with its manifest (true labels)."""
    root = get_settings().samples_dir
    groups = []
    if not root.is_dir():
        return groups
    for d in sorted((p for p in root.iterdir() if p.is_dir()), key=lambda p: p.stat().st_mtime, reverse=True):
        man = d / "manifest.csv"
        if not man.is_file():
            continue
        with open(man, encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        source = "held-out test split" if d.name.startswith("dataset_") else "signal generator"
        groups.append({"group": d.name, "source": source, "count": len(rows), "files": [
            {"file": r["file_npy"], "file_csv": r.get("file_csv"), "true_class": r["true_class"], "snr_db": int(float(r["snr_db"]))}
            for r in rows
        ]})
    return groups


@router.get("/samples/{group}/{filename}")
def get_sample(group: str, filename: str) -> FileResponse:
    if not (_SAFE.match(group) and _SAFE.match(filename)) or not filename.lower().endswith((".npy", ".csv")):
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "Invalid sample path")
    root = get_settings().samples_dir.resolve()
    path = (root / group / filename).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Sample not found")
    return FileResponse(path, media_type="application/octet-stream", filename=filename)


@router.post("/samples/generate", status_code=status.HTTP_201_CREATED, dependencies=INFERENCE)
def generate_inputs(payload: GenerateInputsIn, request: Request) -> dict:
    classes = payload.classes or list(RADIOML2016_CLASSES)
    cfg = GeneratorConfig(frames_per_cell=payload.per_cell, seed=payload.seed,
                          channel=ChannelConfig(**payload.channel.model_dump()))
    group = f"generated_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_seed{payload.seed}"
    out = get_settings().samples_dir / group
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(payload.seed)
    rows = []
    for cls in classes:
        for snr in payload.snrs:
            frames = generate_frames(cls, payload.per_cell, snr, rng, cfg)
            for k, f in enumerate(frames):
                stem = f"{cls}_snr{snr:+d}dB_gen{k}"
                np.save(out / f"{stem}.npy", f)
                np.savetxt(out / f"{stem}.csv", f.T, delimiter=",", header="I,Q", comments="", fmt="%.8e")
                parse_signal_file(f"{stem}.npy", (out / f"{stem}.npy").read_bytes())  # same validator as uploads
                rows.append({"file_npy": f"{stem}.npy", "file_csv": f"{stem}.csv", "true_class": cls, "snr_db": snr,
                             "dataset_id": "", "dataset_index": "", "source_subset": f"generator seed {payload.seed}",
                             "samples": f.shape[1], "sha256_npy": hashlib.sha256((out / f"{stem}.npy").read_bytes()).hexdigest()})
    with open(out / "manifest.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    audit(request, "samples.generate", group=group, count=len(rows))
    return {"group": group, "count": len(rows)}
