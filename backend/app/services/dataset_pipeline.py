"""End-to-end dataset pipeline, run as a background job and persisted stage by stage.

    1 upload       dataset file present, inside DATASET_DIR, real pickle content
    2 ingestion    safe RadioML loader + statistics + processed cache (reused if already ingested)
    3 split        stratified train/val/test split; must pass the leakage check
    4 training     1D-CNN training (live epoch progress from the training job)
    5 evaluation   test-split evaluation (the training job's own evaluation phase)
    6 calibration  temperature scaling + validated reliability thresholds (+ optional MC dropout)
    7 results      export real held-out test frames as upload samples; assemble the run summary

Every status change is written to the `pipeline_runs` table, so progress survives page
reloads and is streamed to the dashboard over SSE. A stage is marked completed only
after its work returned successfully; 100 % is set only when all seven completed.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from collections.abc import Callable
from collections import deque
from datetime import datetime, timezone

from app.core.config import get_settings
from app.data.ingest import run_ingestion
from app.data.splits import leakage_report, make_splits
from app.data.store import load_processed, processed_dir, resolve_dataset_file, save_split
from app.db.session import SessionLocal
from app.dsp.normalization import ChannelStandardizer
from app.ml.runtime import tensorflow_available, unavailable_reason
from app.ml.training import TrainConfig, any_running, create_model_record, request_cancel, run_training
from app.models import Dataset, DataSplit, ModelRecord, PipelineRun
from app.reliability.service import CalibrationConfig, run_calibration
from app.reliability.thresholds import ThresholdConfig

log = logging.getLogger(__name__)

STAGES: list[tuple[str, str]] = [
    ("upload", "Dataset Upload & Validation"),
    ("ingestion", "Ingestion & Statistics"),
    ("split", "Train / Val / Test Split"),
    ("training", "Model Training"),
    ("evaluation", "Test-Split Evaluation"),
    ("calibration", "Calibration & Reliability"),
    ("results", "Result Generation"),
]
N = len(STAGES)
TERMINAL = {"completed", "failed", "cancelled"}
PICKLE_FIRST_BYTES = {0x80, ord("("), ord("}"), ord("]"), ord("c")}

_cancel_events: dict[int, threading.Event] = {}
_lock = threading.Lock()

# --- scheduler: up to `max_parallel_runs` pipelines execute at the same time; the rest wait in order
MAX_QUEUE = 10
_active: set[int] = set()
_queue: deque[int] = deque()
_dataset_locks: dict[int, threading.Lock] = {}


class StageFailure(RuntimeError):
    """A stage failed for a reason shown to the user."""


class PipelineCancelled(RuntimeError):
    pass


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def max_parallel() -> int:
    from app.api.routes.settings import load_settings  # local import: avoids a module cycle

    with SessionLocal() as db:
        return load_settings(db).max_parallel_runs


def scheduler_state() -> dict:
    with _lock:
        return {"active": sorted(_active), "queued": list(_queue), "max_parallel": max_parallel()}


def queue_position(run_id: int) -> int | None:
    with _lock:
        return list(_queue).index(run_id) + 1 if run_id in _queue else None


def queue_full() -> bool:
    with _lock:
        return len(_queue) >= MAX_QUEUE


def submit(run_id: int, start_now: Callable[[int], None]) -> str:
    """Start the run immediately if a slot is free (via `start_now`), otherwise queue it."""
    limit = max_parallel()
    with _lock:
        if len(_active) < limit:
            _active.add(run_id)
            started = True
        else:
            _queue.append(run_id)
            started = False
    if started:
        start_now(run_id)
        return "started"
    return "queued"


def execute(run_id: int) -> None:
    """Run one pipeline, then hand the freed slot to the next queued run (in its own thread)."""
    try:
        run_pipeline(run_id)
    finally:
        limit = max_parallel()
        nxt: list[int] = []
        with _lock:
            _active.discard(run_id)
            while _queue and len(_active) < limit:
                rid = _queue.popleft()
                _active.add(rid)
                nxt.append(rid)
        for rid in nxt:
            threading.Thread(target=execute, args=(rid,), name=f"pipeline-{rid}", daemon=True).start()


def request_pipeline_cancel(run_id: int) -> bool:
    with _lock:
        if run_id in _queue:  # not started yet: drop it from the queue
            _queue.remove(run_id)
            queued = True
        else:
            queued = False
    if queued:
        with SessionLocal() as db:
            r = db.get(PipelineRun, run_id)
            r.status, r.error_message = "cancelled", "Cancelled while queued"
            r.finished_at = datetime.now(timezone.utc)
            db.commit()
        return True
    ev = _cancel_events.get(run_id)
    if ev is None:
        return False
    ev.set()
    return True


def create_run(db, dataset_id: int, config: dict) -> PipelineRun:
    run = PipelineRun(
        dataset_id=dataset_id,
        status="queued",
        stages=json.dumps([{"key": k, "label": label, "status": "pending"} for k, label in STAGES]),
        config=json.dumps(config),
    )
    db.add(run)
    db.commit()
    db.refresh(run)
    return run


class _Run:
    """Helper that writes stage transitions of one run to the database."""

    def __init__(self, run_id: int, cancel: threading.Event):
        self.id = run_id
        self.cancel = cancel
        with SessionLocal() as db:
            r = db.get(PipelineRun, run_id)
            self.stages = json.loads(r.stages)
            self.config = json.loads(r.config)
            self.dataset_id = r.dataset_id
        self.t0: dict[int, float] = {}
        self.fraction = 0.0  # progress inside the current stage (0..1)

    def _write(self, **fields) -> None:
        with SessionLocal() as db:
            r = db.get(PipelineRun, self.id)
            r.stages = json.dumps(self.stages)
            done = sum(1 for s in self.stages if s["status"] == "completed")
            if fields.get("status") == "completed":
                r.progress = 100
            else:
                r.progress = min(99, int(100 * (done + self.fraction) / N))
            for k, v in fields.items():
                setattr(r, k, json.dumps(v) if k in {"detail", "summary"} and v is not None else v)
            db.commit()

    def check_cancel(self) -> None:
        if self.cancel.is_set():
            raise PipelineCancelled()

    def start(self, i: int) -> None:
        self.check_cancel()
        self.fraction = 0.0
        self.t0[i] = time.perf_counter()
        self.stages[i].update(status="processing", started_at=_now(), error=None)
        self._write(current_stage=i, status="running", detail=None)  # live detail belongs to one stage only

    def complete(self, i: int, summary: dict | None = None) -> None:
        self.fraction = 0.0
        self.stages[i].update(
            status="completed", finished_at=_now(), summary=summary or {},
            duration_ms=round(1000 * (time.perf_counter() - self.t0.get(i, time.perf_counter())), 1),
        )
        self._write()

    def fail(self, i: int, message: str, status: str = "failed") -> None:
        self.stages[i].update(status="failed", finished_at=_now(), error=message)
        self._write(status=status, error_message=message, finished_at=datetime.now(timezone.utc))

    def detail(self, fraction: float, detail: dict) -> None:
        self.fraction = max(0.0, min(0.999, fraction))
        self._write(detail=detail)


# --------------------------------------------------------------------------- stages
def _stage_upload(run: _Run) -> dict:
    with SessionLocal() as db:
        ds = db.get(Dataset, run.dataset_id)
        if ds is None:
            raise StageFailure("Dataset record no longer exists")
        file_path, name = ds.file_path, ds.name
    if ds.file_format != "pkl":
        raise StageFailure("Only RadioML 2016.10a .pkl datasets can be processed")
    try:
        path = resolve_dataset_file(file_path or "")
    except (ValueError, FileNotFoundError) as exc:
        raise StageFailure(str(exc)) from exc
    with open(path, "rb") as fh:
        head = fh.read(1)
    if not head or head[0] not in PICKLE_FIRST_BYTES:
        raise StageFailure("File content is not a Python pickle")
    return {"dataset": name, "file": path.name, "size_mb": round(path.stat().st_size / 2**20, 2)}


def _stage_ingestion(run: _Run) -> dict:
    # Parallel runs on the same dataset: the first ingests, the others wait and reuse the result.
    with _lock:
        ds_lock = _dataset_locks.setdefault(run.dataset_id, threading.Lock())
    with ds_lock:
        return _ingest_or_reuse(run)


def _ingest_or_reuse(run: _Run) -> dict:
    with SessionLocal() as db:
        ds = db.get(Dataset, run.dataset_id)
        reused = ds.status == "ready" and (processed_dir(ds.id) / "meta.json").is_file()
        if not reused:
            if ds.status == "ingesting":
                raise StageFailure("This dataset is already being ingested by another job")
            ds.status, ds.error_message = "ingesting", None
            db.commit()
    if not reused:
        run_ingestion(run.dataset_id)  # safe unpickler, validation, statistics, cache
    with SessionLocal() as db:
        ds = db.get(Dataset, run.dataset_id)
        if ds.status != "ready":
            raise StageFailure(ds.error_message or "Ingestion failed")
        return {"frames": ds.num_samples, "classes": ds.num_classes, "frame_length": ds.sample_length,
                "snr_range_db": [ds.snr_min_db, ds.snr_max_db], "reused_existing_ingestion": reused}


def _stage_split(run: _Run) -> dict:
    c = run.config
    ratios = (c["train_ratio"], c["val_ratio"], c["test_ratio"])
    p = load_processed(run.dataset_id)
    splits = make_splits(p.labels, p.snrs, ratios, c["split_seed"], c["split_strategy"])
    report = leakage_report(p.X, splits)
    if not report["passed"]:
        raise StageFailure(f"Leakage check failed: {report['duplicate_frames_across_splits']}")
    st = ChannelStandardizer().fit(p.X, indices=splits["train"])
    with SessionLocal() as db:
        sp = DataSplit(
            dataset_id=run.dataset_id, name=f"pipeline run #{run.id} · {c['split_strategy']} · seed {c['split_seed']}",
            strategy=c["split_strategy"], seed=c["split_seed"], train_ratio=ratios[0], val_ratio=ratios[1],
            test_ratio=ratios[2], train_count=int(splits["train"].size), val_count=int(splits["val"].size),
            test_count=int(splits["test"].size), leakage_report=json.dumps(report),
            normalization_stats=json.dumps(st.to_dict()), file_path="",
        )
        db.add(sp)
        db.flush()
        sp.file_path = str(save_split(run.dataset_id, sp.id, splits))
        db.commit()
        split_id, counts = sp.id, (sp.train_count, sp.val_count, sp.test_count)
        r = db.get(PipelineRun, run.id)
        r.split_id = split_id
        db.commit()
    run.split_id = split_id
    return {"split_id": split_id, "train": counts[0], "val": counts[1], "test": counts[2], "leakage_check": "passed"}


def _stage_training_and_evaluation(run: _Run, i_train: int, i_eval: int) -> None:
    c = run.config
    cfg = TrainConfig(epochs=c["epochs"], batch_size=c["batch_size"], learning_rate=c["learning_rate"],
                      patience=c["patience"], dropout=c["dropout"], seed=c["train_seed"], normalization=c["normalization"])
    with SessionLocal() as db:
        ds = db.get(Dataset, run.dataset_id)
        rec = create_model_record(db, run.dataset_id, run.split_id, f"CNN1D · {ds.name} · pipeline #{run.id}", cfg)
        model_id = rec.id
        r = db.get(PipelineRun, run.id)
        r.model_id = model_id
        db.commit()
    run.model_id = model_id

    worker = threading.Thread(target=run_training, args=(model_id,), name=f"pipeline-{run.id}-train", daemon=True)
    worker.start()
    in_eval = False
    while worker.is_alive():
        worker.join(timeout=1.0)
        if run.cancel.is_set():
            request_cancel(model_id)
        with SessionLocal() as db:
            m = db.get(ModelRecord, model_id)
            prog = json.loads(m.progress) if m.progress else {}
            hist = json.loads(m.history) if m.history else {}
        phase = prog.get("phase", "")
        if not in_eval and phase.startswith("evaluating"):
            run.complete(i_train, {"model_id": model_id, "epochs_run": prog.get("epoch"), "max_epochs": cfg.epochs})
            run.start(i_eval)
            in_eval = True
        elif not in_eval and prog.get("epochs"):
            last = {k: v[-1] for k, v in hist.items() if v}
            run.detail(prog.get("epoch", 0) / prog["epochs"], {
                "stage": "training", "phase": phase, "epoch": prog.get("epoch", 0), "epochs": prog["epochs"],
                "elapsed_seconds": prog.get("elapsed_seconds"), "last": last, "model_id": model_id,
            })

    with SessionLocal() as db:
        m = db.get(ModelRecord, model_id)
        status, error = m.status, m.error_message
        summary = json.loads(m.summary) if m.summary else {}
        best_epoch = m.best_epoch
    if status == "cancelled" or run.cancel.is_set():
        raise PipelineCancelled()
    if status != "trained":
        raise StageFailure(error or f"Training ended with status '{status}'")
    if not in_eval:  # evaluation finished between two polls
        run.complete(i_train, {"model_id": model_id, "epochs_run": summary.get("epochs_run"), "max_epochs": cfg.epochs})
        run.start(i_eval)
    run.complete(i_eval, {
        "test_accuracy": summary.get("test_accuracy"), "test_macro_f1": summary.get("test_macro_f1"),
        "test_top3_accuracy": summary.get("test_top3_accuracy"), "test_samples": summary.get("test_samples"),
        "best_epoch": best_epoch,
    })


def _stage_calibration(run: _Run) -> dict:
    c = run.config
    cfg = CalibrationConfig(
        n_bins=c["calibration_bins"],
        thresholds=ThresholdConfig(target_high_accuracy=c["target_high_accuracy"],
                                   target_moderate_accuracy=c["target_moderate_accuracy"]),
        mc_passes=c["calibration_mc_passes"],
        mc_samples=c["calibration_mc_samples"],
    )
    with SessionLocal() as db:
        rec = db.get(ModelRecord, run.model_id)
        cal = run_calibration(db, rec, cfg)
        metrics = json.loads(cal.metrics)
        r = db.get(PipelineRun, run.id)
        r.calibration_id = cal.id
        db.commit()
        cal_id, temperature = cal.id, cal.temperature
    run.calibration_id = cal_id
    t = metrics["test"]
    return {
        "calibration_id": cal_id, "temperature": temperature,
        "temperature_at_bound": metrics.get("temperature_at_bound", False),
        "test_ece_before": t["before"]["ece"], "test_ece_after": t["after"]["ece"],
        "test_brier_after": t["after"]["brier"],
        "levels": {k: v["fraction"] for k, v in metrics["analysis"]["by_level"].items()},
        "mc_dropout": bool(metrics.get("mc_dropout")),
    }


def _stage_results(run: _Run, summaries: dict) -> dict:
    per_cell = run.config.get("export_samples_per_cell", 0)
    exported = 0
    # One folder per run: parallel runs on the same dataset must never write the same files.
    group = f"dataset_{run.dataset_id}_run_{run.id}"
    out_dir = get_settings().samples_dir / group
    if per_cell > 0:
        from scripts.prepare_samples import export_samples

        exported = len(export_samples(run.dataset_id, out_dir, run.split_id, None, per_cell))
    ev, cal = summaries.get("evaluation", {}), summaries.get("calibration", {})
    return {
        "dataset_id": run.dataset_id, "split_id": run.split_id, "model_id": run.model_id,
        "calibration_id": run.calibration_id,
        "test_accuracy": ev.get("test_accuracy"), "test_macro_f1": ev.get("test_macro_f1"),
        "test_top3_accuracy": ev.get("test_top3_accuracy"), "temperature": cal.get("temperature"),
        "test_ece_before": cal.get("test_ece_before"), "test_ece_after": cal.get("test_ece_after"),
        "samples_exported": exported, "samples_dir": f"storage/samples/{group}" if exported else None,
    }


def run_pipeline(run_id: int) -> None:
    """Background job. Never raises; the outcome is recorded on the PipelineRun row."""
    cancel = threading.Event()
    with _lock:
        _cancel_events[run_id] = cancel
    run = _Run(run_id, cancel)
    run.split_id = run.model_id = run.calibration_id = None
    i = 0
    try:
        if not tensorflow_available():
            raise StageFailure(unavailable_reason())
        run.start(0)
        run.complete(0, _stage_upload(run))
        i = 1
        run.start(1)
        run.complete(1, _stage_ingestion(run))
        i = 2
        run.start(2)
        run.complete(2, _stage_split(run))
        i = 3
        run.start(3)
        _stage_training_and_evaluation(run, 3, 4)
        i = 5
        run.start(5)
        run.complete(5, _stage_calibration(run))
        i = 6
        run.start(6)
        summaries = {s["key"]: s.get("summary", {}) for s in run.stages}
        result = _stage_results(run, summaries)
        run.complete(6, result)
        run._write(status="completed", summary=result, finished_at=datetime.now(timezone.utc), detail=None)
    except PipelineCancelled:
        cur = next((k for k, s in enumerate(run.stages) if s["status"] == "processing"), i)
        run.fail(cur, "Cancelled by user", status="cancelled")
    except StageFailure as exc:
        cur = next((k for k, s in enumerate(run.stages) if s["status"] == "processing"), i)
        run.fail(cur, str(exc))
    except Exception as exc:  # noqa: BLE001 - details go to the log
        log.exception("Pipeline run %s failed", run_id)
        cur = next((k for k, s in enumerate(run.stages) if s["status"] == "processing"), i)
        run.fail(cur, f"Internal error during {run.stages[cur]['label'].lower()}: {type(exc).__name__}")
    finally:
        with _lock:
            _cancel_events.pop(run_id, None)


def run_snapshot(r: PipelineRun) -> dict:
    return {
        "id": r.id, "dataset_id": r.dataset_id, "status": r.status, "current_stage": r.current_stage,
        "queue_position": queue_position(r.id) if r.status == "queued" else None,
        "progress": r.progress, "stages": json.loads(r.stages), "detail": json.loads(r.detail) if r.detail else None,
        "config": json.loads(r.config), "split_id": r.split_id, "model_id": r.model_id,
        "calibration_id": r.calibration_id, "summary": json.loads(r.summary) if r.summary else None,
        "error_message": r.error_message,
        "created_at": r.created_at.isoformat() if r.created_at else None,
        "finished_at": r.finished_at.isoformat() if r.finished_at else None,
    }
