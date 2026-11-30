"""Seven-stage signal analysis pipeline, executed for real and reported stage by stage.

Each stage is a plain function operating on a shared context dict, so the API
can stream an event before and after every stage (Server-Sent Events). Nothing
here fakes progress: a stage is reported "completed" only after its function
has returned successfully.

    1 upload          validate the uploaded file / load the dataset frame
    2 preprocessing   model input contract (length, segmentation, normalisation)
    3 visualization   waveform, constellation, PSD, spectrogram (app.dsp)
    4 classification  1D-CNN softmax probabilities
    5 uncertainty     entropy, top-2 margin, optional Monte-Carlo dropout
    6 reliability     calibrated confidence + validated reliability level
    7 storage         assemble the result and persist it in the run history
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from app.core.security import safe_filename
from app.data.store import load_processed, load_split
from app.data.uploads import parse_signal_file
from app.db.session import SessionLocal
from app.dsp.analysis import analyze_frame
from app.ml.predictor import Predictor, format_prediction
from app.ml.preprocessing import frames_from_signal, prepare_batch
from app.models import Dataset, ModelRecord
from app.reliability.assessment import assess
from app.reliability.service import latest_calibration, mc_for_frames
from app.reliability.uncertainty import normalized_entropy, top2_margin
from app.services.history import record_prediction

STAGES: list[tuple[str, str]] = [
    ("upload", "Upload & Validation"),
    ("preprocessing", "Signal Preprocessing"),
    ("visualization", "Signal Visualization"),
    ("classification", "Modulation Classification"),
    ("uncertainty", "Confidence & Uncertainty Analysis"),
    ("reliability", "Reliability Evaluation"),
    ("storage", "Result Generation & Storage"),
]

COMPAT_NOTE = (
    "The upload's sample rate and samples-per-symbol cannot be verified against the training data; "
    "predictions are only meaningful for signals captured like RadioML 2016.10a frames."
)


class StageError(ValueError):
    """A stage failed for a reason the user can act on (message is shown as-is)."""


@dataclass
class AnalysisContext:
    model_id: int
    model_name: str
    predictor: Predictor
    source: str  # upload | dataset
    filename: str | None = None
    content: bytes | None = None
    dataset_id: int | None = None
    index: int | None = None
    segment: bool = False
    mc_passes: int = 0
    normalization: str = "none"
    state: dict = field(default_factory=dict)


# ----------------------------------------------------------------------------- stages
def stage_upload(ctx: AnalysisContext) -> dict:
    s = ctx.state
    if ctx.source == "upload":
        parsed = parse_signal_file(ctx.filename or "", ctx.content or b"")  # raises SignalFormatError
        s["iq"], s["layout"] = parsed.iq, parsed.layout
        s["signal"] = {
            "source": "upload", "filename": safe_filename(ctx.filename), "layout": parsed.layout,
            "n_samples": int(parsed.iq.shape[1]), "size_bytes": len(ctx.content or b""), "snr_db": None,
        }
        return {"layout": parsed.layout, "n_samples": int(parsed.iq.shape[1])}

    with SessionLocal() as db:
        ds = db.get(Dataset, ctx.dataset_id) if ctx.dataset_id else None
        if ds is None or ds.status != "ready":
            raise StageError("Dataset not found or not ingested")
        ds_name = ds.name
    data = load_processed(ctx.dataset_id)
    if not 0 <= (ctx.index or 0) < data.X.shape[0]:
        raise StageError(f"Sample index {ctx.index} is out of range (0-{data.X.shape[0] - 1})")
    if data.classes != ctx.predictor.classes:
        raise StageError("Dataset label set differs from the model's label mapping")
    iq = np.asarray(data.X[ctx.index], dtype=np.float32)
    s["iq"], s["layout"] = iq, "real (2, N) dataset frame"
    s["true_class"] = data.classes[int(data.labels[ctx.index])]
    s["snr_db"] = int(data.snrs[ctx.index])
    s["signal"] = {
        "source": "dataset", "dataset_id": ctx.dataset_id, "dataset_name": ds_name, "index": ctx.index,
        "layout": s["layout"], "n_samples": int(iq.shape[1]), "snr_db": s["snr_db"],
    }
    return {"layout": s["layout"], "n_samples": int(iq.shape[1]), "snr_db": s["snr_db"]}


def stage_preprocessing(ctx: AnalysisContext) -> dict:
    s = ctx.state
    pre = ctx.predictor.preprocessing
    frames, info = frames_from_signal(s["iq"], pre, segment=ctx.segment)  # raises IncompatibleSignalError
    prepare_batch(frames, pre)  # validates exactly what the model will receive
    s["frames"], s["window_info"] = frames, info
    return {
        "frame_length": pre.frame_length, "normalization": pre.normalization,
        "n_windows": info["n_windows"], "discarded_samples": info["discarded_samples"],
    }


def stage_visualization(ctx: AnalysisContext) -> dict:
    s = ctx.state
    s["analysis"] = analyze_frame(s["iq"], ctx.normalization)
    a = s["analysis"]
    return {"length": a["length"], "psd_bins": len(a["psd"]["freqs"]),
            "spectrogram": [len(a["spectrogram"]["freqs"]), len(a["spectrogram"]["times"])]}


def stage_classification(ctx: AnalysisContext) -> dict:
    s = ctx.state
    probs = ctx.predictor.predict_proba(s["frames"])
    s["window_probs"] = probs
    s["mean_probs"] = probs.mean(axis=0)
    s["prediction"] = format_prediction(s["mean_probs"], ctx.predictor.classes)
    return {"predicted_class": s["prediction"]["predicted_class"], "confidence": s["prediction"]["confidence"]}


def stage_uncertainty(ctx: AnalysisContext) -> dict:
    s = ctx.state
    s["mc"] = mc_for_frames(ctx.predictor, s["frames"], ctx.mc_passes) if ctx.mc_passes >= 2 else None
    base = s["mc"]["mean_probs"] if s["mc"] else s["mean_probs"]
    out = {"entropy_normalized": float(normalized_entropy(base)[0]), "top2_margin": float(top2_margin(base)[0]),
           "mc_passes": ctx.mc_passes if s["mc"] else 0}
    if s["mc"]:
        out["mutual_information"] = s["mc"]["mutual_information"]
    return out


def stage_reliability(ctx: AnalysisContext) -> dict:
    s = ctx.state
    with SessionLocal() as db:
        cal = latest_calibration(db, ctx.model_id)
    s["reliability"] = assess(s["mean_probs"], cal, s["mc"])
    r = s["reliability"]
    return {"level": r["level"], "calibrated": r["calibrated"], "calibrated_confidence": r["calibrated_confidence"]}


def stage_storage(ctx: AnalysisContext) -> dict:
    s = ctx.state
    info, sig = s["window_info"], s["signal"]
    L = ctx.predictor.preprocessing.frame_length
    notes: list[str] = []
    subset = warning = None
    if ctx.source == "upload":
        notes.append(COMPAT_NOTE)
    else:
        with SessionLocal() as db:
            rec = db.get(ModelRecord, ctx.model_id)
            if rec.dataset_id == ctx.dataset_id and rec.split_id:
                try:
                    parts = load_split(ctx.dataset_id, rec.split_id)
                    subset = next((n for n, ix in parts.items() if np.any(ix == ctx.index)), None)
                except FileNotFoundError:
                    pass
                if subset in {"train", "val"}:
                    warning = f"This frame is in the model's {subset} split; its prediction does not measure generalisation."
            elif rec.dataset_id != ctx.dataset_id:
                warning = "Sample comes from a different dataset than the model was trained on."
        if warning:
            notes.append(warning)
    if info["discarded_samples"]:
        notes.append(f"{info['discarded_samples']} trailing samples did not fill a {L}-sample window and were ignored.")

    pred, rel = s["prediction"], s["reliability"]
    correct = (pred["predicted_class"] == s["true_class"]) if ctx.source == "dataset" else None
    input_info = {
        **sig, "split_subset": subset, "n_windows": info["n_windows"], "discarded_samples": info["discarded_samples"],
        "preprocessing": ctx.predictor.preprocessing.to_dict(), "mc_passes": ctx.mc_passes, "notes": notes,
        "pipeline": "analysis/run",
    }
    meta = {"n_samples": sig["n_samples"], "n_windows": info["n_windows"]}
    if ctx.source == "upload":
        meta["filename"] = sig["filename"]
    else:
        meta.update(dataset_id=ctx.dataset_id, sample_index=ctx.index, split_subset=subset, snr_db=s["snr_db"],
                    true_class=s["true_class"], correct=correct)
    with SessionLocal() as db:
        rec = db.get(ModelRecord, ctx.model_id)
        row = record_prediction(db, rec, ctx.source, pred, rel, input_info=input_info, **meta)
        run_id = row.id

    s["result"] = {
        "run_id": run_id,
        "model": {"id": ctx.model_id, "name": ctx.model_name},
        "signal": {**sig, "split_subset": subset, "n_windows": info["n_windows"],
                   "discarded_samples": info["discarded_samples"]},
        "ground_truth": {"true_class": s["true_class"], "correct": correct} if ctx.source == "dataset" else None,
        "prediction": pred,
        "reliability": rel,
        "analysis": s["analysis"],
        "windows": [
            {"window": w, "start_sample": w * L, "predicted_class": ctx.predictor.classes[int(np.argmax(p))],
             "confidence": float(np.max(p))}
            for w, p in enumerate(s["window_probs"])
        ],
        "notes": notes,
    }
    return {"run_id": run_id}


STAGE_FUNCS: dict[str, Callable[[AnalysisContext], dict]] = {
    "upload": stage_upload,
    "preprocessing": stage_preprocessing,
    "visualization": stage_visualization,
    "classification": stage_classification,
    "uncertainty": stage_uncertainty,
    "reliability": stage_reliability,
    "storage": stage_storage,
}
