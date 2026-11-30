# System architecture

```mermaid
flowchart LR
  subgraph Browser["React dashboard (Vite, :5173)"]
    P1[Overview] --- P2[Dataset Explorer] --- P3[Signal Visualization]
    P4[Signal Classification] --- P5[Reliability Analyzer] --- P6[Model Performance]
    P7[Prediction History] --- P8[Settings]
  end

  subgraph API["FastAPI (:8000)"]
    MW["Middleware: security headers · body-size limit · CORS"]
    R["Routers: datasets · signals · models · reliability · predictions · demo aliases · settings"]
    SEC["Dependencies: rate limit · optional API key · audit log"]
  end

  subgraph Core["Python packages"]
    DATA["app.data<br/>safe RadioML loader · statistics · splits · upload validation"]
    DSP["app.dsp<br/>I/Q · normalisation · Welch PSD · STFT"]
    ML["app.ml<br/>1D-CNN · training · evaluation · predictor"]
    REL["app.reliability<br/>entropy · margin · MC dropout · temperature scaling · ECE/Brier · thresholds"]
    SVC["app.services<br/>prediction history · reports"]
  end

  subgraph Storage["backend/storage"]
    RAW[(datasets/*.pkl)]
    NPY[(processed/ mmap .npy + split .npz)]
    MOD[(models/model_id/ .keras + json + npz)]
    DB[(rf_signal.db SQLite)]
  end

  Browser -- "fetch JSON / multipart" --> MW --> R --> SEC
  R --> DATA & DSP & ML & REL & SVC
  DATA --> RAW & NPY
  ML --> MOD
  REL --> MOD
  R & SVC --> DB
```

## Data flow

1. **Ingestion** (`POST /datasets/{id}/ingest`, background task):
   - `SafeUnpickler` loads the pickle and validates every key and array.
   - Statistics and a SHA-256 are computed.
   - The arrays are cached as memory-mapped `.npy`, and the summary goes to `datasets.statistics`.
2. **Split** (`POST /datasets/{id}/splits`):
   - a stratified per-(class, SNR) train/val/test split with a fixed seed
   - an index-overlap and duplicate-hash leakage check
   - per-channel statistics fitted on train only
   - saved as `.npz` plus a `data_splits` row
3. **Training** (`POST /models/train`, background thread):
   - `prepare_batch` turns the frames into (B, 128, 2) unit-energy input.
   - The 1D-CNN trains with best-val-loss checkpointing and early stopping.
   - The test split is evaluated once.
   - Results are stored in `models.summary`, an `evaluation_runs` row, and `test_predictions.npz`.
4. **Calibration** (`POST /reliability/models/{id}/calibrate`):
   - Val predictions are used to fit the temperature T and select the confidence thresholds.
   - Test predictions are used to report before/after ECE, Brier and NLL, plus the condition-wise analysis.
   - Stored in a `calibration_runs` row.
5. **Prediction** (`POST /predict`, or the `/models/{id}/predict/*` routes):
   - The same `prepare_batch` runs, then softmax.
   - Optionally MC dropout.
   - `assess()` uses the latest calibration to produce the confidence, uncertainty and reliability level.
   - A `predictions` row is written. Signal samples themselves are never stored.

## Design decisions

| Decision | Reason |
|----------|--------|
| One preprocessing function (`app/ml/preprocessing.py`) | Training, dataset samples and uploads cannot drift apart. |
| Per-frame normalisation | No statistics leak between splits; uploads are independent of absolute scale. |
| Thresholds selected on validation, metrics reported on test | Avoids optimistic reliability numbers. |
| No reliability level before calibration | Raw softmax confidence is not a probability of being correct. |
| TensorFlow imported lazily | The API, dataset pipeline and dashboard run without it (e.g. on Python 3.14). |
| Memory-mapped dataset cache | Sample browsing never loads the 225 MB array per request. |
| SQLite + JSON columns for metrics | Single-file database, no server; metrics are write-once documents. |
| Background tasks inside the API process | Simple local deployment. A CLI (`python -m app.ml.train_cli`) covers long runs. |

## Database tables

| Table | Rows written by | Content |
|-------|-----------------|---------|
| `datasets` | register / ingest | metadata, status, statistics JSON |
| `data_splits` | split creation | strategy, seed, counts, leakage report, train-only normalisation stats |
| `models` | training | config, live progress, per-epoch history, summary, artefact name |
| `evaluation_runs` | training | full test metrics JSON |
| `calibration_runs` | calibration | temperature, thresholds, calibration + condition-wise metrics |
| `predictions` | every prediction | outcome, confidences, uncertainty, reliability, light signal metadata |
| `settings` | Settings page | pipeline configuration |
