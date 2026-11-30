# Project structure and file reference

## Folder structure

```
RF-SIGNAL-MAJOR-PROJECT/
├── README.md                    # overview + quick start + documentation index
├── docs/                        # all project documentation (see README index)
├── backend/
│   ├── app/
│   │   ├── main.py              # FastAPI app: middleware (security headers, body limit, CORS), error handler
│   │   ├── core/
│   │   │   ├── config.py        # settings from env/.env, production guards
│   │   │   └── security.py      # headers, body limit, rate limiter, API key, audit log, filename sanitising
│   │   ├── db/                  # engine/session, init + seed, column auto-migration
│   │   ├── models/              # ORM tables (datasets, data_splits, models, evaluation_runs,
│   │   │                        #   calibration_runs, predictions, settings)
│   │   ├── schemas/             # Pydantic request/response models (input validation)
│   │   ├── api/routes/          # health, aliases (demo endpoints), system, datasets, signals, models,
│   │   │                        #   evaluations, reliability, predictions, settings
│   │   ├── dsp/                 # signal processing (Stage 2)
│   │   ├── data/                # dataset pipeline (Stage 2)
│   │   ├── ml/                  # CNN, training, evaluation, prediction (Stage 3)
│   │   ├── reliability/         # uncertainty, calibration, reliability levels (Stage 4)
│   │   └── services/            # prediction history, report export (Stage 5)
│   ├── storage/                 # datasets/, processed/, models/, rf_signal.db (all git-ignored)
│   └── tests/                   # pytest suite (see TESTING.md)
└── frontend/src/
    ├── pages/                   # overview, classification, visualization, reliability, history,
    │                            #   performance, datasets, settings, not-found
    ├── components/{ui,layout,common,charts,datasets,models,classification,reliability}/
    ├── hooks/ lib/ providers/ types/
    └── App.tsx                  # router
```

## Stage 5 files explained

### Backend

| File | Purpose |
|------|---------|
| `core/security.py` | `SecurityHeadersMiddleware`, `BodySizeLimitMiddleware` (413 before parsing), `RateLimiter` + `rate_limit()` (429), optional `require_api_key` (401), `audit()` log, `safe_filename()`. |
| `core/config.py` | *(updated)* API key (`SecretStr`), rate limits, body limits, `is_production`; production refuses wildcard CORS and a missing/short API key. |
| `main.py` | *(updated)* Middleware stack, strict CORS (explicit methods/headers, no credentials), generic 500 handler, docs hidden in production. |
| `models/prediction.py` | **New table `predictions`:** model, source, signal metadata (dataset frame ref or sanitised filename, length, SNR, true class), predicted class, raw/calibrated confidence, entropy, margin, MC mutual information, reliability level, top-3, timestamps. No signal arrays. |
| `services/history.py` | `record_prediction()` and CSV export (with spreadsheet formula-injection neutralisation). |
| `services/report.py` | Evaluation report (JSON / Markdown) assembled only from stored evaluation, calibration and history. |
| `api/routes/aliases.py` | `POST /predict`, `POST /analyze-signal`, `GET /model-metrics`, `/reliability-metrics`, `/snr-analysis`, `/modulation-classes`, all delegating to the existing implementations. |
| `api/routes/predictions.py` | History list (filters, paging), summary, CSV export, delete one, clear. |
| `api/routes/models.py` | *(updated)* Prediction logic factored into `predict_dataset_sample` / `predict_uploaded_file` (shared with `/predict`), history recording, `GET /models/{id}/report`, security dependencies, audit logs. |
| `api/routes/health.py`, `system.py` | *(updated)* DB/TensorFlow readiness; trained-model, calibration and prediction counts. |
| `data/uploads.py` | *(updated)* Content checks: `.npy` must start with the NumPy magic header; CSV must not be binary. |
| `reliability/service.py` | *(updated)* Flags a temperature that hit its search bound (uninformative model). |
| `tests/test_security.py` | Security controls (see SECURITY.md). |
| `tests/test_stage5_api.py` | Demo endpoints, history DB operations, honest reports, and the frontend ↔ backend route contract. |
| `tests/test_ml_training.py` | *(extended)* `/predict` JSON + multipart, history recording, metrics endpoints, report export. |

### Frontend

| File | Purpose |
|------|---------|
| `pages/history.tsx` | Prediction history: filters, paging, counts, CSV export, delete, and a confirmed clear. |
| `components/common/error-boundary.tsx` | A render error in one page never blanks the dashboard; resets on navigation. |
| `components/models/report-buttons.tsx` | Download the Markdown / JSON evaluation report (Model Performance, Reliability Analyzer). |
| `pages/overview.tsx` | *(updated)* Trained models, calibrations, predictions, latest model's stored test metrics. |
| `lib/api.ts` | *(updated)* History/report/modulation-class clients, `downloadFile()`, optional `X-API-Key`. |
| `vite.config.ts` | *(updated)* Dev/preview servers bound to localhost, with security headers. |
| `package.json` | *(updated)* `vite` 6 and `react-router-dom` 7 (fix npm-audit advisories). |

## Stage 2 files explained

### Backend: signal processing (`backend/app/dsp/`)

| File | Purpose |
|------|---------|
| `iq.py` | Converts between `(2, N)` I/Q arrays and complex vectors x = I + jQ. Also: batch frame power and per-frame statistics (mean/peak power, RMS, PAPR, DC offset, std). |
| `normalization.py` | Per-frame `none` / `unit_energy` / `max_abs` normalisation, plus `ChannelStandardizer`, a per-channel z-score fitted **only on given (train) indices** and streamed so it works on memory-mapped data. |
| `spectral.py` | Two-sided Welch PSD and STFT spectrogram with SciPy (Hann window, no detrending, DC-centred, normalised frequency). |
| `analysis.py` | `analyze_frame()`: one call that returns waveform, amplitude/phase, PSD, spectrogram and statistics as JSON-safe lists. Used by both the dataset and upload endpoints. |
| `__init__.py` | Public API of the package and a description of the I/Q convention. |

### Backend: dataset pipeline (`backend/app/data/`)

| File | Purpose |
|------|---------|
| `radioml.py` | RadioML 2016.10a loader. `SafeUnpickler` allows only NumPy array-reconstruction globals, which blocks code execution from malicious pickles. Validates keys, shapes, dtypes and class names, then stacks the data into `X`, `labels`, `snrs` and records the file structure. Runs as a CLI with `python -m app.data.radioml <file>`. |
| `statistics.py` | Computes counts per class / SNR / class×SNR, the SNR grid, mean power per class×SNR, channel mean/std and the exact-duplicate count. Lists metadata the file does **not** contain. |
| `splits.py` | Stratified per-(class, SNR) train/val/test splitting (random or contiguous), ratio validation, and `leakage_report()` (index overlap + content-hash duplicates across splits). |
| `store.py` | Processed cache in `storage/processed/dataset_<id>/` (memory-mapped `.npy`), split persistence (`.npz`), and path safety (dataset files must be inside `storage/datasets/`). |
| `ingest.py` | Background job: load → statistics → SHA-256 → cache → update the SQLite record (`ready`, or `error` with a message). |
| `uploads.py` | Parser and validator for external `.npy`/`.csv` I/Q uploads, plus the `FORMAT_SPEC` served by the API. |

### Backend: database, schemas, routes

| File | Purpose |
|------|---------|
| `models/dataset.py` | *(updated)* Adds `error_message`, `statistics` (JSON), `processed_path`, `ingested_at`. |
| `models/split.py` | **New table `data_splits`:** strategy, seed, ratios, counts, leakage report and train-only normalisation stats. |
| `models/evaluation.py` | **New table `evaluation_runs`** (model × split × subset → metrics JSON). Only real evaluation code will write here (Stage 3+). |
| `db/migrate.py` | Adds new nullable columns to existing SQLite tables on startup, so Stage-1 databases upgrade in place. |
| `db/init_db.py` | *(updated)* Creates the storage dirs, runs the migration, and resets ingestions interrupted by a restart. |
| `schemas/signal.py`, `schemas/split.py`, `schemas/evaluation.py` | Response/request models for analyses, splits and evaluations. |
| `api/routes/datasets.py` | *(updated)* File listing, ingestion, statistics, sample selection, per-frame analysis, splits. |
| `api/routes/signals.py` | Upload format spec and upload analysis. |
| `api/routes/evaluations.py` | Read-only listing of stored evaluation runs. |
| `core/config.py` | *(updated)* `PROCESSED_DIR` setting. |
| `requirements*.txt` | *(updated)* NumPy/SciPy moved into the core requirements; TensorFlow stack stays in `requirements-ml.txt`. |

### Backend: tests

| File | Purpose |
|------|---------|
| `tests/conftest.py` | Isolated temp storage plus a test-only RadioML-structured pickle fixture. |
| `tests/test_dsp_and_data.py` | Loader, safe-unpickler (blocks `os.system`), statistics, stratified/disjoint/reproducible splits, leakage detection, normalisation, two-sided PSD, upload validation. |
| `tests/test_dataset_api.py` | End-to-end API: register → ingest → statistics → sample selection → analysis → splits → delete; ingestion error reporting; upload endpoints. |

### Frontend

| File | Purpose |
|------|---------|
| `pages/datasets.tsx` | *(rewritten)* Files in storage, register & ingest with live status polling, dataset table, statistics and splits for the selected dataset. |
| `pages/visualization.tsx` | *(rewritten)* Tabs: **Dataset sample** (filters + Prev/Next/Random), **Upload file**, **Ideal reference**; plus the I/Q explainer. |
| `components/charts/signal-charts.tsx` | I/Q waveform, constellation, PSD, spectrogram heatmap and the measured-statistics panel for one frame. |
| `components/charts/reference-constellation.tsx` | Ideal analytic constellations (moved out of the visualization page). |
| `components/datasets/dataset-stats.tsx` | Summary tiles, class / SNR distributions, class×SNR heatmap, mean power vs SNR, file structure and channel stats. |
| `components/datasets/splits-panel.tsx` | Split creation form and split cards with leakage check and train-only statistics. |
| `components/common/iq-explainer.tsx` | Explains I = real part, Q = imaginary part of the complex baseband signal. |
| `hooks/use-api.ts` | *(updated)* `key` (refetch on change), `enabled`, and protection against out-of-order responses. |
| `lib/api.ts`, `types/api.ts` | *(updated)* Client functions and types for every new endpoint, including multipart upload. |
| `lib/utils.ts` | *(updated)* `formatBytes`, `fmt` number helpers. |
| `pages/classification.tsx`, `lib/roadmap.ts` | *(updated)* Upload format text matches the validated spec; current stage = 2. |


## Stage 3 files explained

### Backend: machine learning (`backend/app/ml/`)

| File | Purpose |
|------|---------|
| `runtime.py` | Lazy TensorFlow import. `require_tf()` raises `MLUnavailableError` with install instructions, so the API still starts without TensorFlow. Also reports runtime info. |
| `preprocessing.py` | `PreprocessingConfig` plus `prepare_batch()`, the single I/Q → network-input path for training, dataset samples and uploads. `frames_from_signal()` enforces the 128-sample contract: it rejects other lengths, or segments them only on explicit request. |
| `model.py` | `build_cnn1d()`: 4 Conv1D/BN/ReLU/MaxPool blocks, global average pooling, Dense + Dropout, then an 11-way softmax. |
| `training.py` | Background training job. Uses the split's train/val sets, with `ModelCheckpoint` (best val_loss), `EarlyStopping`, `ReduceLROnPlateau`, `CSVLogger`, and a progress callback that writes epoch metrics to SQLite and handles cancel. After training it evaluates the test split once, then saves the artefacts and the `evaluation_runs` row. |
| `evaluation.py` | `evaluate_predictions()`: accuracy, top-3, per-class and macro/weighted precision/recall/F1, confusion matrix, classification report, accuracy per SNR and per class × SNR. |
| `artifacts.py` | Layout of `storage/models/model_<id>/`: model, checkpoint, `labels.json`, `preprocessing.json`, history, test predictions. |
| `predictor.py` | Reusable inference. `Predictor` loads the model, label map and preprocessing config (cached). `predict_proba()` and `predict()` return per-frame results, and `format_prediction()` returns the predicted class, confidence, top-k and all class probabilities. |
| `train_cli.py` | `python -m app.ml.train_cli`: train from the terminal through the same code path as the API. |

### Backend: database, schemas, routes

| File | Purpose |
|------|---------|
| `models/model_record.py` | *(updated)* Adds split, config, live progress, history, summary, error, input length, classes, best epoch, training time and trained-at columns. Existing databases get them automatically. |
| `schemas/model_record.py` | *(updated)* Model read schema, training request, runtime info, prediction / sample-prediction / upload-prediction responses. |
| `api/routes/models.py` | *(rewritten)* Runtime, train, cancel, delete, evaluation, `predict/sample`, `predict/upload`. Every ML endpoint answers 503 without TensorFlow, 409 for an untrained model, and 422 for an incompatible signal. |
| `db/init_db.py` | *(updated)* Marks training jobs interrupted by a restart as `failed`, never as `trained`. |
| `requirements.txt` / `requirements-ml.txt` | *(updated)* scikit-learn added to the core requirements; `requirements-ml.txt` adds TensorFlow (Python 3.12). |

### Backend: tests

| File | Purpose |
|------|---------|
| `tests/test_ml_core.py` | Runs without TensorFlow. Covers the preprocessing layout and normalisation, identical preprocessing for the dataset and upload paths, length/NaN rejection, the segmentation rules, top-k formatting, and metrics checked against a hand-computed example. |
| `tests/test_ml_training.py` | Runs with TensorFlow. Covers real training through the API, the checkpoint and artefact files, the stored evaluation, sample prediction (top-3 + 11 probabilities that sum to 1), and upload compatibility: exact length accepted, long input refused unless segmented, short input refused. |

### Frontend

| File | Purpose |
|------|---------|
| `pages/classification.tsx` | *(rewritten)* Model selector, **Test sample** tab (held-out test frames, modulation/SNR filters, Prev/Next/Random), **Upload** tab (with an optional segmentation switch), and the results. |
| `components/classification/prediction-results.tsx` | Predicted modulation and confidence, correct/incorrect against the true label, top-3 bars, the full probability distribution chart, per-window results for segmented uploads. |
| `pages/performance.tsx` | *(rewritten)* Training form, model table with live progress / cancel / delete, and the curves and evaluation for the selected model. |
| `components/models/train-form.tsx` | Dataset/split selection (clean splits only) and hyper-parameters. |
| `components/models/training-curves.tsx` | Train vs validation accuracy and loss per epoch, with a best-checkpoint marker. |
| `components/models/evaluation-view.tsx` | Metric tiles, confusion matrix (counts / row-normalised), SNR vs accuracy, modulation-wise precision/recall/F1, per-class × SNR heatmap, classification report table. |
| `components/models/runtime-banner.tsx` | Warns when the API's Python has no TensorFlow. |
| `lib/api.ts`, `types/api.ts` | *(updated)* Client functions and types for the training, evaluation and prediction endpoints. |


## Stage 4 files explained

### Backend (`backend/app/reliability/`)

| File | Purpose |
|------|---------|
| `uncertainty.py` | Entropy, normalised entropy, top-2 margin, max probability, and MC-dropout statistics (predictive / expected entropy, mutual information, per-class std). |
| `calibration.py` | Temperature scaling (fit on val by NLL, apply), reliability-diagram bins, ECE/MCE, Brier score, NLL, plus the combined `calibration_report`. |
| `thresholds.py` | `ThresholdConfig` (configurable targets and cut-offs) and `select_thresholds`, which picks confidence thresholds from validation data and reports when a target is unattainable. |
| `assessment.py` | `levels_for` (vectorised High/Moderate/Low rule) and `assess` (a full verdict for one prediction, with warnings; "unavailable" without calibration). |
| `analysis.py` | Condition-wise analysis by SNR, class, reliability level and correct/incorrect, with histograms. `mc_analysis` covers the MC subsample. |
| `mc_dropout.py` | Clones the Keras model with always-on dropout and inference-mode BatchNorm, then runs T stochastic passes. |
| `service.py` | Calibration run (cached val/test predictions → fit → thresholds → analysis → `calibration_runs` row), `latest_calibration`, and `mc_for_frames` for single predictions. |
| `models/calibration.py` | **New table `calibration_runs`:** temperature, config, thresholds, metrics JSON. |
| `schemas/reliability.py` | Calibration request/response and assess request (validated). |
| `api/routes/reliability.py` | Calibrate, latest/all calibrations, assess. |
| `api/routes/models.py`, `schemas/model_record.py` | *(updated)* Predictions include `reliability`; optional `mc_passes`. |
| `ml/predictor.py` | *(updated)* `mc_model` and `mc_proba()` for MC-dropout inference. |
| `tests/test_reliability_core.py` | Known-answer tests, e.g. temperature fitting recovers T = 2 on synthetic over-confident data, ECE ≈ 0 on calibrated data, Brier values, threshold selection, level rules, MC statistics. |
| `tests/test_ml_training.py` | *(extended)* Uncalibrated → "unavailable", a real calibration run, calibrated + MC prediction, BatchNorm unchanged under MC, the assess endpoint. |

### Frontend

| File | Purpose |
|------|---------|
| `pages/reliability.tsx` | *(rewritten)* Model selector, calibration form, results, a random test-prediction inspector, and the confidence / calibration / correctness / uncertainty explainer. |
| `components/reliability/calibration-form.tsx` | Configurable targets, cut-offs, bins and MC settings. |
| `components/reliability/calibration-results.tsx` | Metric tiles, before/after table, level breakdown with thresholds, and all six required charts plus the MC histogram and the correct vs incorrect table. |
| `components/reliability/reliability-card.tsx` | Per-prediction verdict: level badge, warning, raw vs calibrated confidence meters with threshold ticks, entropy, margin, MC stats. |
| `components/classification/prediction-results.tsx` | *(updated)* Shows the reliability card; the probability chart shows raw vs calibrated. |
| `pages/classification.tsx` | *(updated)* Optional Monte-Carlo dropout switch. |
| `pages/settings.tsx` | *(updated)* The legacy confidence threshold is marked as unused; MC passes feed the classification page. |
