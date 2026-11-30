# API documentation

The base URL is `http://localhost:8000/api`. Interactive OpenAPI docs are served at `http://localhost:8000/docs`, in development only (hidden when `APP_ENV=production`).

**Conventions:**
- Responses are JSON. Errors are `{"detail": "..."}`.
- Unexpected server errors return a generic `{"detail": "Internal server error"}`; details go to the server log only.
- **Optional API key.** When `API_KEY` is set, endpoints marked 🔒 need the header `X-API-Key: <key>`.
- **Rate limits** apply per client IP:
  - ⚡ *inference*: 120 requests/min by default
  - 🏋 *heavy*: 10 requests/min by default
  - over the limit: **429** with a `Retry-After` header
- **Body limits:** 1 MB for JSON bodies and 6 MB for multipart; larger requests get **413**. The upload file itself is limited to 5 MB.

## Status codes used

| Code | Meaning here |
|------|--------------|
| 200 / 201 / 202 / 204 | OK / created / accepted (background job) / deleted |
| 400 | Invalid reference, e.g. a dataset that isn't ingested or a path outside storage |
| 401 | API key required or wrong |
| 404 | Unknown id, or nothing stored yet (e.g. no trained model) |
| 409 | Wrong state (not trained, already running, ingestion busy) |
| 413 | Body too large |
| 415 | Unsupported content type (`/predict`) |
| 422 | Validation failure, including incompatible signals |
| 429 | Rate limit |
| 503 | TensorFlow not installed in the API's Python |

## Required demo endpoints

### `GET /health`
```json
{"status": "ok", "version": "1.0.0", "database": true, "tensorflow": true}
```

### `GET /modulation-classes`
Returns the 11 RadioML 2016.10a classes: `[{index, name, type: digital|analog, family, description}]`.

### `POST /predict` ⚡
Classifies a signal. It accepts **either** of two body types.

**JSON, a dataset frame:**
```json
{"index": 1234, "model_id": 1, "dataset_id": 1, "mc_passes": 30}
```
- `model_id` is optional and defaults to the latest trained model.
- `dataset_id` defaults to the model's own dataset.
- `mc_passes` is 0 (off) or 2–200.

**multipart/form-data, an uploaded file:**
- `file`: required, `.npy` or `.csv`
- `model_id`: optional
- `segment`: `true` / `false`
- `mc_passes`: optional

The response shape, abridged, is shown below. A dataset frame also returns `true_class`, `snr_db`, `correct`, `split_subset` and `warning`. An upload also returns `filename`, `layout`, `n_samples`, `n_windows`, `discarded_samples`, `notes` and `windows`.
```json
{
  "source": "dataset",
  "prediction": {"predicted_class": "QPSK", "confidence": 0.71,
                 "top_k": [{"rank": 1, "class": "QPSK", "probability": 0.71}, "..."],
                 "probabilities": [{"class": "8PSK", "probability": 0.02}, "... 11 entries"]},
  "reliability": {"raw_confidence": 0.71, "calibrated_confidence": 0.64, "temperature": 1.31,
                  "entropy_normalized": 0.33, "margin": 0.52, "level": "moderate",
                  "warning": "Moderate reliability: ...", "thresholds": {"...": "..."},
                  "mc_dropout": {"passes": 30, "mutual_information": 0.012, "predicted_class_std": 0.04}},
  "history_id": 17
}
```
*The numbers above illustrate the shape only; they are not model outputs.* Every call writes one row to the prediction history.

### `POST /analyze-signal` ⚡
multipart `file` (+ `normalization`: `none|unit_energy|max_abs`, `psd_nperseg`, `spec_nperseg`). It validates the I/Q file and returns the waveform, amplitude/phase, PSD, spectrogram and frame statistics. The file is not stored.

### `GET /model-metrics?model_id=`
Returns the stored test-split evaluation of a model, or of the latest trained model when `model_id` is omitted:
- accuracy and top-3 accuracy
- per-class and macro/weighted precision, recall and F1
- confusion matrix and classification report
- SNR-wise accuracy, and per-class × SNR accuracy

It also includes the training history. Answers 404 when nothing has been trained.

### `GET /reliability-metrics?model_id=`
Returns the latest calibration run:
- temperature and thresholds
- before/after ECE, MCE, Brier and NLL on validation and test
- reliability diagrams and histograms
- condition-wise analysis and the MC-dropout summary

If the model hasn't been calibrated, the response is `{"calibrated": false}`.

### `GET /snr-analysis?model_id=`
Per SNR level:
- frames and accuracy, from the evaluation
- if calibrated: mean raw and calibrated confidence, mean entropy, the share of uncertain predictions, and accuracy per reliability level

Also returns the per-class × SNR accuracy matrix.

## Resource endpoints

| Method | Path | Notes |
|--------|------|-------|
| GET | `/system/status` | DB, tables, counts (datasets, models, trained, calibrations, predictions), installed packages |
| GET | `/datasets/files` | raw files in `storage/datasets/` |
| GET · POST 🔒 | `/datasets` | list / register (`file_path` must resolve inside `storage/datasets/`) |
| GET · DELETE 🔒 | `/datasets/{id}` | delete removes the processed cache; the raw file is never deleted |
| POST 🔒🏋 | `/datasets/{id}/ingest` | 202; one ingestion at a time |
| GET | `/datasets/{id}/statistics` | computed at ingestion |
| GET | `/datasets/{id}/samples` | filter `modulation`, `snr_db`, `split_id` + `subset`, `offset`, `limit ≤ 500` |
| GET ⚡ | `/datasets/{id}/samples/{index}` | frame analysis (`normalization`, `psd_nperseg`, `spec_nperseg`) |
| GET · POST 🔒🏋 | `/datasets/{id}/splits` | create: `strategy`, `seed`, ratios summing to 1 |
| DELETE 🔒 | `/datasets/{id}/splits/{sid}` | |
| GET | `/signals/format` | machine-readable upload specification |
| POST ⚡ | `/signals/analyze` | same as `/analyze-signal` |
| GET | `/models/runtime` | TensorFlow availability, version, whether a job is running |
| GET | `/models` · `/models/{id}` | config, live progress, history, summary |
| POST 🔒🏋 | `/models/train` | 202; one job at a time; split must have passed the leakage check |
| POST 🔒 | `/models/{id}/cancel` | |
| DELETE 🔒 | `/models/{id}` | removes artefacts; history rows keep `model_name` |
| GET | `/models/{id}/evaluation` | stored test evaluation |
| GET | `/models/{id}/report?format=markdown\|json` | downloadable evaluation report |
| POST ⚡ | `/models/{id}/predict/sample` · `/predict/upload` | the resource-style equivalents of `/predict` |
| POST 🔒🏋 | `/reliability/models/{id}/calibrate` | `n_bins`, targets, cut-offs, `mc_passes × mc_samples ≤ 1e6` |
| GET | `/reliability/models/{id}/calibration` · `/calibrations` | latest / all |
| POST ⚡ | `/reliability/models/{id}/assess` | `{probabilities: [...]}` → reliability verdict |
| GET | `/predictions` | `model_id`, `level`, `source`, `offset`, `limit ≤ 500` |
| GET | `/predictions/summary` · `/predictions/export.csv` | counts / CSV download |
| DELETE 🔒 | `/predictions/{id}` · `/predictions?model_id=` | delete one / clear (audit-logged) |
| GET · PUT 🔒 | `/settings` · POST 🔒 `/settings/reset` | |
| GET | `/evaluations` | all evaluation runs |

## Examples (PowerShell / curl)

```powershell
curl http://localhost:8000/api/health
curl -X POST http://localhost:8000/api/predict -H "Content-Type: application/json" -d '{"index": 42}'
curl -X POST http://localhost:8000/api/predict -F "file=@signal.npy" -F "segment=true"
curl -X POST http://localhost:8000/api/analyze-signal -F "file=@signal.csv"
curl "http://localhost:8000/api/snr-analysis"
curl -o report.md "http://localhost:8000/api/models/1/report?format=markdown"
```
