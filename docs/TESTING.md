# Testing documentation

## How to run

```powershell
cd backend
python -m pytest -q                 # whole suite
python -m pytest -q tests/test_security.py -v
cd ..\frontend
npm run build                       # TypeScript type-check + production build
npm audit                           # dependency advisories
```

The tests never touch `backend/storage/`. `tests/conftest.py` points the app at a fresh temporary directory, a temporary SQLite file and a **test-only** pickle that has the RadioML 2016.10a *structure* (11 classes × 3 SNRs × 20 frames of random noise). Accuracy on noise is chance-level, so **no test asserts model accuracy**. Tests check behaviour, correctness of the maths, and contracts.

## Last verified run

| Environment | Result |
|-------------|--------|
| Python 3.14 (no TensorFlow) | **86 passed, 1 skipped** (the TensorFlow module skips itself) |
| Python 3.12 + TensorFlow 2.20 | **98 passed** |
| Frontend `npm run build` (Vite 6.4.6) | passes |
| `npm audit` | 0 vulnerabilities |
| `pip-audit` (both environments) | no known vulnerabilities |

## Coverage by requirement

| Requirement | Tests |
|-------------|-------|
| **Dataset loading** | `test_dsp_and_data.py`:<br>• loader structure and ordering<br>• unknown class rejected<br>• bad shape rejected<br>• malicious pickle blocked<br>• statistics counts |
| **Signal preprocessing** | `test_dsp_and_data.py`: complex round-trip, normalisations, train-only standardiser, two-sided PSD, spectrogram shape.<br>`test_ml_core.py`: model input layout, identical dataset/upload preprocessing, length/NaN rejection, segmentation rules |
| **Splits / leakage** | `test_dsp_and_data.py`: disjoint + stratified (both strategies), reproducible, ratio validation, planted duplicate detected |
| **Model inference** | `test_ml_training.py`:<br>• real training through the API<br>• checkpoint and artefact files<br>• sample prediction (top-3, 11 probabilities summing to 1)<br>• upload prediction |
| **All API endpoints** | `test_api.py`, `test_dataset_api.py`, `test_stage5_api.py`, `test_ml_training.py`: health, modulation classes, `/predict` (JSON + multipart), `/analyze-signal`, `/model-metrics`, `/reliability-metrics`, `/snr-analysis`, datasets, splits, models, calibration, assess, history, reports, settings |
| **Invalid signal uploads** | `test_dsp_and_data.py::test_upload_rejections` (7 cases).<br>`test_security.py`: `.npy` magic check, binary CSV, pickled `.npy`, oversize body (413).<br>`test_ml_training.py`: short/long uploads refused unless segmented |
| **Uncertainty calculations** | `test_reliability_core.py`: entropy and margin extremes, MC mutual information (0 when passes agree, > 0 when they disagree), level rules, MI override.<br>`test_ml_training.py`: MC dropout gives std > 0 with BatchNorm weights unchanged |
| **Calibration** | `test_reliability_core.py`:<br>• T recovered ≈ 2 on synthetic over-confident data<br>• T ≈ 1 and ECE < 2 % on calibrated data<br>• T = 1 is the identity<br>• Brier known values<br>• bin partition<br>• threshold meets target<br>• uninformative model hits the T bound<br>`test_ml_training.py`: real calibration run (accuracy unchanged, val NLL not worse) |
| **Frontend–backend integration** | `test_stage5_api.py::test_every_frontend_api_call_exists_in_backend` parses `frontend/src/lib/api.ts` and asserts that every called path is a real backend route. Also `test_api.py::test_cors_preflight` and `test_security.py::test_cors_only_configured_origins` |
| **Database operations** | `test_stage5_api.py::test_prediction_history_db_operations` (insert, list, summary, CSV, delete, clear), `test_dataset_api.py` (CRUD + cascade), `test_api.py::test_settings_roundtrip`; migration of a Stage-1 DB verified manually |
| **Honesty (no fabricated values)** | uncalibrated predictions are `unavailable`; metrics endpoints return 404 before training; the report of an untrained model says "No stored evaluation" |
| **Security** | `test_security.py`: headers, CORS, body limits, rate limit 429, API key 401, production config guards, path traversal (4 variants), filename sanitising, generic 500, CSV formula injection, settings bounds |

## Manual end-to-end check (performed)

With the backend running in the TensorFlow environment on throwaway storage, the following was exercised over HTTP:
- register, ingest, split, train (3 epochs), calibrate
- `/predict` JSON and multipart (the 256-sample upload was refused with 422, then accepted with segmentation into 2 windows)
- `/analyze-signal`, `/model-metrics`, `/reliability-metrics`, `/snr-analysis`, the prediction history and the Markdown report
- a CORS preflight from `http://localhost:5173`

All behaved as specified. Noise data gave a test accuracy of 9.09 % (chance level, 1/11), and calibration drove T to its upper bound, which the UI now flags.

Not automated:
- visual layout and responsiveness of the pages (check in a browser at phone and desktop widths)
- results on the real RadioML file: train once and inspect them
