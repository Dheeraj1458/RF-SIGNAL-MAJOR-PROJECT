# Installation guide

## 1. Prerequisites

| Tool | Version | Why |
|------|---------|-----|
| Python | **3.12** (3.10–3.12 supported) | TensorFlow publishes no wheels for 3.13/3.14 |
| Node.js | 20 LTS or newer (22 tested) | Vite 6 frontend |
| Disk | ~3 GB free | TensorFlow (~1.5 GB) + RadioML file (~600 MB) + cache |
| RAM | 8 GB recommended | Ingesting the full RadioML 2016.10a file peaks around 1–2 GB |

Windows (PowerShell):

```powershell
winget install Python.Python.3.12
winget install OpenJS.NodeJS.LTS
py -0          # should list -V:3.12
node -v; npm -v
```

> On native Windows, TensorFlow runs on the **CPU**. GPU training requires WSL2 or Linux with CUDA.

## 2. Backend

```powershell
cd backend
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt                 # API, NumPy, SciPy, scikit-learn
pip install "tensorflow>=2.17,<2.21"            # deep learning (Python 3.12 only)
pip install -r requirements-dev.txt             # pytest + httpx (tests)
copy .env.example .env                          # optional; defaults work for local use
python -c "import tensorflow as tf; print(tf.__version__)"
```

> `requirements-ml.txt` currently contains only comments, so TensorFlow is installed explicitly above.

Without TensorFlow (any Python 3.10–3.14), the dataset pipeline, signal visualisation and dashboard still work. Training, classification and calibration endpoints answer **503 TensorFlow unavailable**, and the UI shows a banner saying so.

## 3. Dataset

1. Download `RML2016.10a.tar.bz2` from DeepSig's datasets page. Accept the licence there.
2. Extract `RML2016.10a_dict.pkl` and place it in `backend/storage/datasets/`.
3. Optionally, inspect it without starting the server:
   ```powershell
   python -m app.data.radioml storage/datasets/RML2016.10a_dict.pkl
   ```

## 4. Frontend

```powershell
cd frontend
npm install
copy .env.example .env      # optional: VITE_API_URL (default http://localhost:8000/api)
```

## 5. Run

```powershell
# terminal 1
cd backend; .\.venv\Scripts\Activate.ps1
uvicorn app.main:app --reload --port 8000        # http://localhost:8000/docs

# terminal 2
cd frontend
npm run dev                                       # http://localhost:5173
```

The SQLite database (`backend/storage/rf_signal.db`) and its tables are created on first start. Databases from earlier stages are upgraded in place: missing columns are added and nothing is dropped.

## 6. Verify

```powershell
cd backend; python -m pytest -q        # full suite (TensorFlow tests skip if TF is absent)
cd ..\frontend; npm run build          # type-check + production build
```

## Troubleshooting

| Symptom | Cause / fix |
|---------|-------------|
| `No matching distribution found for tensorflow` | The venv is Python 3.13/3.14. Recreate it with `py -3.12 -m venv .venv`. |
| `DLL load failed while importing _pywrap_tensorflow_internal` | Install the latest *Microsoft Visual C++ Redistributable (x64)* and use the python.org build of Python 3.12. (In one standalone Python build used during testing, this appeared only when TensorFlow was the first import; the app itself imports NumPy and SciPy first.) |
| Dashboard shows "API offline" | The backend isn't running on :8000, or `VITE_API_URL` points elsewhere. |
| `Port 5173 is already in use` | Another Vite dev server is running. Stop it, or run `npm run dev -- --port 5174` and add that origin to `CORS_ORIGINS`. |
| 429 Too Many Requests | Rate limit reached. Wait, or raise `RATE_LIMIT_*` in `backend/.env`. |
| 401 Missing or invalid API key | `API_KEY` is set in `backend/.env`. Set the same value as `VITE_API_KEY` in `frontend/.env`, or unset it for local use. |
| Ingestion status `error` | The message on the dataset row gives the reason, e.g. wrong file or unknown class names. |
