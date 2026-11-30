# RF Signal Intelligence

**RF Signal Modulation Classification with Reliability and Uncertainty Analysis**: ECE Major Project.

A local web application that:
- ingests the **RadioML 2016.10a** dataset
- visualises I/Q signals (waveform, constellation, PSD, spectrogram)
- trains a **1D-CNN** to recognise **11 modulation types**
- for every prediction, reports how far it can be trusted:
  - raw vs **calibrated confidence** (temperature scaling)
  - **entropy**, **top-2 margin** and optional **Monte-Carlo-dropout** uncertainty
  - a **High / Moderate / Low** reliability level, with thresholds validated on held-out data
- evaluates reliability with **ECE, Brier score and reliability diagrams**, by SNR and by modulation
- stores every prediction in SQLite and exports evaluation reports

> **No result in this repository is pre-filled.**
> - Accuracy, confidence and calibration figures appear only after you ingest the dataset and train/calibrate a model yourself.
> - Before that, pages show empty states, and metrics endpoints answer 404.
> - A prediction made before calibration is marked "reliability not assessed".

| Supported classes (11) | |
|---|---|
| Digital | 8PSK, BPSK, QPSK, PAM4, QAM16, QAM64, CPFSK, GFSK |
| Analog | AM-DSB, AM-SSB, WBFM |

## Quick start (Windows PowerShell)

```powershell
# backend (Python 3.12 required for TensorFlow)
cd backend
py -3.12 -m venv .venv; .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install "tensorflow>=2.17,<2.21"
pip install -r requirements-dev.txt
uvicorn app.main:app --reload --port 8000

# frontend (second terminal, Node 20+)
cd frontend
npm install
npm run dev            # open http://localhost:5173
```

Then:
1. Put `RML2016.10a_dict.pkl` in `backend/storage/datasets/`.
2. **Dataset Explorer:** *Register & ingest*, then create a split.
3. **Model Performance:** *Start training*.
4. **Reliability Analyzer:** *Run calibration*.
5. **Signal Classification:** classify test frames or uploaded `.npy` / `.csv` files.

Full instructions: **[docs/INSTALL.md](docs/INSTALL.md)**. Demo walkthrough and faculty checklist: **[docs/DEMO_GUIDE.md](docs/DEMO_GUIDE.md)**.

## Dashboard

| Page | Purpose |
|------|---------|
| Overview | Live system status, counts, latest model's stored test metrics, project pipeline |
| Dataset Explorer | Files in storage, ingestion, file structure, class/SNR statistics, leakage-checked splits |
| Signal Visualization | Dataset frames or uploads: I/Q waveform, constellation, Welch PSD, STFT spectrogram, ideal reference constellations, I/Q explainer |
| Signal Classification | Test frame or upload → predicted modulation, confidence, top-3, full distribution (raw vs calibrated), reliability level and warning, optional MC dropout |
| Reliability Analyzer | Calibration run; before/after ECE/MCE/Brier/NLL; reliability diagram; confidence and uncertainty histograms; SNR- and modulation-wise reliability |
| Prediction History | Every stored prediction with confidence, uncertainty and reliability; filters; CSV export |
| Model Performance | Training (live curves, cancel), accuracy, macro P/R/F1, confusion matrix, per-class and SNR-wise accuracy, classification report, report export |
| Settings | Theme, connection, pipeline configuration |

## Documentation

| Document | Contents |
|----------|----------|
| [INSTALL.md](docs/INSTALL.md) | Installation guide and troubleshooting |
| [ARCHITECTURE.md](docs/ARCHITECTURE.md) | System architecture, data flow, design decisions, database tables |
| [DATASET.md](docs/DATASET.md) | RadioML 2016.10a structure, I/Q representation, normalisation, leakage-free splits |
| [SIGNAL_PROCESSING.md](docs/SIGNAL_PROCESSING.md) | Signal processing methodology (statistics, normalisation, PSD, STFT, model input) |
| [MODEL.md](docs/MODEL.md) | CNN architecture, preprocessing contract, training, checkpointing, evaluation |
| [RELIABILITY.md](docs/RELIABILITY.md) | Uncertainty methodology, temperature scaling, ECE/Brier, thresholds, condition-wise analysis |
| [UPLOAD_FORMAT.md](docs/UPLOAD_FORMAT.md) | Validated external I/Q upload format |
| [API.md](docs/API.md) | API documentation (all endpoints, status codes, examples) |
| [TESTING.md](docs/TESTING.md) | Test suite, coverage by requirement, last verified run |
| [SECURITY.md](docs/SECURITY.md) | Security audit report and production checklist |
| [LIMITATIONS.md](docs/LIMITATIONS.md) | Limitations and future scope |
| [DEMO_GUIDE.md](docs/DEMO_GUIDE.md) | Execution guide and faculty demonstration checklist |
| [PROJECT_STRUCTURE.md](docs/PROJECT_STRUCTURE.md) | Folder tree and an explanation of every source file |

## Tech stack

React 18 · Vite 6 · TypeScript · Tailwind CSS · shadcn/ui (Radix) · Plotly · FastAPI · SQLAlchemy 2 + SQLite · NumPy · SciPy · scikit-learn · TensorFlow/Keras 2.20

## Tests

```powershell
cd backend; python -m pytest -q     # 98 passed with TensorFlow (86 + 1 skipped module without)
cd frontend; npm run build          # type-check + production build
```
