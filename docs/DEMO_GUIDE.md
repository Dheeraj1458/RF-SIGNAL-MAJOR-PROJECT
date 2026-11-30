# Project execution guide and faculty demonstration checklist

## A. One-time preparation (the day before)

Training on CPU takes a while, so **do it before the demo**.

1. Install everything as described in [INSTALL.md](INSTALL.md). Use Python 3.12, and confirm TensorFlow imports.
2. Put `RML2016.10a_dict.pkl` in `backend/storage/datasets/`.
3. Start both servers (section B).
4. **Dataset Explorer:**
   - Press **Register & ingest** and wait for the status to become `ready`.
   - Create a split with the defaults: stratified random, seed 42, 70/15/15. Confirm the **No leakage** badge.
5. **Model Performance:**
   - Press **Start training** with the defaults.
   - Alternatively, use the terminal for a long run:
     ```powershell
     cd backend; .\.venv\Scripts\Activate.ps1
     python -m app.ml.train_cli --dataset-id 1 --split-id 1 --epochs 40
     ```
   - Wait for status `trained`.
6. **Reliability Analyzer:**
   - Press **Run calibration** with the defaults (MC passes 30).
   - Note the temperature, the ECE before/after, and the test accuracy of each reliability level.
7. Download the **Report (.md)** from Model Performance and keep it as a backup copy of the results.
8. Prepare two upload files for the live demo:
   ```powershell
   cd backend
   python -c "import numpy as np; x=np.exp(2j*np.pi*0.05*np.arange(128)); np.save('demo_tone.npy', x)"
   python -c "import numpy as np; np.savetxt('demo_bad.csv', np.ones((10,3)), delimiter=',')"
   ```
   `demo_tone.npy` is a valid 128-sample complex tone that belongs to none of the 11 classes, which makes it a good uncertainty demo. `demo_bad.csv` has 3 columns, so it is rejected.

> Record the numbers your run produces. Present them as measured on your split. This project deliberately contains no pre-filled results.

## B. Starting the system (demo day)

```powershell
# Terminal 1: backend
cd backend
.\.venv\Scripts\Activate.ps1
uvicorn app.main:app --port 8000

# Terminal 2: frontend
cd frontend
npm run dev
```

Open http://localhost:5173. The top bar should show a green **API v1.0.0** pill. To check the backend directly, visit http://localhost:8000/api/health.

## C. Suggested demo flow (10–15 minutes)

| # | Page | What to show | What to say |
|---|------|--------------|-------------|
| 1 | Overview | Live status tiles (API, DB, datasets, trained models, calibrations, predictions), pipeline stages | "Every number on this page comes from the backend." |
| 2 | Dataset Explorer | File structure, SHA-256, class/SNR distribution, class×SNR heatmap, mean power vs SNR, split with leakage report | "Statistics are computed from the file; metadata the file lacks, like the sample rate, is listed rather than assumed." |
| 3 | Signal Visualization | Pick QPSK at +18 dB, then at −20 dB: waveform, constellation, PSD, spectrogram; Ideal reference tab; the I/Q explainer | "I is the real part and Q the imaginary part of x[n]; the spectrum is two-sided because the signal is complex." |
| 4 | Model Performance | Training curves with the best epoch marked, accuracy, macro P/R/F1, confusion matrix, per-class bars, SNR vs accuracy, classification report, report download | "Accuracy rises with SNR; these are test-split numbers, used once after training." |
| 5 | Signal Classification | A test frame at high SNR (likely High reliability), then one at −20 dB (likely Low, with a warning); enable MC dropout; show top-3 and raw vs calibrated probabilities | "Confidence is not correctness: the level comes from thresholds validated on held-out data." |
| 6 | Signal Classification → Upload | `demo_bad.csv` is rejected with its reason. `demo_tone.npy` gets a prediction, and the reliability card shows how certain the model is. Then a 256-sample file: refused until *Segment* is enabled | "Incompatible inputs are never silently accepted." |
| 7 | Reliability Analyzer | Temperature, ECE/Brier before vs after, reliability diagram, confidence histogram (correct vs incorrect), SNR vs confidence, modulation-wise reliability, entropy/MI distributions, level accuracies | "Fitted on validation, evaluated on test." |
| 8 | Prediction History | The predictions just made, with levels and raw/calibrated confidence; filter by Low; export CSV | "Stored in SQLite without the raw signal." |
| 9 | API docs | http://localhost:8000/docs: `/predict`, `/snr-analysis`, `/model-metrics` | "The dashboard uses only these endpoints." |
| 10 | Tests | `python -m pytest -q` in `backend` | "98 automated tests, including security and calibration maths." |

## D. Faculty demonstration checklist

**Before the session**
- [ ] Python 3.12 venv active; `python -c "import tensorflow"` works
- [ ] `RML2016.10a_dict.pkl` ingested, status `ready`
- [ ] A split exists with **No leakage**
- [ ] At least one model is `trained`; its report has been downloaded
- [ ] The model is calibrated (Reliability Analyzer shows a calibration badge)
- [ ] `demo_tone.npy` and `demo_bad.csv` are prepared
- [ ] `python -m pytest -q` passes
- [ ] Laptop on mains power; other heavy apps closed

**Final requirements, with where to show each**

| # | Requirement | Where to demonstrate | ✓ |
|---|-------------|----------------------|---|
| 1 | Runs locally | Two terminals, `localhost:5173` + `:8000` | [ ] |
| 2 | All 11 modulation classes | `GET /api/modulation-classes`; Dataset Explorer class distribution; 11-bar probability chart | [ ] |
| 3 | Prediction confidence displayed | Signal Classification headline + reliability card | [ ] |
| 4 | Uncertainty warnings work | Low-SNR test frame or `demo_tone.npy` → *"The model is uncertain about this signal."* | [ ] |
| 5 | Reliability evaluated with calibration metrics | Reliability Analyzer: ECE, MCE, Brier, NLL before/after; reliability diagram | [ ] |
| 6 | SNR-wise analysis | Model Performance SNR vs accuracy; Reliability SNR charts; `GET /api/snr-analysis` | [ ] |
| 7 | Charts use actual results | Download the report; numbers match the pages (all read from SQLite) | [ ] |
| 8 | No fabricated values | Before training, pages show empty states / 404, not numbers; uncalibrated predictions say "not assessed" | [ ] |
| 9 | All pages connected to the backend | Stop the backend: top bar shows "API offline" and pages show errors; `test_every_frontend_api_call_exists_in_backend` | [ ] |
| 10 | Existing modules intact | Full test suite green | [ ] |

**Likely questions, and where the answers are**
- *Why per-frame normalisation?* See [SIGNAL_PROCESSING.md §3](SIGNAL_PROCESSING.md).
- *How do you avoid data leakage?* See [DATASET.md §4](DATASET.md).
- *Why not trust softmax confidence?* See [RELIABILITY.md](RELIABILITY.md) and the before/after ECE.
- *What does MC dropout add?* Epistemic uncertainty (mutual information); see the MI histogram.
- *Limitations?* See [LIMITATIONS.md](LIMITATIONS.md).
- *Is it secure?* See [SECURITY.md](SECURITY.md).
