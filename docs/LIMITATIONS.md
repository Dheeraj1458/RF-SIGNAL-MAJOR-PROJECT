# Limitations and future scope

## Limitations

### Data
- **Synthetic dataset.**
  - RadioML 2016.10a is generated in GNU Radio with simulated channel effects.
  - Accuracy on it does not transfer directly to over-the-air captures from a real SDR.
- **Missing metadata.**
  - The file contains no sample rate, carrier frequency, samples-per-symbol or channel parameters.
  - All frequency axes are normalised.
  - Uploads cannot be checked for matching capture conditions; every upload response says so.
- **Possible frame overlap.**
  - Frames are cut from longer generated sequences, and the file does not record their origin.
  - The leakage check detects *exact* duplicates only. Partial overlap between neighbouring frames cannot be ruled out, and may make test accuracy slightly optimistic.
- **Class confusions reported in the literature.** Published work on this dataset reports that AM-DSB vs WBFM and QAM16 vs QAM64 are hard to separate, and that all classes collapse at low SNR. Check your own confusion matrix rather than assuming this.

### Model
- **Fixed input length.** The model sees exactly 128 complex samples. Other lengths must be segmented explicitly, and shorter signals are rejected.
- **Closed set.** The classifier always picks one of the 11 classes. An unknown modulation or pure noise still gets a label. Low reliability and high entropy are the only hints, and they are not a guaranteed out-of-distribution detector.
- **Single architecture, CPU-only training.** One 1D-CNN; on native Windows, TensorFlow has no GPU support.

### Reliability
- **Global temperature.** Temperature scaling uses one global T, and calibration can still differ per SNR. The SNR-wise charts show this, but nothing corrects for it.
- **Approximate epistemic uncertainty.** MC dropout uses a single dropout layer, so its uncertainty estimate is approximate.
- **Thresholds may not be attainable.** Reliability thresholds hold *on the validation distribution*. If a target accuracy can't be reached, the level is reported as unattainable.

### System
- **Single-user tool.**
  - There are no user accounts; the optional API key is one shared secret.
  - The rate limiter is in-memory and per process.
  - SQLite allows one writer at a time.
- **Jobs inside the API process.** Training and ingestion run as background work in the API process. A restart marks them failed, by design they are never silently "trained".

## Future scope

1. **Real-world validation:**
   - capture signals with an SDR (RTL-SDR, HackRF, USRP) and evaluate domain shift
   - add fine-tuning or domain adaptation
2. **Larger datasets and richer models:**
   - RadioML 2018.01A (24 classes, 1024-sample frames)
   - ResNet / CNN-LSTM / transformer architectures and model comparison
3. **Better uncertainty:**
   - deep ensembles
   - SNR-conditional temperature
   - conformal prediction sets with coverage guarantees
   - dedicated out-of-distribution detection
4. **SNR estimation** as an auxiliary output, so reliability can be conditioned on it at inference.
5. **Streaming inference** from live I/Q (WebSocket), with sliding windows.
6. **Deployment:**
   - containerisation; Postgres for concurrent use
   - a job queue (Celery/RQ) for training
   - multi-user authentication (OIDC)
   - Redis-backed rate limiting
7. **Model export** to TFLite / ONNX for edge devices.
