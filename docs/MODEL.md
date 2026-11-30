# Stage 3: 1D-CNN modulation classifier

## Input

Each RadioML frame is a `(2, 128)` array: row 0 = I (real part), row 1 = Q (imaginary part) of the complex baseband signal x[n] = I[n] + jQ[n]. See [DATASET.md](DATASET.md).

`app/ml/preprocessing.py` is the **only** path from I/Q data to network input. It is used for:
- training frames
- dataset samples sent to `/predict/sample`
- uploaded signals sent to `/predict/upload`

The pipeline is:

1. **Validate.** Shape `(B, 2, L)` with `L` equal to the model's frame length (128), and all values finite.
2. **Normalise each frame.** The default is unit energy, mean(I² + Q²) = 1. Each frame uses only its own values, so this cannot leak information between splits, and it makes uploads independent of absolute scale.
3. **Transpose** to channels-last `(B, L, 2)` for `Conv1D`.

The configuration is saved with every model (`preprocessing.json`) and reloaded at inference. Training and inference therefore cannot drift apart.

### Upload compatibility

Uploads are never silently reshaped:

| Upload length N | Behaviour |
|-----------------|-----------|
| N = 128 | classified as one frame |
| N < 128 | **rejected** (422): padding would change the signal |
| N > 128, segmentation off | **rejected** (422), with a message offering segmentation |
| N > 128, segmentation on | split into ⌊N/128⌋ consecutive, non-overlapping windows. Probabilities are averaged across windows; the trailing N mod 128 samples are reported as discarded |

Format errors (wrong extension, shape, NaN, all zeros, size) are rejected by the Stage-2 validator in `app/data/uploads.py`. Every upload response also states that its sample rate and samples-per-symbol **cannot be verified** against RadioML. The file format has no such fields.

## Architecture (`app/ml/model.py`)

```
Input (128, 2)
Conv1D 64 k7  → BN → ReLU → MaxPool 2      (64, 64)
Conv1D 64 k5  → BN → ReLU → MaxPool 2      (32, 64)
Conv1D 128 k5 → BN → ReLU → MaxPool 2      (16, 128)
Conv1D 128 k3 → BN → ReLU → MaxPool 2      (8, 128)
GlobalAveragePooling1D                     (128)
Dense 128 ReLU → Dropout p                 (128)
Dense 11 softmax                           (11)
```

I and Q enter as two channels, so the first convolution combines them, i.e. it operates on the complex sample. L2 weight decay is 1e-4. The dropout layer is kept for Monte-Carlo-dropout uncertainty in Stage 4.

## Training (`app/ml/training.py`)

| Setting | Default |
|---------|---------|
| Loss | sparse categorical cross-entropy |
| Optimiser | Adam, lr 1e-3 |
| Batch size | 256 |
| Max epochs | 40 |
| Early stopping | val_loss, patience 8, restore best weights |
| LR schedule | ReduceLROnPlateau(val_loss, ×0.5, patience 4) |
| **Checkpointing** | `ModelCheckpoint(val_loss, save_best_only)` → `checkpoint_best.keras` |
| Seed | 42 (`keras.utils.set_random_seed`) |

The process:
- Training uses the split's **train** frames, and validation uses its **val** frames.
- The **test** frames are touched exactly once, after training, by `evaluate_predictions`.
- A model becomes `trained` only after the following are all written:
  - the model file
  - the label map
  - the preprocessing config
  - the history
  - the stored evaluation
- Cancelled, failed or interrupted runs never become `trained`.

Saved artefacts (`storage/models/model_<id>/`):
- `model.keras`
- `checkpoint_best.keras`
- `labels.json` (index → class)
- `preprocessing.json`
- `training_config.json`
- `history.json` / `history.csv`
- `test_predictions.npz` (probabilities, labels, SNRs for Stage-4 calibration)

## Evaluation (`app/ml/evaluation.py`, test split)

The evaluation reports:
- accuracy and top-3 accuracy
- precision, recall and F1 per class, plus macro and weighted averages
- the confusion matrix (rows = true, columns = predicted)
- the scikit-learn classification report
- accuracy per SNR, and accuracy per class at each SNR

It is stored as JSON in the `evaluation_runs` table and shown on the Model Performance page.

## Prediction API

| Endpoint | Input | Output |
|----------|-------|--------|
| `POST /api/models/{id}/predict/sample` | `{index, dataset_id?}` | predicted class, confidence, top-3, all 11 probabilities, true class, SNR, which split the frame belongs to (with a warning if it is train/val) |
| `POST /api/models/{id}/predict/upload` | multipart `file`, `segment` | same prediction (mean over windows when segmented), per-window results, compatibility notes |

Reusable Python API:

```python
from app.ml.predictor import get_predictor, format_prediction
p = get_predictor(model_id)
probs = p.predict_proba(frames)            # frames: (K, 2, 128) raw I/Q
result = format_prediction(probs[0], p.classes, top_k=3)
```
