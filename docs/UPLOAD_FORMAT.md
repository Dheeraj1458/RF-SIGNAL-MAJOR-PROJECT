# External signal upload format

Endpoint: `POST /api/signals/analyze` (multipart form). You can fetch the machine-readable spec from `GET /api/signals/format`. The validation is implemented in `backend/app/data/uploads.py`. Uploaded files are analysed in memory and **not stored**.

## Accepted files

### `.npy` (NumPy, saved with `np.save`)

| Layout | Meaning |
|--------|---------|
| real array `(2, N)` | row 0 = I, row 1 = Q (same layout as a RadioML frame) |
| real array `(N, 2)` | column 0 = I, column 1 = Q |
| complex array `(N,)` | x[n] = I[n] + jQ[n] |

The file is loaded with `allow_pickle=False`. Object arrays and pickled content are rejected.

### `.csv` (UTF-8 text)

```
I,Q
0.0123,-0.0041
0.0087,0.0102
...
```

- Exactly two numeric columns per row, comma-separated, one complex sample per row.
- An optional **single** header row is allowed (any non-numeric first row).
- Blank lines are ignored.

## Validation rules

| Rule | Error if violated |
|------|-------------------|
| extension is `.npy` or `.csv` | `Unsupported file type` |
| file size ≤ 5 MB, non-empty | `File exceeds 5 MB limit` / `File is empty` |
| 16 ≤ N ≤ 8192 samples | `Signal has N samples; must be between 16 and 8192` |
| every value finite | `Signal contains NaN or infinite values` |
| not all zeros | `Signal is all zeros` |
| numeric dtype (`.npy`) | `Unsupported dtype …` |
| one axis of length 2 (`.npy` real) | `One axis must have length 2 (I and Q)` |
| two columns per row (`.csv`) | `Line k: expected 2 columns (I,Q)` |

A `(2, 2)` real array is read as `(2, N)`, i.e. rows are I and Q.

The format has no sample-rate field, so frequency axes are shown in normalised units (cycles/sample).

## Examples

```python
import numpy as np

# Complex tone at 0.1 cycles/sample
x = np.exp(2j * np.pi * 0.1 * np.arange(256))
np.save("tone.npy", x)                                 # complex (N,)
np.save("tone_iq.npy", np.stack([x.real, x.imag]))      # real (2, N)
np.savetxt("tone.csv", np.c_[x.real, x.imag], delimiter=",", header="I,Q", comments="")
```
