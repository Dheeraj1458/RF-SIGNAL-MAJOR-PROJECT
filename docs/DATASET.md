# RadioML 2016.10a: dataset structure and I/Q representation

## 1. I/Q: how a radio signal becomes numbers

A radio transmitter shifts an information-bearing signal up to a carrier frequency *f*<sub>c</sub>. A receiver reverses this by mixing the received RF signal with two local oscillators that are 90° apart, cos(2π*f*<sub>c</sub>*t*) and −sin(2π*f*<sub>c</sub>*t*), and low-pass filtering. The two outputs are:

| Component | Name | Mathematical role |
|-----------|------|-------------------|
| **I(t)** | In-phase | **Real part** of the complex baseband signal |
| **Q(t)** | Quadrature | **Imaginary part** of the complex baseband signal |

Together they form the complex baseband (complex envelope) signal

```
x(t) = I(t) + j·Q(t)
```

from which the real RF signal is recovered as

```
s(t) = Re{ x(t) · e^{j2πf_c t} } = I(t)·cos(2πf_c t) − Q(t)·sin(2πf_c t)
```

Useful derived quantities, all computed in `backend/app/dsp/iq.py`:

- envelope / instantaneous amplitude: |x[n]| = √(I[n]² + Q[n]²)
- instantaneous phase: ∠x[n] = atan2(Q[n], I[n])
- instantaneous power: |x[n]|² = I[n]² + Q[n]²

Different modulations move x[n] in different ways in the I/Q plane:
- PSK changes the phase.
- PAM / AM change the amplitude.
- QAM changes both.
- FSK / FM rotate the phase continuously.

This is exactly the structure a classifier learns to tell apart. Because x[n] is **complex**, its spectrum is **two-sided**: positive and negative frequencies carry different information. For this reason the PSD and spectrogram are computed with `return_onesided=False` and plotted over [−0.5, 0.5) cycles/sample.

## 2. File structure (verified by the loader at ingestion)

The dataset file is `RML2016.10a_dict.pkl`, a Python-2 pickle. `app/data/radioml.py` checks each of the following and rejects the file if any check fails:

| Property | Expected structure | Check performed |
|----------|--------------------|-----------------|
| Top level | `dict` | type check, non-empty |
| Keys | `(modulation: str, snr_db: int)` tuples | every key |
| Modulation names | subset of the 11 classes below | unknown names → error; missing names → warning |
| Values | `numpy.ndarray` of shape `(n_frames, 2, L)`, floating dtype | every value |
| Axis 1 | index 0 = I, index 1 = Q | shape check |
| Frame length `L` | identical for all entries | every value |
| Values finite | no NaN/Inf | counted, reported as warning |

The loaded arrays are stacked in `(class, SNR)` order into:

- `X`: float32 `(N, 2, L)`
- `labels`: int16 `(N,)`, index into the class list
- `snrs`: int16 `(N,)`, SNR in dB exactly as stored in the key

Label indices follow this fixed order:

| idx | class | idx | class | idx | class |
|-----|-------|-----|-------|-----|-------|
| 0 | 8PSK | 4 | CPFSK | 8 | QAM64 |
| 1 | AM-DSB | 5 | GFSK | 9 | QPSK |
| 2 | AM-SSB | 6 | PAM4 | 10 | WBFM |
| 3 | BPSK | 7 | QAM16 | | |

Run the inspector yourself:

```powershell
cd backend
python -m app.data.radioml storage/datasets/RML2016.10a_dict.pkl
```

### Statistics computed from the data

During ingestion, `app/data/statistics.py` computes the following and stores them in SQLite as JSON (`datasets.statistics`):
- total frames and frame length
- frames per class, per SNR, and per (class × SNR)
- the SNR grid and its step, if uniform
- mean frame power per (class × SNR)
- global I/Q mean and standard deviation
- the number of exact duplicate frames (content hash)
- the file's size and SHA-256

### Metadata the file does **not** contain

The file does not contain the following, so the application never assumes them:
- sample rate
- carrier frequency
- samples per symbol
- channel-model parameters

All frequency axes are therefore **normalised** (cycles/sample, fs = 1), and time axes are in samples.

## 3. Published description (from the dataset authors, not verified by this app)

The figures below come from the dataset's accompanying publication (O'Shea & West, *"Radio Machine Learning Dataset Generation with GNU Radio"*, GRCon 2016). They are listed for orientation only. The dashboard shows the values **measured from your file**.

- 11 modulations: 8 digital (8PSK, BPSK, CPFSK, GFSK, PAM4, QAM16, QAM64, QPSK) and 3 analog (AM-DSB, AM-SSB, WBFM)
- 20 SNR levels from −20 dB to +18 dB in 2 dB steps
- 1,000 frames per (modulation, SNR) pair, giving 220,000 frames, each 128 complex samples
- synthetic signals generated in GNU Radio with simulated channel impairments

**Obtaining the file:**
1. Download `RML2016.10a.tar.bz2` from DeepSig's datasets page. Check the licence terms there.
2. Extract `RML2016.10a_dict.pkl` into `backend/storage/datasets/`.

## 4. Preprocessing and splitting

### Normalisation (`app/dsp/normalization.py`)

| Method | Definition | Fitted on |
|--------|------------|-----------|
| `none` | raw values | n/a |
| `unit_energy` | x / √mean(\|x\|²) | each frame itself |
| `max_abs` | x / max\|x\| | each frame itself |
| `ChannelStandardizer` | (x − μ<sub>c</sub>) / σ<sub>c</sub> per I/Q channel | **training split only** |

### Splits without data leakage (`app/data/splits.py`)

- **Stratified per (modulation, SNR) group.** Every class at every SNR appears in train, val and test in the requested proportions.
- **Disjoint and complete.** The index sets don't overlap, and together they cover every frame. This is verified and stored with each split.
- **Deterministic and persisted.** Each split is generated from a seed and saved to disk (`storage/processed/dataset_<id>/splits/split_<sid>.npz`), so the test set is fixed before any training.
- **Train-only statistics.** Normalisation statistics stored with the split are fitted on training frames only.
- **Duplicate check.** Every frame is content-hashed (BLAKE2b). The check counts identical frames that appear in more than one split.

**Limitation (stated honestly):** the duplicate check finds *exact* duplicates only. RadioML frames are cut from longer generated sequences, and the file records neither the source sequence nor the time position of a frame. Partial overlap between neighbouring frames therefore cannot be detected or ruled out from the file alone. The `stratified_contiguous` strategy keeps the stored order within each group as a precaution. It only helps *if* the file stores frames in generation order, which the dataset does not document.
