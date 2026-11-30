# Signal processing methodology

Implementation: `backend/app/dsp/`. Dataset background and the I/Q explanation: [DATASET.md](DATASET.md).

## 1. Representation

A frame is a real array of shape `(2, N)`: row 0 = I, row 1 = Q. It is converted to the complex baseband vector x[n] = I[n] + jQ[n] (`iq.to_complex`). The sample rate is not part of RadioML 2016.10a, so all processing uses **normalised units**: f<sub>s</sub> = 1, frequency in cycles/sample on [−0.5, 0.5), and time in samples.

## 2. Per-frame statistics (`iq.frame_stats`)

| Quantity | Definition |
|----------|------------|
| Mean power | P = mean(I² + Q²) |
| Peak power | max(I² + Q²) |
| RMS amplitude | √P |
| PAPR | 10·log10(peak / mean) dB |
| DC offset | mean(I), mean(Q) |
| Spread | std(I), std(Q) |

These are computed on the **raw** frame, before any normalisation.

## 3. Normalisation (`normalization.py`)

| Method | Formula | Use |
|--------|---------|-----|
| `none` | x | visualisation of raw amplitudes |
| `unit_energy` | x / √mean(\|x\|²) | **model input default**; removes absolute gain |
| `max_abs` | x / max\|x\| | visual comparison of shapes |
| `ChannelStandardizer` | (x − μ<sub>c</sub>) / σ<sub>c</sub> | dataset-level; fitted on the **train** split only, stored with each split |

Per-frame methods use only the frame itself, so they cannot leak information across splits.

## 4. Power spectral density (`spectral.power_spectral_density`)

Welch's method on the complex signal:
- Hann window, segment length `nperseg` (default 64), 50 % overlap
- `return_onesided=False`: complex signals have **two-sided**, asymmetric spectra
- `detrend=False`, so DC and carrier components (e.g. AM-DSB's carrier) are preserved
- output is `fftshift`-ed so 0 is centred, then reported as 10·log10(PSD) dB, floored at −200 dB

## 5. Spectrogram (`spectral.spectrogram`)

A short-time Fourier transform:
- Hann window, `nperseg` 16 with 75 % overlap by default
- two-sided and `fftshift`-ed
- power reported in dB

For a 128-sample frame this gives 16 frequency bins × 29 time steps. That is enough to show frequency-hopping (FSK) or envelope (AM) behaviour.

## 6. Constellation

The dashboard plots Q[n] against I[n] for every sample, coloured by time index. RadioML frames are **not symbol-synchronised**, so the points trace transitions between symbols rather than forming clean clusters. The *Ideal reference* tab shows the analytic constellations (BPSK, QPSK, 8PSK, PAM4, 16/64-QAM), normalised to unit average energy, for comparison. These reference points are computed, not measured.

## 7. Model input pipeline (`app/ml/preprocessing.py`)

```
(B, 2, 128) raw I/Q ──validate──► finite? length == 128?
                     ──normalise─► unit energy per frame
                     ──transpose─► (B, 128, 2) channels-last float32 ──► 1D-CNN
```

Uploaded signals pass the format validator (`app/data/uploads.py`, [UPLOAD_FORMAT.md](UPLOAD_FORMAT.md)) and then this same pipeline. Lengths other than 128 are rejected unless segmentation is requested explicitly. Shorter signals are never padded.
