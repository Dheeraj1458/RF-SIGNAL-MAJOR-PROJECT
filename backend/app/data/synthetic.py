"""Synthetic RF signal generator for the 11 RadioML 2016.10a modulation classes.

This is a signal *simulator* (like the GNU Radio flow-graph that produced RadioML itself),
not real over-the-air data. Every frame is a complex-baseband I/Q sequence produced by an
actual modulator followed by a channel model:

    digital linear  BPSK, QPSK, 8PSK, PAM4, QAM16, QAM64
                    random symbols -> 8 samples/symbol -> root-raised-cosine pulse (beta 0.35)
    digital CPM     CPFSK (h = 0.5, rectangular frequency pulse)
                    GFSK  (h = 0.5, Gaussian frequency pulse, BT = 0.3)
    analog          AM-DSB  (1 + 0.7 m(t)), carrier present
                    AM-SSB  upper sideband  m(t) + j H{m(t)}
                    WBFM    exp(j 2 pi k_f sum m), peak deviation 0.08 cycles/sample
                    m(t) = band-limited noise "message", cutoff 0.03 cycles/sample

    channel         random timing offset (integer start), optional 3-tap Rayleigh multipath,
                    carrier-frequency offset, carrier-phase offset, AWGN at the requested SNR
                    (SNR = signal power / noise power over the frame)

Output uses the RadioML layout: {(modulation, snr_db): float32 array (n, 2, frame_length)},
so it goes through exactly the same ingestion, training and evaluation code.
"""

from __future__ import annotations

import pickle
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from scipy.signal import fftconvolve, hilbert

from app.data.radioml import RADIOML2016_CLASSES

GENERATOR_VERSION = "rfsi-synth-1"
SPS = 8  # samples per symbol for digital modulations


@dataclass
class ChannelConfig:
    timing_offset: bool = True
    multipath: bool = True
    cfo_max: float = 0.005  # max |carrier frequency offset| in cycles/sample
    phase_offset: bool = True

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class GeneratorConfig:
    frames_per_cell: int = 500
    snrs: list[int] = field(default_factory=lambda: list(range(-20, 20, 2)))
    frame_length: int = 128
    seed: int = 2024
    channel: ChannelConfig = field(default_factory=ChannelConfig)
    classes: list[str] = field(default_factory=lambda: list(RADIOML2016_CLASSES))

    def to_dict(self) -> dict:
        d = asdict(self)
        d["generator"] = GENERATOR_VERSION
        return d


# ----------------------------------------------------------------------------- building blocks
def _unit_power(x: NDArray) -> NDArray:
    p = np.mean(np.abs(x) ** 2, axis=-1, keepdims=True)
    return x / np.sqrt(np.where(p > 0, p, 1.0))


def rrc_taps(beta: float = 0.35, sps: int = SPS, span: int = 8) -> NDArray[np.float64]:
    t = np.arange(-span * sps // 2, span * sps // 2 + 1) / sps
    h = np.empty_like(t)
    for k, tk in enumerate(t):
        if abs(tk) < 1e-12:
            h[k] = 1 + beta * (4 / np.pi - 1)
        elif beta > 0 and abs(abs(4 * beta * tk) - 1) < 1e-9:
            h[k] = beta / np.sqrt(2) * ((1 + 2 / np.pi) * np.sin(np.pi / (4 * beta)) + (1 - 2 / np.pi) * np.cos(np.pi / (4 * beta)))
        else:
            h[k] = (np.sin(np.pi * tk * (1 - beta)) + 4 * beta * tk * np.cos(np.pi * tk * (1 + beta))) / (
                np.pi * tk * (1 - (4 * beta * tk) ** 2))
    return h / np.sqrt(np.sum(h**2))


def gaussian_taps(bt: float = 0.3, sps: int = SPS, span: int = 4) -> NDArray[np.float64]:
    t = np.arange(-span * sps // 2, span * sps // 2 + 1) / sps
    sigma = np.sqrt(np.log(2)) / (2 * np.pi * bt)
    g = np.exp(-(t**2) / (2 * sigma**2))
    return g / g.sum()


def constellation(name: str) -> NDArray[np.complex128]:
    if name == "BPSK":
        c = np.array([-1, 1], dtype=complex)
    elif name == "QPSK":
        c = np.exp(1j * (np.pi / 4 + np.pi / 2 * np.arange(4)))
    elif name == "8PSK":
        c = np.exp(1j * 2 * np.pi * np.arange(8) / 8)
    elif name == "PAM4":
        c = np.array([-3, -1, 1, 3], dtype=complex)
    elif name in ("QAM16", "QAM64"):
        m = 4 if name == "QAM16" else 8
        lv = np.arange(m) * 2 - (m - 1)
        c = (lv[None, :] + 1j * lv[:, None]).ravel()
    else:
        raise ValueError(name)
    return c / np.sqrt(np.mean(np.abs(c) ** 2))


def _window(x: NDArray, length: int, rng: np.random.Generator, guard: int, random_start: bool) -> NDArray:
    n, total = x.shape
    hi = total - length - guard
    start = rng.integers(guard, hi + 1, size=n) if random_start else np.full(n, (guard + hi) // 2)
    idx = start[:, None] + np.arange(length)[None, :]
    return np.take_along_axis(x, idx, axis=1)


def _message(n: int, total: int, rng: np.random.Generator, cutoff: float = 0.03) -> NDArray[np.float64]:
    """Band-limited random message m(t) in [-1, 1] (stands in for audio)."""
    taps = np.sinc(2 * cutoff * np.arange(-64, 65)) * np.hamming(129)
    taps /= taps.sum()
    m = fftconvolve(rng.standard_normal((n, total + 128)), taps[None, :], mode="same", axes=1)[:, 64:-64]
    m -= m.mean(axis=1, keepdims=True)
    return m / np.maximum(np.max(np.abs(m), axis=1, keepdims=True), 1e-12)


# ----------------------------------------------------------------------------- modulators
def modulate(name: str, n: int, length: int, rng: np.random.Generator, random_start: bool = True) -> NDArray[np.complex128]:
    """Noise-free complex baseband frames (n, length) with unit average power."""
    span_guard = 8 * SPS
    total = length + 2 * span_guard + SPS
    if name in ("BPSK", "QPSK", "8PSK", "PAM4", "QAM16", "QAM64"):
        c = constellation(name)
        nsym = total // SPS + 1
        sym = c[rng.integers(0, c.size, size=(n, nsym))]
        up = np.zeros((n, nsym * SPS), dtype=complex)
        up[:, ::SPS] = sym
        x = fftconvolve(up, rrc_taps()[None, :], mode="same", axes=1)
    elif name in ("CPFSK", "GFSK"):
        nsym = total // SPS + 1
        bits = rng.choice([-1.0, 1.0], size=(n, nsym))
        freq = np.repeat(bits, SPS, axis=1)
        if name == "GFSK":
            freq = fftconvolve(freq, gaussian_taps()[None, :], mode="same", axes=1)
        h = 0.5
        phase = np.pi * h * np.cumsum(freq, axis=1) / SPS
        x = np.exp(1j * phase)
    elif name == "AM-DSB":
        m = _message(n, total, rng)
        x = (1.0 + 0.7 * m).astype(complex)
    elif name == "AM-SSB":
        m = _message(n, total, rng)
        x = hilbert(m, axis=1)  # m + j H{m}: upper sideband only
    elif name == "WBFM":
        m = _message(n, total, rng)
        x = np.exp(1j * 2 * np.pi * 0.08 * np.cumsum(m, axis=1))
    else:
        raise ValueError(f"Unknown modulation {name}")
    return _unit_power(_window(x, length, rng, span_guard, random_start))


def apply_channel(x: NDArray[np.complex128], snr_db: float, rng: np.random.Generator, ch: ChannelConfig) -> NDArray[np.complex128]:
    n, L = x.shape
    y = x
    if ch.multipath:
        pw = np.array([1.0, 0.25, 0.08]) * rng.uniform(0.3, 1.0, size=(n, 3)) ** [0, 1, 1]
        g = (rng.standard_normal((n, 3)) + 1j * rng.standard_normal((n, 3))) * np.sqrt(pw / 2)
        g[:, 0] = np.abs(g[:, 0]) + 0.5  # keep a dominant (Rician-like) first path
        g /= np.sqrt(np.sum(np.abs(g) ** 2, axis=1, keepdims=True))
        y = g[:, :1] * x
        y[:, 1:] += g[:, 1:2] * x[:, :-1]
        y[:, 2:] += g[:, 2:3] * x[:, :-2]
    if ch.cfo_max > 0:
        f0 = rng.uniform(-ch.cfo_max, ch.cfo_max, size=(n, 1))
        y = y * np.exp(1j * 2 * np.pi * f0 * np.arange(L)[None, :])
    if ch.phase_offset:
        y = y * np.exp(1j * rng.uniform(0, 2 * np.pi, size=(n, 1)))
    y = _unit_power(y)
    sigma2 = 10.0 ** (-snr_db / 10.0)
    noise = (rng.standard_normal((n, L)) + 1j * rng.standard_normal((n, L))) * np.sqrt(sigma2 / 2)
    return y + noise


def generate_frames(name: str, n: int, snr_db: float, rng: np.random.Generator, cfg: GeneratorConfig) -> NDArray[np.float32]:
    """(n, 2, frame_length) float32 I/Q frames of one modulation at one SNR."""
    x = modulate(name, n, cfg.frame_length, rng, random_start=cfg.channel.timing_offset)
    y = apply_channel(x, snr_db, rng, cfg.channel)
    return np.stack([y.real, y.imag], axis=1).astype(np.float32)


def generate_dataset(
    cfg: GeneratorConfig, progress: Callable[[float], None] | None = None
) -> dict[tuple[str, int], NDArray[np.float32]]:
    rng = np.random.default_rng(cfg.seed)
    out: dict[tuple[str, int], NDArray[np.float32]] = {}
    cells = [(c, s) for c in cfg.classes for s in cfg.snrs]
    for k, (cls, snr) in enumerate(cells):
        out[(cls, int(snr))] = generate_frames(cls, cfg.frames_per_cell, snr, rng, cfg)
        if progress:
            progress((k + 1) / len(cells))
    return out


def write_radioml_pickle(data: dict, path: Path) -> Path:
    """Write in the RadioML dict layout (protocol 2, loadable by the safe unpickler)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".pkl.part")
    with open(tmp, "wb") as fh:
        pickle.dump(data, fh, protocol=2)
    tmp.replace(path)
    return path
