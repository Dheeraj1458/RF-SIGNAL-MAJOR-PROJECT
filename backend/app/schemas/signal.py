from typing import Literal

from pydantic import BaseModel

NormalizationName = Literal["none", "unit_energy", "max_abs"]


class Spectrum(BaseModel):
    freqs: list[float]
    power_db: list[float | None]
    nperseg: int


class Spectrogram(BaseModel):
    freqs: list[float]
    times: list[float]
    power_db: list[list[float | None]]
    nperseg: int


class FrameStats(BaseModel):
    length: int
    mean_power: float
    peak_power: float
    rms_amplitude: float
    papr_db: float | None
    i_mean: float
    q_mean: float
    i_std: float
    q_std: float


class SignalAnalysis(BaseModel):
    length: int
    normalization: NormalizationName
    i: list[float]
    q: list[float]
    amplitude: list[float]
    phase: list[float]
    psd: Spectrum
    spectrogram: Spectrogram
    stats: FrameStats


class SampleAnalysis(BaseModel):
    dataset_id: int
    index: int
    modulation: str
    snr_db: int
    analysis: SignalAnalysis


class UploadAnalysis(BaseModel):
    filename: str
    layout: str
    analysis: SignalAnalysis
