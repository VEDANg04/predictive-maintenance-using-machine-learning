"""Windowing and time/frequency-domain feature extraction."""

from __future__ import annotations

import numpy as np
import pandas as pd

FEATURE_COLUMNS = [
    "rms", "peak_to_peak", "crest_factor", "kurtosis",
    "dominant_frequency_hz", "spectral_centroid_hz", "high_band_power_ratio",
]


def extract_features(signal: np.ndarray, sample_rate: int) -> dict[str, float]:
    if sample_rate <= 0:
        raise ValueError("Sample rate must be a positive number.")
    x = np.asarray(signal, dtype=float)
    if x.ndim != 1:
        raise ValueError("A vibration window must be one-dimensional.")
    if not np.isfinite(x).all():
        raise ValueError("Vibration window contains missing or non-finite samples.")
    if x.size < 16:
        raise ValueError("Each window needs at least 16 finite vibration samples.")
    centered = x - np.mean(x)
    rms = float(np.sqrt(np.mean(centered**2)))
    peak = float(np.max(np.abs(centered)))
    std = float(np.std(centered))
    kurtosis = float(np.mean(centered**4) / max(std**4, 1e-12))

    spectrum = np.abs(np.fft.rfft(centered * np.hanning(centered.size))) ** 2
    frequencies = np.fft.rfftfreq(centered.size, d=1 / sample_rate)
    if spectrum.size:
        spectrum[0] = 0
    total_power = float(spectrum.sum())
    dominant = float(frequencies[int(np.argmax(spectrum))]) if total_power > 0 else 0.0
    centroid = float(np.sum(frequencies * spectrum) / total_power) if total_power > 0 else 0.0
    high_power = float(spectrum[frequencies >= sample_rate * 0.15].sum())
    return {
        "rms": rms,
        "peak_to_peak": float(np.ptp(centered)),
        "crest_factor": peak / max(rms, 1e-12),
        "kurtosis": kurtosis,
        "dominant_frequency_hz": dominant,
        "spectral_centroid_hz": centroid,
        "high_band_power_ratio": high_power / max(total_power, 1e-12),
    }


def segment_signal(values: np.ndarray, sample_rate: int, window_seconds: float) -> list[np.ndarray]:
    if sample_rate <= 0 or window_seconds <= 0:
        raise ValueError("Sample rate and window length must be positive.")
    window_size = int(sample_rate * window_seconds)
    if window_size < 16:
        raise ValueError("Window length must contain at least 16 samples.")
    signal = np.asarray(values, dtype=float)
    if signal.ndim != 1:
        raise ValueError("Vibration signal must be one-dimensional.")
    if not np.isfinite(signal).all():
        raise ValueError("Vibration signal contains missing or non-finite samples. Clean or fill them before analysis.")
    return [signal[start:start + window_size] for start in range(0, len(signal) - window_size + 1, window_size)]


def featurize_windows(windows: list[np.ndarray], sample_rate: int) -> pd.DataFrame:
    if not windows:
        raise ValueError("No complete windows found. Add more samples or shorten the window.")
    return pd.DataFrame([extract_features(window, sample_rate) for window in windows], columns=FEATURE_COLUMNS)
