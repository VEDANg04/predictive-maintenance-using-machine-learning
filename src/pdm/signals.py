"""Synthetic vibration signals used to make the project runnable offline."""

from __future__ import annotations

import numpy as np
import pandas as pd


def make_signal(condition: str, sample_rate: int, samples: int, seed: int) -> np.ndarray:
    """Create a simple rotating-machine vibration window for the demo only."""
    rng = np.random.default_rng(seed)
    time = np.arange(samples) / sample_rate
    shaft_hz = 30.0
    signal = 0.20 * np.sin(2 * np.pi * shaft_hz * time)
    signal += 0.07 * np.sin(2 * np.pi * 2 * shaft_hz * time + 0.3)
    signal += rng.normal(0, 0.055, samples)

    if condition == "attention":
        # A loose bearing-like impulsive component plus elevated broadband energy.
        pulse_hz = rng.uniform(95, 145)
        pulse_train = np.maximum(0, np.sin(2 * np.pi * pulse_hz * time)) ** 12
        signal += rng.uniform(0.30, 0.65) * pulse_train
        signal += rng.normal(0, 0.10, samples)
        signal += rng.uniform(0.08, 0.18) * np.sin(2 * np.pi * rng.uniform(7, 13) * time)
    elif condition == "imbalance":
        signal += rng.uniform(0.30, 0.55) * np.sin(2 * np.pi * shaft_hz * time + 0.4)
    return signal.astype(float)


def make_training_data(sample_rate: int = 1024, samples: int = 2048, per_class: int = 180):
    """Return deterministic synthetic windows and their binary condition labels."""
    windows, labels = [], []
    for index in range(per_class):
        windows.append(make_signal("normal", sample_rate, samples, seed=1000 + index))
        labels.append("Normal")
        windows.append(make_signal("attention", sample_rate, samples, seed=5000 + index))
        labels.append("Inspect")
    return windows, np.asarray(labels)


def make_demo_frame(sample_rate: int = 1024, windows: int = 6, seconds_per_window: int = 2) -> pd.DataFrame:
    """Build a demo trace with normal and higher-vibration intervals."""
    samples = sample_rate * seconds_per_window
    conditions = ["normal", "normal", "normal", "attention", "attention", "normal"][:windows]
    values = np.concatenate([
        make_signal(condition, sample_rate, samples, seed=700 + index)
        for index, condition in enumerate(conditions)
    ])
    return pd.DataFrame({"vibration": values})
