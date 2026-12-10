"""Loader and recording-aware split for the CWRU 12 kHz drive-end benchmark."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat

from pdm.features import featurize_windows, segment_signal

CWRU_SAMPLE_RATE = 12_000


@dataclass(frozen=True)
class CWRURecording:
    file_id: int
    label: str
    load_hp: int


RECORDINGS = tuple(
    [CWRURecording(file_id, "Normal", load) for load, file_id in enumerate((97, 98, 99, 100))]
    + [CWRURecording(file_id, "Inner race", load) for load, file_id in enumerate((105, 106, 107, 108))]
    + [CWRURecording(file_id, "Ball", load) for load, file_id in enumerate((118, 119, 120, 121))]
    + [CWRURecording(file_id, "Outer race", load) for load, file_id in enumerate((130, 131, 132, 133))]
)
CLASS_ORDER = ["Normal", "Inner race", "Ball", "Outer race"]


def load_de_signal(path: str | Path, file_id: int) -> np.ndarray:
    """Load a CWRU .mat recording's drive-end accelerometer array."""
    path = Path(path)
    key = f"X{file_id:03d}_DE_time"
    try:
        content = loadmat(path, variable_names=[key])
    except Exception as error:
        raise ValueError(f"Could not read MATLAB file {path}: {error}") from error
    if key not in content:
        raise ValueError(f"{path} does not contain the expected drive-end array '{key}'.")
    signal = np.asarray(content[key], dtype=float).squeeze()
    if signal.ndim != 1 or signal.size < CWRU_SAMPLE_RATE:
        raise ValueError(f"{path} contains an invalid or too-short drive-end signal.")
    if not np.isfinite(signal).all():
        raise ValueError(f"{path} contains non-finite drive-end samples.")
    return signal


def build_cwru_features(
    data_dir: str | Path,
    window_seconds: float = 1.0,
    step_seconds: float = 0.5,
) -> pd.DataFrame:
    """Extract features from all four labels at all four loads.

    Files are kept intact as groups so no windows from the same recording can
    leak across the train/test boundary.
    """
    data_dir = Path(data_dir)
    missing = [str(data_dir / f"{record.file_id}.mat") for record in RECORDINGS if not (data_dir / f"{record.file_id}.mat").is_file()]
    if missing:
        raise FileNotFoundError("Missing CWRU files:\n" + "\n".join(missing))
    if window_seconds <= 0 or step_seconds <= 0 or step_seconds > window_seconds:
        raise ValueError("Use positive window and step lengths, with step_seconds no greater than window_seconds.")

    window_samples = int(CWRU_SAMPLE_RATE * window_seconds)
    step_samples = int(CWRU_SAMPLE_RATE * step_seconds)
    if window_samples < 16 or step_samples < 1:
        raise ValueError("Window and step lengths are too short for the 12 kHz signal.")

    rows: list[pd.DataFrame] = []
    for recording in RECORDINGS:
        signal = load_de_signal(data_dir / f"{recording.file_id}.mat", recording.file_id)
        starts = range(0, len(signal) - window_samples + 1, step_samples)
        windows = [signal[start:start + window_samples] for start in starts]
        features = featurize_windows(windows, CWRU_SAMPLE_RATE)
        features["label"] = recording.label
        features["load_hp"] = recording.load_hp
        features["recording_id"] = recording.file_id
        rows.append(features)
    result = pd.concat(rows, ignore_index=True)
    result.attrs["window_seconds"] = float(window_seconds)
    result.attrs["step_seconds"] = float(step_seconds)
    return result


def split_by_load(features: pd.DataFrame, test_load_hp: int = 3) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Train on loads 0–2 HP and reserve one whole load/recording set for test."""
    if "load_hp" not in features or "recording_id" not in features:
        raise ValueError("Feature table must include load_hp and recording_id columns.")
    train = features.loc[features["load_hp"] != test_load_hp].copy()
    test = features.loc[features["load_hp"] == test_load_hp].copy()
    if train.empty or test.empty:
        raise ValueError(f"The feature table must contain rows both with and without test load {test_load_hp} HP.")
    train_groups = set(train["recording_id"])
    test_groups = set(test["recording_id"])
    if train_groups & test_groups:
        raise ValueError("Recording leakage detected between train and test sets.")
    if set(train["label"]) != set(CLASS_ORDER) or set(test["label"]) != set(CLASS_ORDER):
        raise ValueError("Train and test splits must each contain all four fault classes.")
    return train, test
