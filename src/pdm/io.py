"""Helpers for selecting and reading sensor data from CSV files."""

from __future__ import annotations

from pathlib import Path
from typing import IO

import numpy as np
import pandas as pd

SIGNAL_ALIASES = ("vibration", "acceleration", "signal", "amplitude")
TIME_COLUMNS = {"time", "time_s", "timestamp", "timestamp_s", "sample", "sample_id", "index"}


def numeric_signal_columns(frame: pd.DataFrame) -> list[str]:
    """Return numeric columns, preferring sensor-like columns over time/index fields."""
    numeric = [str(name) for name in frame.select_dtypes(include=[np.number]).columns]
    sensor_columns = [name for name in numeric if name.lower() not in TIME_COLUMNS]
    return sensor_columns or numeric


def preferred_signal_column(columns: list[str]) -> str | None:
    """Pick a likely signal column from CSV headings, if one is available."""
    by_lower = {name.lower(): name for name in columns}
    for alias in SIGNAL_ALIASES:
        if alias in by_lower:
            return by_lower[alias]
    return columns[0] if len(columns) == 1 else None


def read_sensor_csv(source: str | Path | IO[bytes] | IO[str], column: str | None = None) -> tuple[pd.DataFrame, str]:
    """Read a CSV and return its selected signal as a ``vibration`` column."""
    try:
        frame = pd.read_csv(source)
    except Exception as error:
        raise ValueError(f"Could not read the CSV: {error}") from error
    return read_sensor_frame(frame, column)


def read_sensor_frame(frame: pd.DataFrame, column: str | None = None) -> tuple[pd.DataFrame, str]:
    """Select a sensor column from an already parsed CSV frame."""
    columns = numeric_signal_columns(frame)
    if not columns:
        raise ValueError("CSV must contain at least one numeric sensor column.")
    selected = column or preferred_signal_column(columns)
    if selected is None:
        raise ValueError("CSV has multiple numeric columns. Select the vibration column explicitly.")
    if selected not in columns:
        raise ValueError(f"Selected column '{selected}' is not a numeric sensor column.")
    signal = pd.to_numeric(frame[selected], errors="coerce")
    return pd.DataFrame({"vibration": signal}), selected
