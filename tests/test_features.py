import numpy as np
import pytest

from pdm.features import extract_features, segment_signal


def test_extract_features_finds_dominant_sine_frequency():
    sample_rate = 1024
    time = np.arange(sample_rate) / sample_rate
    signal = np.sin(2 * np.pi * 64 * time)

    features = extract_features(signal, sample_rate)

    assert features["rms"] == pytest.approx(1 / np.sqrt(2), abs=0.01)
    assert features["dominant_frequency_hz"] == pytest.approx(64, abs=1)
    assert 0 <= features["high_band_power_ratio"] <= 1


def test_segmentation_returns_complete_non_overlapping_windows():
    windows = segment_signal(np.arange(35, dtype=float), sample_rate=16, window_seconds=1)

    assert len(windows) == 2
    assert all(len(window) == 16 for window in windows)
    np.testing.assert_array_equal(windows[1], np.arange(16, 32))


def test_segmentation_rejects_missing_samples_instead_of_joining_a_gap():
    with pytest.raises(ValueError, match="non-finite"):
        segment_signal(np.array([0.0, 1.0, np.nan, 3.0]), sample_rate=16, window_seconds=1)


@pytest.mark.parametrize("sample_rate,window", [(0, 1), (16, 0), (16, 0.5)])
def test_segmentation_rejects_invalid_window_configuration(sample_rate, window):
    with pytest.raises(ValueError):
        segment_signal(np.arange(64, dtype=float), sample_rate, window)
