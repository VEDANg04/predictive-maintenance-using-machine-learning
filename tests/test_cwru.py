import numpy as np
import pandas as pd
import pytest
from scipy.io import savemat

from pdm.cwru import CLASS_ORDER, load_de_signal, split_by_load


def test_load_de_signal_reads_expected_matlab_variable(tmp_path):
    signal = np.arange(12_000, dtype=float)
    path = tmp_path / "97.mat"
    savemat(path, {"X097_DE_time": signal.reshape(-1, 1)})

    loaded = load_de_signal(path, file_id=97)

    np.testing.assert_array_equal(loaded, signal)


def test_load_de_signal_rejects_wrong_variable_name(tmp_path):
    path = tmp_path / "97.mat"
    savemat(path, {"some_other_signal": np.ones(12_000)})

    with pytest.raises(ValueError, match="X097_DE_time"):
        load_de_signal(path, file_id=97)


def test_split_by_load_keeps_recordings_separate_and_all_classes_present():
    rows = []
    for load in range(4):
        for label_index, label in enumerate(CLASS_ORDER):
            rows.append({
                "load_hp": load,
                "recording_id": 100 * load + label_index,
                "label": label,
                "rms": float(load + label_index),
            })
    train, test = split_by_load(pd.DataFrame(rows))

    assert set(train["load_hp"]) == {0, 1, 2}
    assert set(test["load_hp"]) == {3}
    assert set(train["recording_id"]).isdisjoint(set(test["recording_id"]))
    assert set(train["label"]) == set(test["label"]) == set(CLASS_ORDER)


def test_split_rejects_recording_overlap():
    rows = pd.DataFrame({
        "load_hp": [0, 3, 0, 3, 0, 3, 0, 3],
        "recording_id": [1, 1, 2, 2, 3, 3, 4, 4],
        "label": CLASS_ORDER * 2,
    })

    with pytest.raises(ValueError, match="Recording leakage"):
        split_by_load(rows)
