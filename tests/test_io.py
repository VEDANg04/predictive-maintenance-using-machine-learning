from io import BytesIO

import pandas as pd
import pytest

from pdm.io import numeric_signal_columns, preferred_signal_column, read_sensor_csv, read_sensor_frame


def test_sample_csv_selects_vibration_over_timestamp():
    source = BytesIO(b"timestamp_s,vibration\n0.0,0.1\n0.1,0.2\n")

    signal, name = read_sensor_csv(source)

    assert name == "vibration"
    assert signal["vibration"].tolist() == [0.1, 0.2]


def test_time_columns_are_not_preferred_as_sensor_columns():
    frame = pd.DataFrame({"timestamp": [0.0, 1.0], "acceleration": [0.2, 0.3]})

    assert numeric_signal_columns(frame) == ["acceleration"]
    assert preferred_signal_column(["timestamp", "acceleration"]) == "acceleration"


def test_ambiguous_numeric_columns_require_a_selection():
    frame = pd.DataFrame({"sensor_a": [0.1, 0.2], "sensor_b": [0.3, 0.4]})

    with pytest.raises(ValueError, match="multiple numeric columns"):
        read_sensor_frame(frame)

    selected, name = read_sensor_frame(frame, "sensor_b")
    assert name == "sensor_b"
    assert selected["vibration"].tolist() == [0.3, 0.4]


def test_csv_without_numeric_sensor_column_is_rejected():
    source = BytesIO(b"note\nnormal\nfault\n")

    with pytest.raises(ValueError, match="numeric sensor column"):
        read_sensor_csv(source)
