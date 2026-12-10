"""Recording- and load-separated robustness experiments for CWRU."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, precision_recall_fscore_support

from pdm.cwru import CLASS_ORDER
from pdm.evaluation import make_cwru_classifier
from pdm.features import FEATURE_COLUMNS


def _classification_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    precision, recall, f1, _ = precision_recall_fscore_support(
        actual, predicted, labels=CLASS_ORDER, average="macro", zero_division=0,
    )
    return {
        "accuracy": float(accuracy_score(actual, predicted)),
        "balanced_accuracy": float(balanced_accuracy_score(actual, predicted)),
        "macro_precision": float(precision),
        "macro_recall": float(recall),
        "macro_f1": float(f1),
    }


def evaluate_robustness(features: pd.DataFrame) -> tuple[dict, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Evaluate held-out loads and held-out recordings with no recording leakage.

    Returns a summary, one row per load fold, one row per recording fold, and
    the pooled leave-one-recording-out confusion matrix.
    """
    required = {*FEATURE_COLUMNS, "label", "load_hp", "recording_id"}
    missing = sorted(required.difference(features.columns))
    if missing:
        raise ValueError(f"Feature table is missing required columns: {', '.join(missing)}")
    if features.empty:
        raise ValueError("Feature table is empty.")
    if set(features["label"]) != set(CLASS_ORDER):
        raise ValueError("Feature table must contain all four CWRU classes.")

    load_rows: list[dict] = []
    load_folds = sorted(features["load_hp"].unique())
    if len(load_folds) < 2:
        raise ValueError("At least two loads are required for leave-one-load-out evaluation.")

    for held_out_load in load_folds:
        train = features.loc[features["load_hp"] != held_out_load]
        test = features.loc[features["load_hp"] == held_out_load]
        if train.empty or test.empty or set(train["label"]) != set(CLASS_ORDER) or set(test["label"]) != set(CLASS_ORDER):
            raise ValueError(f"Load {held_out_load} cannot be held out while retaining all classes in train and test.")
        if set(train["recording_id"]) & set(test["recording_id"]):
            raise ValueError(f"Recording leakage detected in held-out load {held_out_load}.")

        model = make_cwru_classifier()
        model.fit(train[FEATURE_COLUMNS], train["label"])
        predicted = model.predict(test[FEATURE_COLUMNS])
        row = {
            "held_out_load_hp": int(held_out_load),
            "train_recordings": int(train["recording_id"].nunique()),
            "test_recordings": int(test["recording_id"].nunique()),
            "test_windows": int(len(test)),
        }
        row.update(_classification_metrics(test["label"].to_numpy(), predicted))
        load_rows.append(row)

    recording_rows: list[dict] = []
    pooled_actual: list[np.ndarray] = []
    pooled_predicted: list[np.ndarray] = []
    recording_ids = sorted(features["recording_id"].unique())
    for recording_id in recording_ids:
        train = features.loc[features["recording_id"] != recording_id]
        test = features.loc[features["recording_id"] == recording_id]
        if train.empty or test.empty or set(train["label"]) != set(CLASS_ORDER):
            raise ValueError(f"Recording {recording_id} cannot be held out while retaining every class in training.")
        if set(train["recording_id"]) & set(test["recording_id"]):
            raise ValueError(f"Recording leakage detected for recording {recording_id}.")

        model = make_cwru_classifier()
        model.fit(train[FEATURE_COLUMNS], train["label"])
        predicted = model.predict(test[FEATURE_COLUMNS])
        actual = test["label"].to_numpy()
        pooled_actual.append(actual)
        pooled_predicted.append(predicted)
        recording_rows.append({
            "recording_id": int(recording_id),
            "load_hp": int(test["load_hp"].iloc[0]),
            "actual_class": str(test["label"].iloc[0]),
            "test_windows": int(len(test)),
            "accuracy": float(accuracy_score(actual, predicted)),
            "predicted_classes": "; ".join(
                f"{label}: {int(np.count_nonzero(predicted == label))}"
                for label in CLASS_ORDER if np.any(predicted == label)
            ),
        })

    actual = np.concatenate(pooled_actual)
    predicted = np.concatenate(pooled_predicted)
    per_recording = pd.DataFrame(recording_rows).sort_values(["load_hp", "recording_id"]).reset_index(drop=True)
    summary = {
        "protocol": "leave-one-load-out and leave-one-recording-out; full recordings are held out",
        "window_seconds": float(features.attrs.get("window_seconds", 1.0)),
        "load_fold_count": len(load_rows),
        "recording_fold_count": len(recording_rows),
        "leave_one_recording_out_windows": int(len(actual)),
        "leave_one_recording_out": _classification_metrics(actual, predicted),
        "recording_accuracy_mean": float(per_recording["accuracy"].mean()),
        "recording_accuracy_median": float(per_recording["accuracy"].median()),
        "recording_accuracy_min": float(per_recording["accuracy"].min()),
        "recording_accuracy_max": float(per_recording["accuracy"].max()),
    }
    confusion = pd.crosstab(
        pd.Categorical(actual, categories=CLASS_ORDER),
        pd.Categorical(predicted, categories=CLASS_ORDER),
        rownames=["actual"], colnames=["predicted"], dropna=False,
    ).reindex(index=CLASS_ORDER, columns=CLASS_ORDER, fill_value=0)
    return summary, pd.DataFrame(load_rows), per_recording, confusion
