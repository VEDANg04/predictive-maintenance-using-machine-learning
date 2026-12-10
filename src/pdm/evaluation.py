"""Train and report a CWRU fault classifier with a recording-aware split."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)

from pdm.cwru import CLASS_ORDER, split_by_load
from pdm.features import FEATURE_COLUMNS


def make_cwru_classifier() -> RandomForestClassifier:
    """Create the benchmark classifier with its fixed training settings."""
    return RandomForestClassifier(
        n_estimators=400,
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1,
    )


def train_evaluate(features: pd.DataFrame) -> tuple[RandomForestClassifier, dict, pd.DataFrame, pd.DataFrame]:
    train, test = split_by_load(features)
    model = make_cwru_classifier()
    model.fit(train[FEATURE_COLUMNS], train["label"])
    predicted = model.predict(test[FEATURE_COLUMNS])
    precision, recall, f1, support = precision_recall_fscore_support(
        test["label"], predicted, labels=CLASS_ORDER, average=None, zero_division=0,
    )
    macro_precision, macro_recall, macro_f1, _ = precision_recall_fscore_support(
        test["label"], predicted, labels=CLASS_ORDER, average="macro", zero_division=0,
    )
    metrics = {
        "dataset": "Case Western Reserve University Bearing Data Center, 12 kHz drive-end recordings",
        "task": "four-class bearing fault classification",
        "split": "train on complete 0, 1, and 2 HP recordings; test on complete 3 HP recordings",
        "sampling_rate_hz": 12_000,
        "window_seconds": float(features.attrs.get("window_seconds", 1.0)),
        "train_recordings": sorted(int(value) for value in train["recording_id"].unique()),
        "test_recordings": sorted(int(value) for value in test["recording_id"].unique()),
        "train_windows": int(len(train)),
        "test_windows": int(len(test)),
        "accuracy": float(accuracy_score(test["label"], predicted)),
        "balanced_accuracy": float(balanced_accuracy_score(test["label"], predicted)),
        "macro_precision": float(macro_precision),
        "macro_recall": float(macro_recall),
        "macro_f1": float(macro_f1),
        "classes": {
            label: {
                "precision": float(precision[index]),
                "recall": float(recall[index]),
                "f1": float(f1[index]),
                "support": int(support[index]),
            }
            for index, label in enumerate(CLASS_ORDER)
        },
    }
    matrix = pd.DataFrame(
        confusion_matrix(test["label"], predicted, labels=CLASS_ORDER),
        index=CLASS_ORDER,
        columns=CLASS_ORDER,
    )
    predictions = test[["recording_id", "load_hp", "label"]].copy()
    predictions["predicted_label"] = predicted
    predictions["correct"] = predictions["label"] == predictions["predicted_label"]
    predictions["score"] = model.predict_proba(test[FEATURE_COLUMNS]).max(axis=1)
    return model, metrics, matrix, predictions.reset_index(drop=True)


def write_evaluation_outputs(model, metrics: dict, matrix: pd.DataFrame, predictions: pd.DataFrame, output_dir: str | Path) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    matrix.to_csv(output_dir / "confusion_matrix.csv", index_label="actual")
    predictions.to_csv(output_dir / "test_predictions.csv", index=False)
    joblib.dump(model, output_dir / "cwru_random_forest.joblib")
