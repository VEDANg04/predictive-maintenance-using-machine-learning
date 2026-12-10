"""Model training and inference helpers."""

from __future__ import annotations

from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from pdm.features import featurize_windows
from pdm.signals import make_training_data


def train_demo_model(sample_rate: int = 1024):
    windows, labels = make_training_data(sample_rate=sample_rate)
    features = featurize_windows(windows, sample_rate)
    model = make_pipeline(
        StandardScaler(),
        RandomForestClassifier(n_estimators=180, min_samples_leaf=2, class_weight="balanced", random_state=42),
    )
    model.fit(features, labels)
    return model
