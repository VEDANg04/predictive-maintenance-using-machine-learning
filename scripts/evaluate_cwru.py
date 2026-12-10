"""Train and evaluate the CWRU bearing classifier."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pdm.cwru import build_cwru_features
from pdm.evaluation import train_evaluate, write_evaluation_outputs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "raw" / "cwru")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "cwru")
    parser.add_argument("--window-seconds", type=float, default=1.0)
    parser.add_argument("--step-seconds", type=float, default=0.5)
    args = parser.parse_args()

    features = build_cwru_features(args.data_dir, args.window_seconds, args.step_seconds)
    model, metrics, matrix, predictions = train_evaluate(features)
    write_evaluation_outputs(model, metrics, matrix, predictions, args.output_dir)
    print(json.dumps(metrics, indent=2))
    print(f"\nConfusion matrix: {args.output_dir / 'confusion_matrix.csv'}")
    print(f"Trained model: {args.output_dir / 'cwru_random_forest.joblib'}")


if __name__ == "__main__":
    main()
