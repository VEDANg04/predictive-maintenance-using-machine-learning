"""Run leave-one-load-out and leave-one-recording-out CWRU experiments."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pdm.cwru import build_cwru_features
from pdm.robustness import evaluate_robustness


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "raw" / "cwru")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "cwru" / "robustness")
    parser.add_argument("--window-seconds", type=float, default=1.0)
    parser.add_argument("--step-seconds", type=float, default=0.5)
    args = parser.parse_args()

    features = build_cwru_features(args.data_dir, args.window_seconds, args.step_seconds)
    summary, by_load, by_recording, confusion = evaluate_robustness(features)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    by_load.to_csv(args.output_dir / "leave_one_load_out.csv", index=False)
    by_recording.to_csv(args.output_dir / "leave_one_recording_out.csv", index=False)
    confusion.to_csv(args.output_dir / "recording_oof_confusion_matrix.csv", index_label="actual")

    print(json.dumps(summary, indent=2))
    print(f"\nLoad folds: {args.output_dir / 'leave_one_load_out.csv'}")
    print(f"Recording folds: {args.output_dir / 'leave_one_recording_out.csv'}")
    print(f"Confusion matrix: {args.output_dir / 'recording_oof_confusion_matrix.csv'}")


if __name__ == "__main__":
    main()
