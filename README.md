# VibeGuard — Predictive Maintenance Using Machine Learning

VibeGuard is a vibration-based condition-monitoring prototype for rotating machinery. It follows a practical PdM workflow: ingest a sensor trace, condition and window the signal, extract time/frequency features, estimate window condition with a classifier, and export a reviewable report.

## Run it

Python 3.10 or newer is recommended.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run src/pdm/app.py
```

The dashboard opens with a built-in demo signal. To analyze your own data, upload a CSV containing a numeric vibration column, confirm the signal column, and set the sensor sampling rate and window length. The app analyzes complete, non-overlapping windows, shows the waveform and spectrum, summarizes flagged windows, and lets you download a condition report.

`data/sample_vibration.csv` is an 8-second, 1024 Hz synthetic example you can upload to the dashboard. It contains a normal segment followed by a higher-vibration segment.

## Signal flow

1. **Vibration sensing:** demo waveform or uploaded sensor samples.
2. **Signal conditioning:** finite samples are retained and each window is mean-centered.
3. **Data acquisition:** set the sampling rate to match the sensor.
4. **Data analysis:** extract time-domain and frequency-domain features, then classify each window.
5. **Export results:** download per-window features, condition, and inspection score as CSV.

## Dashboard and features

- Condition overview with signal waveform, frequency spectrum, and window-by-window classifier scores.
- Window details with named signal features and downloadable CSV output.
- CWRU benchmark tab with held-out evaluation metrics and a confusion matrix.
- Classifier selector: synthetic demo or the saved CWRU model (requires 12 kHz input).
- Method and data tab explaining the workflow, dataset, and model limitations.

| Domain | Indicators |
| --- | --- |
| Time | RMS, peak-to-peak amplitude, crest factor, kurtosis |
| Frequency | Dominant frequency, spectral centroid, high-band power ratio |

The Random Forest returns **Normal** or **Inspect** plus an Inspect-class score. That score is a model probability, not a calibrated probability that a machine will fail.

## Real-data benchmark (CWRU)

The benchmark uses the [official CWRU Bearing Data Center](https://engineering.case.edu/bearingdatacenter/download-data-file) 12 kHz drive-end MATLAB recordings: normal bearings and 0.007-inch inner-race, ball, and outer-race faults at four loads (0–3 HP). The Data Center documents its sample rates and the DE/FE/BA signal names on its [data page](https://engineering.case.edu/bearingdatacenter/download-data-file); the recordings are collected on a laboratory rig with seeded faults, not run-to-failure operation.

The official site does not state a data license. The download script fetches the files from CWRU directly into an ignored local folder; the `.mat` files are not included in this repository. Confirm the source terms before redistribution or commercial use, and cite Case Western Reserve University when using the data.

```bash
python scripts/download_cwru.py
python scripts/evaluate_cwru.py
python scripts/evaluate_robustness.py
```

The benchmark extracts the same signal features used by the dashboard and trains a Random Forest on complete recordings from 0, 1, and 2 HP. It evaluates on the complete 3 HP recordings, so windows from one recording cannot appear in both train and test. Results are written to `outputs/cwru/`: `metrics.json`, per-class `confusion_matrix.csv`, `test_predictions.csv`, and the trained `cwru_random_forest.joblib`. The app reads these outputs for its benchmark tab and enables the CWRU model in the sidebar. The saved model requires a 12 kHz sensor trace.

`evaluate_robustness.py` adds leave-one-load-out evaluation (four folds, retraining on the other three loads) and leave-one-recording-out evaluation (one fold for each of the 16 complete recordings). Outputs go to `outputs/cwru/robustness/`: per-load metrics, per-recording scores, a pooled recording-held-out confusion matrix, and a JSON summary. No windows from a held-out recording enter that fold's training data.

### Current robustness results

Using 1-second windows with a 0.5-second step, the current run scored 100% accuracy, balanced accuracy, and macro F1 in all four held-out-load folds:

| Held-out load | Test recordings | Test windows | Accuracy |
| ---: | ---: | ---: | ---: |
| 0 HP | 4 | 96 | 100% |
| 1 HP | 4 | 136 | 100% |
| 2 HP | 4 | 136 | 100% |
| 3 HP | 4 | 136 | 100% |

The leave-one-recording-out run also scored 100% accuracy, balanced accuracy, and macro F1 across 16 held-out recordings and 504 windows; the lowest individual recording accuracy was 100%. These are the results in the checked-in `outputs/cwru/robustness/` artifacts. Rerun the command above to regenerate them after changing the data or evaluation code.

These are robustness checks across loads and recordings on the same laboratory rig, not machine-independent validation. CWRU uses seeded faults and recordings from a controlled test setup; perfect scores here should be treated cautiously and do not establish performance on production machinery. The data do not represent run-to-failure behavior. Do not interpret these results as proof of deployment performance.

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

The tests cover time/frequency feature extraction, window boundaries and missing samples, CSV signal-column selection, CWRU MATLAB loading, and recording-separated splits.

## Important limitation

The default dashboard mode trains on generated vibration signals. The CWRU model is trained on real labeled lab recordings, but it is still an educational fault-classification benchmark: it does not estimate remaining useful life and has not been validated on a production machine. For deployment, use labeled signals from the target machine, validate across independent machines and future time periods, account for operating speed and load, and have maintenance engineers set alert thresholds.

## Project layout

```text
src/pdm/app.py        Streamlit dashboard
src/pdm/features.py   Windowing and signal features
src/pdm/io.py         CSV parsing and signal-column selection
src/pdm/signals.py    Repeatable synthetic demo/training signals
src/pdm/cwru.py       CWRU file loader and recording-aware split
src/pdm/evaluation.py Real-data training and metrics
src/pdm/robustness.py Load- and recording-held-out experiments
scripts/              CWRU download/evaluation commands
tests/                Signal, CSV, and split tests
data/                 Synthetic sample; real CWRU files stay local
```
