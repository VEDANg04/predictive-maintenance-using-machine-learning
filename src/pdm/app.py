"""VibeGuard vibration condition-monitoring dashboard."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
REAL_MODEL_PATH = ROOT / "outputs" / "cwru" / "cwru_random_forest.joblib"
CWRU_METRICS_PATH = ROOT / "outputs" / "cwru" / "metrics.json"
CWRU_WINDOW_SECONDS = 1.0
if CWRU_METRICS_PATH.is_file():
    try:
        CWRU_WINDOW_SECONDS = float(json.loads(CWRU_METRICS_PATH.read_text(encoding="utf-8")).get("window_seconds", 1.0))
    except (OSError, TypeError, ValueError):
        pass
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from pdm.features import featurize_windows, segment_signal
from pdm.io import numeric_signal_columns, preferred_signal_column, read_sensor_frame
from pdm.model import train_demo_model
from pdm.signals import make_demo_frame

st.set_page_config(
    page_title="VibeGuard | Machine Condition Monitor",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown("""
<style>
:root {
  --vg-ink: #1e2c27;
  --vg-muted: #64736b;
  --vg-line: #d9e0da;
  --vg-bg: #f3f6f3;
  --vg-panel: #ffffff;
  --vg-green: #276348;
  --vg-green-soft: #e8f2ec;
  --vg-orange: #ad542d;
  --vg-orange-soft: #fbefe8;
}
html, body, [data-testid="stAppViewContainer"], .stApp { background: var(--vg-bg) !important; color: var(--vg-ink) !important; }
.stApp { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }
[data-testid="stHeader"], [data-testid="stToolbar"] { background: var(--vg-bg) !important; }
[data-testid="stHeader"] button[data-testid="stBaseButton-header"] { font-size:12px !important; min-height:26px !important; height:26px !important; padding:0 7px !important; border-radius:4px !important; }
[data-testid="stSidebar"] { background: #eaf0eb !important; border-right: 1px solid var(--vg-line); }
[data-testid="stSidebar"][data-collapsed="false"] { width: 275px !important; min-width: 275px !important; max-width: 275px !important; }
[data-testid="stSidebar"][data-collapsed="true"] { width: 0 !important; min-width: 0 !important; max-width: 0 !important; overflow: hidden !important; border: 0 !important; }
[data-testid="stSidebar"] > div:first-child { padding: 1.2rem 1rem 2rem; }
[data-testid="stSidebar"] * { color: var(--vg-ink); }
.block-container { max-width: 1500px; padding: 2.75rem 2rem 3rem; }
h1, h2, h3, p, label, button, input, [data-testid="stMarkdownContainer"] { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif !important; }
h1 { color: var(--vg-ink); font-size: 1.8rem !important; line-height: 1.2 !important; letter-spacing: -.035em; font-weight: 680 !important; }
h2 { color: var(--vg-ink); font-size: 1.05rem !important; line-height: 1.3 !important; letter-spacing: -.015em; font-weight: 650 !important; }
h3, h4 { color: var(--vg-ink); font-size: .94rem !important; line-height: 1.3 !important; font-weight: 650 !important; }
p, label, [data-testid="stCaptionContainer"] { color: var(--vg-muted) !important; }
.brand-row { display:flex; align-items:center; gap:12px; margin: 0 0 1.3rem; padding-bottom:1rem; border-bottom:1px solid var(--vg-line); }
.brand-mark { display:flex; align-items:center; justify-content:center; width:38px; height:38px; background:var(--vg-green); color:#fff; border-radius:6px; font-size:13px; font-weight:800; letter-spacing:-.04em; }
.brand-name { color:var(--vg-ink); font-size:15px; font-weight:750; letter-spacing:.01em; }
.brand-sub { color:var(--vg-muted); font-size:10px; letter-spacing:.09em; text-transform:uppercase; margin-top:2px; }
.page-head { display:flex; justify-content:space-between; align-items:flex-start; gap:1rem; margin:0 0 1.1rem; padding:0 0 1rem; border-bottom:1px solid var(--vg-line); }
.report-brand { display:flex; align-items:center; gap:12px; }
.page-kicker { color:var(--vg-green); font-size:10px; font-weight:750; letter-spacing:.12em; text-transform:uppercase; margin-bottom:5px; }
.page-title { color:var(--vg-ink); font-size:27px; line-height:1.15; font-weight:700; letter-spacing:-.04em; }
.page-subtitle { color:var(--vg-muted); font-size:13px; margin-top:5px; }
.source-badge { flex:0 0 auto; margin-top:21px; border:1px solid #b9cbbf; background:#edf4ef; color:#355c46; border-radius:4px; font-size:10px; font-weight:750; letter-spacing:.08em; padding:7px 9px; white-space:nowrap; }
.flow { display:flex; flex-wrap:wrap; gap:8px; margin:.1rem 0 1rem; }
.flow-item { color:#52635a; background:#e8eee9; border:1px solid #d7e0d9; border-radius:3px; padding:6px 9px; font-size:10px; font-weight:600; }
.flow-item strong { color:var(--vg-green); margin-right:5px; }
.status-banner { display:flex; align-items:center; gap:12px; background:var(--vg-panel); border:1px solid var(--vg-line); border-left:4px solid var(--vg-green); border-radius:4px; padding:12px 15px; margin:.3rem 0 1rem; }
.status-banner.alert { border-left-color:var(--vg-orange); }
.status-dot { width:9px; height:9px; border-radius:50%; background:var(--vg-green); flex:0 0 9px; }
.status-banner.alert .status-dot { background:var(--vg-orange); }
.status-main { color:var(--vg-ink); font-size:14px; font-weight:700; }
.status-detail { color:var(--vg-muted); font-size:12px; margin-top:2px; }
.kpi { box-sizing:border-box; min-height:132px; height:100%; display:flex; flex-direction:column; background:var(--vg-panel); border:1px solid var(--vg-line); border-radius:4px; padding:12px 14px; }
.kpi-label { min-height:2.6em; color:var(--vg-muted); font-size:10px; line-height:1.3; font-weight:650; letter-spacing:.06em; text-transform:uppercase; }
.kpi-value { color:var(--vg-ink); font-size:25px; line-height:1.2; font-weight:700; letter-spacing:-.035em; margin-top:5px; }
.kpi-foot { min-height:2.5em; display:flex; align-items:flex-end; color:var(--vg-muted); font-size:10px; line-height:1.3; margin-top:auto; padding-top:4px; }
[data-testid="stPlotlyChart"] { display:block; background:#fff; border:1px solid var(--vg-line); border-radius:4px; padding:0 !important; overflow:hidden; }
[data-testid="stElementContainer"]:has([data-testid="stPlotlyChart"]) { margin-bottom:0 !important; padding-bottom:0 !important; }
[data-testid="stDataFrame"] { border:1px solid var(--vg-line); border-radius:4px; }
div.stDownloadButton > button { background:#fff !important; color:var(--vg-green) !important; border:1px solid #9fb5a6 !important; border-radius:4px !important; font-weight:650 !important; }
div.stDownloadButton > button:hover { border-color:var(--vg-green) !important; background:var(--vg-green-soft) !important; }
[data-baseweb="select"] > div, [data-baseweb="input"] > div { background:#fff !important; border-color:#c7d1ca !important; }
[data-testid="stFileUploader"] section { background:#fff !important; border:1px dashed #9eb2a4 !important; border-radius:4px !important; }
[data-testid="stFileUploader"] section * { color:var(--vg-muted) !important; }
[data-testid="stSlider"] [role="slider"] { background:var(--vg-green) !important; }
div[data-testid="stTabs"] button { color:var(--vg-muted); font-weight:650; }
div[data-testid="stTabs"] button[aria-selected="true"] { color:var(--vg-green) !important; }
.section-note { color:var(--vg-muted); font-size:11px; margin:-6px 0 8px; }
.model-note { background:#edf2ee; border:1px solid var(--vg-line); border-radius:4px; color:#52635a; padding:12px 14px; font-size:12px; line-height:1.55; }
@media (max-width: 760px) {
  [data-testid="stSidebar"] { min-width:0 !important; max-width:100% !important; }
  .block-container { padding:2.75rem .8rem 2rem; }
  .page-head { align-items:flex-start; flex-direction:column; }
.report-brand { align-items:flex-start; }
  .page-title { font-size:23px; }
  .source-badge { margin-top:0; }
}
</style>
""", unsafe_allow_html=True)


with st.sidebar:
    st.markdown("""
    <div class="brand-row">
      <div class="brand-mark">VG</div>
      <div><div class="brand-name">VibeGuard</div><div class="brand-sub">Machine health monitor</div></div>
    </div>
    """, unsafe_allow_html=True)
    st.markdown("### Analysis setup")
    model_options = {"Synthetic demo model": "demo"}
    if REAL_MODEL_PATH.is_file():
        model_options["CWRU fault model · 12 kHz"] = "cwru"
    selected_model = st.selectbox("Classifier", options=list(model_options))
    use_cwru_model = model_options[selected_model] == "cwru"
    if use_cwru_model:
        sample_rate = 12_000
        window_seconds = CWRU_WINDOW_SECONDS
        st.caption(
            f"Fixed model configuration · 12 kHz drive-end signal · {window_seconds:g}-second windows."
        )
    else:
        sample_rate = st.number_input(
            "Sampling rate (Hz)", min_value=16, max_value=100000, value=1024, step=128,
            help="Enter the sensor's recorded samples per second.",
        )
        window_seconds = st.slider(
            "Window length (seconds)", min_value=0.25, max_value=4.0,
            value=2.0, step=0.25, key="demo_window_length",
            help="Signal is analyzed in complete, non-overlapping windows.",
        )
    uploaded = st.file_uploader(
        "Sensor data (CSV)", type=["csv"],
        help="Upload a CSV with a numeric vibration/acceleration column.",
    )

if use_cwru_model and uploaded is None:
    st.info("Upload a real 12 kHz drive-end vibration recording to use the CWRU fault classifier.")
    st.stop()

if uploaded is None:
    frame = make_demo_frame(int(sample_rate))
    source_name = "Synthetic demo"
    column_name = "vibration"
else:
    try:
        uploaded_frame = pd.read_csv(uploaded)
        signal_options = numeric_signal_columns(uploaded_frame)
        if not signal_options:
            st.error("This CSV has no numeric sensor column. Check the file and try again.")
            st.stop()
        likely_signal = preferred_signal_column(signal_options)
        with st.sidebar:
            column_name = st.selectbox(
                "Vibration column", options=signal_options,
                index=signal_options.index(likely_signal) if likely_signal else 0,
            )
        frame, column_name = read_sensor_frame(uploaded_frame, column_name)
        source_name = uploaded.name
    except Exception as error:
        st.error(f"Could not read this CSV: {error}")
        st.stop()

values = frame["vibration"].to_numpy(dtype=float)
try:
    windows = segment_signal(values, int(sample_rate), float(window_seconds))
    if not windows:
        st.warning("Not enough samples for one complete window. Add data or shorten the window.")
        st.stop()
    features = featurize_windows(windows, int(sample_rate))
except ValueError as error:
    st.error(str(error))
    st.stop()


@st.cache_resource(show_spinner="Preparing the demonstration model…")
def get_demo_model(rate: int):
    return train_demo_model(rate)


if use_cwru_model:
    model = joblib.load(REAL_MODEL_PATH)
else:
    model = get_demo_model(int(sample_rate))
predictions = model.predict(features)
probabilities = model.predict_proba(features)
if use_cwru_model:
    model_scores = probabilities.max(axis=1) * 100
    fault_label = predictions != "Normal"
    score_caption = "Predicted-class confidence; not a failure probability."
else:
    inspect_index = list(model.classes_).index("Inspect")
    model_scores = probabilities[:, inspect_index] * 100
    fault_label = predictions == "Inspect"
    score_caption = "Inspect-class score; not a calibrated failure probability."
results = features.copy()
results.insert(0, "window", np.arange(1, len(features) + 1))
results["condition"] = predictions
results["model_score_pct"] = model_scores.round(1)

alerts = int(np.count_nonzero(fault_label))
mean_score = float(results["model_score_pct"].mean())
overall = (("Potential bearing fault" if alerts else "No fault class predicted") if use_cwru_model
           else ("Inspection recommended" if alerts else "No flagged windows"))
source_badge = "CWRU FAULT MODEL" if use_cwru_model else ("UPLOADED SIGNAL · DEMO MODEL" if uploaded is not None else "SYNTHETIC DEMO")
banner_class = "alert" if alerts else ""
if use_cwru_model:
    status_detail = f"{alerts} of {len(windows)} windows were classified as a bearing fault by the CWRU model."
else:
    status_detail = (f"{alerts} of {len(windows)} windows were flagged for review by the synthetic demo classifier."
                     if alerts else f"No windows were flagged across {len(windows)} analyzed windows.")

st.markdown(f"""
<div class="page-head">
  <div class="report-brand">
    <div class="brand-mark">VG</div>
    <div>
      <div class="page-kicker">VIBEGUARD &nbsp; / &nbsp; PREDICTIVE MAINTENANCE</div>
      <div class="page-title">Vibration condition report</div>
      <div class="page-subtitle">Rotating equipment · Signal processing and machine-learning review.</div>
    </div>
  </div>
  <div class="source-badge">{source_badge}</div>
</div>
<div class="flow">
  <div class="flow-item"><strong>01</strong>Sensor input</div>
  <div class="flow-item"><strong>02</strong>Windowing &amp; features</div>
  <div class="flow-item"><strong>03</strong>Condition estimate</div>
  <div class="flow-item"><strong>04</strong>Report export</div>
</div>
<div class="status-banner {banner_class}">
  <div class="status-dot"></div><div>
    <div class="status-main">{overall}</div><div class="status-detail">{status_detail}</div>
  </div>
</div>
""", unsafe_allow_html=True)

kpi_cols = st.columns(4, gap="small")
kpis = [
    ("Windows analyzed", f"{len(windows)}", f"{window_seconds:g} s per window"),
    (("Fault-class windows" if use_cwru_model else "Flagged for review"), str(alerts), "Predicted class is not Normal" if use_cwru_model else "Model class: Inspect"),
    ("Average model score", f"{mean_score:.1f}%", "Predicted-class confidence" if use_cwru_model else "Inspect-class score"),
    ("Signal samples", f"{len(values):,}", f"{sample_rate:,} samples / second"),
]
for col, (label, value, foot) in zip(kpi_cols, kpis):
    with col:
        st.markdown(
            f'<div class="kpi"><div class="kpi-label">{label}</div><div class="kpi-value">{value}</div><div class="kpi-foot">{foot}</div></div>',
            unsafe_allow_html=True,
        )

overview_tab, detail_tab, benchmark_tab, method_tab = st.tabs(["Condition overview", "Window details", "CWRU benchmark", "Method & data"])

with overview_tab:
    chart_left, chart_right = st.columns(2, gap="medium")
    with chart_left:
        st.markdown("#### Vibration waveform")
        st.markdown('<div class="section-note">First 4 seconds · time-domain view</div>', unsafe_allow_html=True)
        display_n = min(len(values), int(sample_rate * 4))
        time_axis = np.arange(display_n) / sample_rate
        signal_fig = go.Figure(go.Scatter(
            x=time_axis, y=values[:display_n], mode="lines",
            line=dict(color="#276348", width=1.1), name="Vibration",
            hovertemplate="%{x:.3f} s<br>%{y:.4f}<extra></extra>",
        ))
        signal_fig.update_layout(
            height=330, margin=dict(l=12, r=12, t=18, b=8),
            paper_bgcolor="#ffffff", plot_bgcolor="#ffffff",
            font=dict(family="Arial, sans-serif", color="#64736b", size=11),
            xaxis_title="Time (s)", yaxis_title="Amplitude (sensor units)", showlegend=False,
        )
        signal_fig.update_xaxes(gridcolor="#edf0ed", zerolinecolor="#d9e0da", linecolor="#d9e0da")
        signal_fig.update_yaxes(gridcolor="#edf0ed", zerolinecolor="#d9e0da", linecolor="#d9e0da")
        st.plotly_chart(signal_fig, width="stretch", config={"displaylogo": False})

    with chart_right:
        st.markdown("#### Frequency spectrum")
        selected_window_index = int(np.argmax(model_scores))
        st.markdown(
            f'<div class="section-note">Highest model-score window · window {selected_window_index + 1}</div>',
            unsafe_allow_html=True,
        )
        spectrum_signal = windows[selected_window_index]
        spectrum_centered = spectrum_signal - np.mean(spectrum_signal)
        spectrum_amplitude = np.abs(np.fft.rfft(spectrum_centered * np.hanning(len(spectrum_centered))))
        spectrum_frequency = np.fft.rfftfreq(len(spectrum_centered), d=1 / sample_rate)
        spectrum_fig = go.Figure(go.Scatter(
            x=spectrum_frequency, y=spectrum_amplitude, mode="lines",
            line=dict(color="#527b96", width=1.4), name="Amplitude spectrum",
            hovertemplate="%{x:.1f} Hz<br>%{y:.3f}<extra></extra>",
        ))
        spectrum_fig.update_layout(
            height=330, margin=dict(l=12, r=12, t=18, b=8),
            paper_bgcolor="#ffffff", plot_bgcolor="#ffffff",
            font=dict(family="Arial, sans-serif", color="#64736b", size=11),
            xaxis_title="Frequency (Hz)", yaxis_title="Relative amplitude", showlegend=False,
        )
        spectrum_fig.update_xaxes(range=[0, sample_rate / 2], gridcolor="#edf0ed", zerolinecolor="#d9e0da", linecolor="#d9e0da")
        spectrum_fig.update_yaxes(gridcolor="#edf0ed", zerolinecolor="#d9e0da", linecolor="#d9e0da")
        st.plotly_chart(spectrum_fig, width="stretch", config={"displaylogo": False})

    st.markdown("#### Window-by-window condition")
    st.markdown(f'<div class="section-note">{score_caption}</div>', unsafe_allow_html=True)
    colors = ["#6f9b7e" if label == "Normal" else "#b75c35" for label in results["condition"]]
    condition_fig = go.Figure(go.Bar(
        x=results["window"], y=results["model_score_pct"], marker_color=colors,
        hovertemplate="Window %{x}<br>Model score %{y:.1f}%<extra></extra>",
    ))
    condition_fig.update_layout(
        height=250, margin=dict(l=15, r=15, t=12, b=8),
        paper_bgcolor="#ffffff", plot_bgcolor="#ffffff",
        font=dict(family="Arial, sans-serif", color="#64736b", size=11),
        xaxis_title="Window number", yaxis_title="Model score (%)",
        yaxis=dict(range=[0, 100], gridcolor="#edf0ed", zerolinecolor="#d9e0da", linecolor="#d9e0da"),
    )
    condition_fig.update_xaxes(dtick=1, gridcolor="#edf0ed", zerolinecolor="#d9e0da", linecolor="#d9e0da")
    st.plotly_chart(condition_fig, width="stretch", config={"displaylogo": False})

    source_text = f"{source_name} · {len(values):,} samples · {sample_rate:,} Hz · {column_name}"
    st.caption(source_text)

with detail_tab:
    st.markdown("#### Extracted features and model output")
    st.markdown('<div class="section-note">One row per complete, non-overlapping signal window. Values retain the uploaded sensor units.</div>', unsafe_allow_html=True)
    report = results.rename(columns={
        "window": "Window",
        "rms": "RMS",
        "peak_to_peak": "Peak-to-peak",
        "crest_factor": "Crest factor",
        "kurtosis": "Kurtosis",
        "dominant_frequency_hz": "Dominant frequency (Hz)",
        "spectral_centroid_hz": "Spectral centroid (Hz)",
        "high_band_power_ratio": "High-band power ratio",
        "condition": "Condition",
        "model_score_pct": "Model score (%)",
    })
    st.dataframe(report, width="stretch", hide_index=True, height=min(520, 42 + 36 * len(report)))
    st.download_button(
        "Download condition report (CSV)",
        data=report.to_csv(index=False).encode("utf-8"),
        file_name="vibration_condition_report.csv",
        mime="text/csv",
    )

with benchmark_tab:
    st.markdown("#### Real-recording cross-load evaluation")
    if CWRU_METRICS_PATH.is_file():
        metrics = json.loads(CWRU_METRICS_PATH.read_text(encoding="utf-8"))
        metric_cols = st.columns(4)
        metric_cols[0].metric("Accuracy", f"{metrics['accuracy']:.1%}")
        metric_cols[1].metric("Balanced accuracy", f"{metrics['balanced_accuracy']:.1%}")
        metric_cols[2].metric("Macro precision", f"{metrics['macro_precision']:.1%}")
        metric_cols[3].metric("Macro recall", f"{metrics['macro_recall']:.1%}")
        st.caption(f"Macro F1: {metrics['macro_f1']:.1%} · {metrics['test_windows']} held-out windows")
        st.markdown(f'<div class="model-note">{metrics["split"]}. Each entire recording stays in one split; testing uses the held-out 3 HP recordings.</div>', unsafe_allow_html=True)
        matrix_path = CWRU_METRICS_PATH.parent / "confusion_matrix.csv"
        if matrix_path.is_file():
            st.markdown("#### Confusion matrix")
            st.caption("Rows are actual classes; columns are model predictions.")
            st.dataframe(pd.read_csv(matrix_path, index_col=0), width="stretch")
        per_class = pd.DataFrame(metrics["classes"]).T.rename_axis("Class").reset_index()
        st.markdown("#### Per-class results")
        st.dataframe(per_class, width="stretch", hide_index=True)
        robustness_dir = CWRU_METRICS_PATH.parent / "robustness"
        robustness_summary_path = robustness_dir / "summary.json"
        if robustness_summary_path.is_file():
            robustness = json.loads(robustness_summary_path.read_text(encoding="utf-8"))
            st.markdown("#### Robustness experiments")
            st.caption("Each fold retrains the classifier while holding out complete load groups or complete recordings.")
            robust_cols = st.columns(4)
            recording_metrics = robustness["leave_one_recording_out"]
            robust_cols[0].metric("Recording-held-out balanced accuracy", f"{recording_metrics['balanced_accuracy']:.1%}")
            robust_cols[1].metric("Mean recording accuracy", f"{robustness['recording_accuracy_mean']:.1%}")
            robust_cols[2].metric("Lowest recording accuracy", f"{robustness['recording_accuracy_min']:.1%}")
            robust_cols[3].metric("Recording folds", str(robustness["recording_fold_count"]))

            load_results_path = robustness_dir / "leave_one_load_out.csv"
            if load_results_path.is_file():
                st.markdown("##### Leave one load out")
                st.caption("The model is retrained on the other three loads for each held-out load.")
                load_results = pd.read_csv(load_results_path).rename(columns={
                    "held_out_load_hp": "Held-out load (HP)",
                    "train_recordings": "Training recordings",
                    "test_recordings": "Test recordings",
                    "test_windows": "Test windows",
                    "accuracy": "Accuracy",
                    "balanced_accuracy": "Balanced accuracy",
                    "macro_precision": "Macro precision",
                    "macro_recall": "Macro recall",
                    "macro_f1": "Macro F1",
                })
                st.dataframe(load_results.round(3), width="stretch", hide_index=True)

            recording_results_path = robustness_dir / "leave_one_recording_out.csv"
            if recording_results_path.is_file():
                with st.expander("Per-recording results"):
                    recording_results = pd.read_csv(recording_results_path).rename(columns={
                        "recording_id": "Recording",
                        "load_hp": "Load (HP)",
                        "actual_class": "Actual class",
                        "test_windows": "Test windows",
                        "accuracy": "Accuracy",
                        "predicted_classes": "Predicted class counts",
                    })
                    st.dataframe(recording_results.round({"Accuracy": 3}), width="stretch", hide_index=True)
            recording_confusion_path = robustness_dir / "recording_oof_confusion_matrix.csv"
            if recording_confusion_path.is_file():
                st.markdown("##### Recording-held-out confusion matrix")
                st.caption("Pooled out-of-fold predictions; each window is scored by a model that did not train on its recording.")
                st.dataframe(pd.read_csv(recording_confusion_path, index_col=0), width="stretch")
        else:
            st.info("Additional load and recording robustness results are not available yet. Run `python scripts/evaluate_robustness.py` to generate them.")
        st.caption("The saved CWRU model can be selected in the sidebar for 12 kHz uploads. These results do not establish generalization to other machines.")
    else:
        st.info("No CWRU benchmark has been generated yet. Download the official recordings, then run the evaluation commands below.")
        st.code("python scripts/download_cwru.py\npython scripts/evaluate_cwru.py", language="bash")

with method_tab:
    st.markdown("#### Analysis pipeline")
    st.markdown("""
    1. **Acquire:** read the numeric vibration column and use the sensor's sampling rate.
    2. **Condition:** remove non-finite readings and mean-center each complete window.
    3. **Extract:** calculate RMS, peak-to-peak amplitude, crest factor, kurtosis, dominant frequency, spectral centroid, and high-band power ratio.
    4. **Classify:** the default demo uses generated signals. After evaluation, select the saved four-class CWRU model in the sidebar for 12 kHz real-recording inference.
    5. **Review:** compare per-window outputs and export the feature table.
    """)
    st.markdown("#### Data and model scope")
    st.markdown("""
    The default dashboard mode uses a synthetic demonstration model. The separate CWRU benchmark trains a four-class fault classifier from labeled 12 kHz drive-end recordings. CWRU uses seeded faults on a laboratory rig; it is a fault-diagnosis benchmark, **not** run-to-failure data, and does not estimate remaining useful life or prove performance on other machines.

    For a credible deployment, validate using recordings from the target machine and future operating periods, include operating speed and load, and select alert thresholds with maintenance specialists. Do not use this project for safety-critical maintenance decisions.
    """)
    st.markdown('<div class="model-note">Data format: upload a CSV with numeric columns. Time/index columns are excluded when possible. A column named vibration, acceleration, signal, or amplitude is selected automatically; ambiguous columns can be chosen in the sidebar. Missing samples are rejected rather than silently stitched together.</div>', unsafe_allow_html=True)
