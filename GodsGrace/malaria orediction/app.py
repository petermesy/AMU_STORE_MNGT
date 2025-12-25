import streamlit as st
import os
import io
import json
import pickle
import warnings
import joblib
import numpy as np
import pandas as pd
from typing import Iterable, List, Optional, Tuple
from tensorflow.keras.models import load_model
from tensorflow.keras import Model as KerasModel
from utils.prediction import predict_future_incidence

try:  # pragma: no cover
    from sklearn.exceptions import InconsistentVersionWarning
except ImportError:  # pragma: no cover
    InconsistentVersionWarning = None

# =======================
# CONFIGURATION
# =======================
BASE_DIR = "data1"
ARTIFACTS_DIR = "Artifacts"
GLOBAL_ASSET_DIR = "data"
PLOT_DISPLAY_WIDTH = 900
PLOT_EXTS = (".png", ".jpg", ".jpeg")
PRED_EXTS = (".csv",)
MODEL_EXTS = (".keras", ".h5", ".hdf5", ".pkl", ".joblib", ".sav")
KERAS_EXTS = {".keras", ".h5", ".hdf5"}
SCALER_EXTS = (".pkl",)


def normalize_name(value: str) -> str:
    base = os.path.splitext(os.path.basename(value))[0]
    return base.lower().replace(" ", "_").replace("-", "_")


def list_model_types(base_dir: str) -> List[str]:
    if not os.path.isdir(base_dir):
        return []
    return sorted(
        d for d in os.listdir(base_dir)
        if os.path.isdir(os.path.join(base_dir, d))
    )


def read_csv(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except Exception as exc:  # pragma: no cover - only surfaces in UI
        st.error(f"Unable to read {os.path.basename(path)}: {exc}")
        return pd.DataFrame()


def load_all_metrics(base_dir: str, models: Iterable[str]) -> pd.DataFrame:
    frames = []
    for model_type in models:
        metrics_dir = os.path.join(base_dir, model_type, "metrics")
        path = locate_csv_with_keywords(
            metrics_dir,
            f"{model_type}_metrics.csv",
            keywords=("metrics",)
        )
        if os.path.exists(path):
            df = pd.read_csv(path)
            df["Model"] = model_type
            frames.append(df)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def find_matching_files(directory: str, woreda: str, extensions: Iterable[str]) -> List[str]:
    if not os.path.isdir(directory):
        return []
    target = normalize_name(woreda)
    matches = []
    for fname in os.listdir(directory):
        if not fname.lower().endswith(tuple(ext.lower() for ext in extensions)):
            continue
        normalized = normalize_name(fname)
        if normalized.startswith(target) or target in normalized:
            matches.append(fname)
    return sorted(matches)


def locate_csv_with_keywords(directory: str, preferred_name: str, keywords: Iterable[str]) -> str:
    if preferred_name:
        preferred_path = os.path.join(directory, preferred_name)
        if os.path.exists(preferred_path):
            return preferred_path
    if not os.path.isdir(directory):
        return ""
    lowered_keywords = tuple((kw or "").lower() for kw in keywords)
    for fname in sorted(os.listdir(directory)):
        lower = fname.lower()
        if not lower.endswith(".csv"):
            continue
        if any(kw and kw in lower for kw in lowered_keywords):
            return os.path.join(directory, fname)
    return ""


def find_global_model_images(model: str) -> List[str]:
    if not os.path.isdir(GLOBAL_ASSET_DIR):
        return []
    target = normalize_name(model)
    matches = []
    for fname in os.listdir(GLOBAL_ASSET_DIR):
        if not fname.lower().endswith(tuple(ext.lower() for ext in PLOT_EXTS)):
            continue
        if target in normalize_name(fname):
            matches.append(os.path.join(GLOBAL_ASSET_DIR, fname))
    return sorted(matches)


def render_keras_summary(model_path: str) -> str:
    model = load_model(model_path)
    buffer = io.StringIO()
    model.summary(print_fn=lambda x: buffer.write(x + "\n"))
    return buffer.getvalue()


def load_pickle_payload(model_path: str):
    try:
        with open(model_path, "rb") as fh:
            return pickle.load(fh)
    except Exception as exc:  # pragma: no cover - runtime UI feedback
        st.error(f"Unable to read {os.path.basename(model_path)}: {exc}")
        return None


def load_joblib_artifact(path: str):
    if not path or not os.path.exists(path):
        return None
    try:
        with warnings.catch_warnings():
            if InconsistentVersionWarning:
                warnings.simplefilter("ignore", category=InconsistentVersionWarning)
            return joblib.load(path)
    except Exception as exc:  # pragma: no cover
        st.error(f"Unable to load {os.path.basename(path)}: {exc}")
        return None


def locate_artifact_model_file(folder: str) -> str:
    if not os.path.isdir(folder):
        return ""
    for fname in os.listdir(folder):
        if not fname.lower().startswith("model"):
            continue
        ext = os.path.splitext(fname)[1].lower()
        if ext in MODEL_EXTS or ext in KERAS_EXTS:
            return os.path.join(folder, fname)
    return ""


def reshape_sequence(array_like, feature_count):
    arr = np.asarray(array_like)
    if feature_count and arr.size and arr.size % feature_count == 0:
        timesteps = arr.size // feature_count
        return arr.reshape(timesteps, feature_count)
    return arr.reshape(1, -1) if arr.ndim == 1 else arr


def prepare_scaled_input(raw_sequence, scaler):
    arr = np.asarray(raw_sequence)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    return scaler.transform(arr)


def build_model_input(model, scaled_sequence, scaler_feature_count):
    if isinstance(model, KerasModel):
        input_shape = model.input_shape
        if isinstance(input_shape, list):
            input_shape = input_shape[0]
        if input_shape and len(input_shape) == 3:
            timesteps = input_shape[1]
            features = input_shape[2]
            seq = scaled_sequence
            if seq.ndim != 2:
                raise ValueError("Scaled sequence must be 2D for sequence models.")
            if timesteps and seq.shape[0] != timesteps:
                if seq.shape[0] > timesteps:
                    seq = seq[-timesteps:, :]
                else:
                    raise ValueError(
                        f"Sequence shorter ({seq.shape[0]}) than required timesteps ({timesteps})."
                    )
            if features and seq.shape[1] != features:
                raise ValueError(
                    f"Sequence feature size {seq.shape[1]} does not match model expectation {features}."
                )
            return seq.reshape(1, seq.shape[0], seq.shape[1])
        vector = scaled_sequence.reshape(1, -1) if scaled_sequence.ndim > 2 else scaled_sequence
        if vector.ndim == 2 and vector.shape[0] > 1:
            vector = vector[-1].reshape(1, -1)
        expected_features = input_shape[1] if input_shape and len(input_shape) > 1 else scaler_feature_count
        if expected_features and vector.shape[1] != expected_features:
            flattened = scaled_sequence.reshape(1, -1)
            if flattened.shape[1] == expected_features:
                vector = flattened
            elif scaled_sequence.ndim == 2 and scaled_sequence.shape[1] == expected_features:
                vector = scaled_sequence[-1].reshape(1, -1)
            else:
                raise ValueError(
                    f"Vector length {vector.shape[1]} does not match expected {expected_features}."
                )
        return vector
    if scaled_sequence.ndim == 2 and scaled_sequence.shape[0] > 1:
        return scaled_sequence[-1].reshape(1, -1)
    if scaled_sequence.ndim == 1:
        return scaled_sequence.reshape(1, -1)
    return scaled_sequence


def load_artifact_bundle(model_type: str, woreda: str) -> Optional[dict]:
    folder = os.path.join(ARTIFACTS_DIR, model_type, woreda)
    if not os.path.isdir(folder):
        return None
    features_path = os.path.join(folder, "features.json")
    last_sequence_path = os.path.join(folder, "last_sequence.npy")
    scaler_path = os.path.join(folder, "scaler.pkl")
    features: List[str] = []
    if os.path.exists(features_path):
        try:
            with open(features_path, "r", encoding="utf-8") as fh:
                features = json.load(fh)
        except Exception as exc:  # pragma: no cover
            st.warning(f"Unable to read features.json for {woreda}: {exc}")
    feature_count = len(features)
    history = np.empty((0, feature_count or 1))
    default_row = None
    if feature_count and os.path.exists(last_sequence_path):
        try:
            last_sequence = np.load(last_sequence_path)
            history = reshape_sequence(last_sequence, feature_count)
            if history.size:
                default_row = history[-1].astype(float)
        except Exception as exc:  # pragma: no cover
            st.warning(f"Unable to load last_sequence for {woreda}: {exc}")
    return {
        "folder": folder,
        "features": features,
        "feature_count": feature_count,
        "history": history,
        "default_row": default_row,
        "scaler_path": scaler_path if os.path.exists(scaler_path) else "",
        "model_path": locate_artifact_model_file(folder),
    }


def prepare_future_sequence(history: np.ndarray, future_row: np.ndarray) -> np.ndarray:
    if history is None or history.size == 0:
        return future_row.reshape(1, -1)
    seq = history.copy()
    if seq.shape[0] > 1:
        return np.vstack([seq[1:], future_row])
    return np.vstack([seq, future_row])


def predict_future_week(bundle: dict, feature_inputs: dict) -> float:
    features = bundle.get("features") or []
    if not features:
        raise ValueError("Feature metadata not available for this model.")
    scaler_path = bundle.get("scaler_path") or ""
    model_path = bundle.get("model_path") or ""
    if not scaler_path or not os.path.exists(scaler_path):
        raise ValueError("Scaler artifact missing.")
    if not model_path or not os.path.exists(model_path):
        raise ValueError("Model artifact missing.")
    scaler = load_joblib_artifact(scaler_path)
    if scaler is None:
        raise ValueError("Failed to load scaler artifact.")
    ext = os.path.splitext(model_path)[1].lower()
    model = load_model(model_path) if ext in KERAS_EXTS else load_joblib_artifact(model_path)
    if model is None:
        raise ValueError("Failed to load model artifact.")
    future_row = np.array([feature_inputs[name] for name in features], dtype=float)
    history = bundle.get("history")
    sequence = prepare_future_sequence(history, future_row)
    scaled = prepare_scaled_input(sequence, scaler)
    scaler_feature_count = getattr(scaler, "n_features_in_", future_row.size)
    model_ready = build_model_input(model, scaled, scaler_feature_count)
    prediction = (
        model.predict(model_ready, verbose=0)
        if isinstance(model, KerasModel)
        else model.predict(model_ready)
    )
    return float(np.asarray(prediction).flatten()[0])


def detect_accuracy_column(df: pd.DataFrame) -> Optional[str]:
    for col in df.columns:
        name = col.lower()
        if "accuracy" in name or name == "acc":
            return col
    return None


def filter_high_accuracy(
    df: pd.DataFrame, threshold_percent: float = 70.0
) -> Tuple[pd.DataFrame, float, Optional[str], bool]:
    if df.empty:
        return pd.DataFrame(), threshold_percent, None, False
    accuracy_col = detect_accuracy_column(df)
    if not accuracy_col:
        return pd.DataFrame(), threshold_percent, None, False
    series = df[accuracy_col].dropna()
    if series.empty:
        return pd.DataFrame(), threshold_percent, accuracy_col, False
    is_fraction = series.max() <= 1.0
    threshold_value = threshold_percent / 100.0 if is_fraction else threshold_percent
    filtered = df[df[accuracy_col] >= threshold_value].copy()
    return filtered, threshold_percent, accuracy_col, is_fraction


st.set_page_config(page_title="Model Explorer", layout="wide")
st.title("📈 Woreda Prediction Explorer")

if not os.path.isdir(BASE_DIR):
    st.error(f"Base directory '{BASE_DIR}' was not found.")
    st.stop()

model_types = list_model_types(BASE_DIR)
if not model_types:
    st.error("No model folders available.")
with st.sidebar:
    st.header("Configuration")
    selected_model_type = st.selectbox("Select Model", model_types)

model_dir = os.path.join(BASE_DIR, selected_model_type)
metrics_dir = os.path.join(model_dir, "metrics")
metrics_path = locate_csv_with_keywords(
    metrics_dir,
    f"{selected_model_type}_metrics.csv",
    keywords=("metrics",)
)
summary_path = locate_csv_with_keywords(
    metrics_dir,
    f"{selected_model_type}_summary_statistics.csv",
    keywords=("summary", "stat")
)
plots_dir = os.path.join(model_dir, "plots")
pred_dir = os.path.join(model_dir, "predictions")
models_dir = os.path.join(model_dir, "models")
scalers_dir = os.path.join(model_dir, "scalers")

metrics_df = read_csv(metrics_path)
if metrics_df.empty:
    st.warning("Metrics file not found or empty; woreda controls limited to plot names.")
    woreda_options = sorted({normalize_name(f).replace("_", " ").title() for f in os.listdir(plots_dir)}) if os.path.isdir(plots_dir) else []
else:
    woreda_options = sorted(metrics_df["Woreda"].unique())

if not woreda_options:
    st.error("Unable to derive woreda list. Ensure metrics or plots exist.")
    st.stop()

with st.sidebar:
    selected_woreda = st.selectbox("Select Woreda", woreda_options)

st.header(f"{selected_model_type} – {selected_woreda}")

# -----------------------
# Metrics for selected model
# -----------------------
if not metrics_df.empty:
    woreda_metrics = metrics_df[metrics_df["Woreda"] == selected_woreda]
    if woreda_metrics.empty:
        st.info("No metrics recorded for this woreda in the selected model.")
    else:
        st.subheader("📊 Model Metrics")
        st.dataframe(woreda_metrics.reset_index(drop=True))

    high_acc_df, acc_threshold, acc_col, acc_fraction = filter_high_accuracy(metrics_df)
    if acc_col:
        st.subheader(f"✅ Woredas ≥ {acc_threshold:.0f}% accuracy")
        if high_acc_df.empty:
            st.info("No woredas have reached the target accuracy yet.")
        else:
            display_cols = [col for col in ("Woreda", acc_col) if col in high_acc_df.columns]
            if not display_cols:
                display_df = high_acc_df.copy()
            else:
                display_df = high_acc_df[display_cols].drop_duplicates().reset_index(drop=True)
            if acc_col in display_df.columns:
                values = display_df[acc_col]
                if acc_fraction:
                    values = values * 100
                display_df["Accuracy (%)"] = values.round(2)
                display_df = display_df.drop(columns=[acc_col])
            st.dataframe(display_df)
    else:
        st.info("Accuracy column not found in this metrics file, so the ≥70% list is unavailable.")

summary_df = read_csv(summary_path)
if not summary_df.empty:
    with st.expander("Summary statistics for this model", expanded=False):
        st.dataframe(summary_df)

# -----------------------
# Plot preview
# -----------------------
plot_matches = find_matching_files(plots_dir, selected_woreda, PLOT_EXTS)
if plot_matches:
    if len(plot_matches) > 1:
        selected_plot = st.selectbox("Prediction Plot", plot_matches, key="plot_select")
    else:
        selected_plot = plot_matches[0]
    st.image(os.path.join(plots_dir, selected_plot), width=PLOT_DISPLAY_WIDTH)
else:
    st.info("No plot found for this woreda.")

# -----------------------
# Model-wide diagnostic plots
# -----------------------
global_images = find_global_model_images(selected_model_type)
if global_images:
    st.subheader("🌐 Model-wide Diagnostics")
    display_labels = [os.path.basename(path) for path in global_images]
    chosen_label = st.selectbox(
        "Select diagnostic chart",
        display_labels,
        key=f"global_plot_{normalize_name(selected_model_type)}",
    )
    chosen_path = next(
        (path for path, label in zip(global_images, display_labels) if label == chosen_label),
        global_images[0],
    )
    st.image(chosen_path, width=PLOT_DISPLAY_WIDTH)


# -----------------------
# Predictions table
# -----------------------
pred_matches = find_matching_files(pred_dir, selected_woreda, PRED_EXTS)
if pred_matches:
    selected_pred = pred_matches[0] if len(pred_matches) == 1 else st.selectbox(
        "Prediction Table", pred_matches, key="pred_select"
    )
    pred_df = read_csv(os.path.join(pred_dir, selected_pred))
    if not pred_df.empty:
        st.subheader("📄 Prediction Samples")
        st.dataframe(pred_df)
else:
    st.info("Prediction CSV not found for this woreda.")

# -----------------------
# Future prediction controls
# -----------------------
st.subheader("🔮 Future Week Prediction")
artifact_bundle = load_artifact_bundle(selected_model_type, selected_woreda)
if not artifact_bundle:
    st.info("Artifacts directory missing for this model/woreda pair. Ensure the Artifacts folder is populated.")
else:
    feature_names = artifact_bundle.get("features") or []
    if not feature_names:
        st.info("Feature definitions not found for this model, so future prediction inputs cannot be generated.")
    else:
        default_row = artifact_bundle.get("default_row")
        if default_row is not None and default_row.size:
            reference = pd.DataFrame({
                "Feature": feature_names,
                "Last Observed": [float(val) for val in default_row]
            })
            with st.expander("Most recent feature snapshot", expanded=False):
                st.dataframe(reference)

        st.caption("Enter expected feature values for the upcoming week, then click predict to estimate malaria cases.")
        future_form_key = f"future_form_{normalize_name(selected_model_type)}_{normalize_name(selected_woreda)}"
        with st.form(key=future_form_key):
            future_inputs = {}
            for idx, feature in enumerate(feature_names):
                default_value = float(default_row[idx]) if default_row is not None and idx < len(default_row) else 0.0
                input_key = f"future_{normalize_name(selected_model_type)}_{normalize_name(selected_woreda)}_{idx}"
                future_inputs[feature] = st.number_input(
                    feature,
                    value=default_value,
                    step=0.1,
                    format="%.4f",
                    key=input_key,
                )
            submitted = st.form_submit_button("Predict next week")

        if submitted:
            try:
                prediction_value = predict_future_week(artifact_bundle, future_inputs)
            except Exception as exc:
                st.error(f"Unable to produce future prediction: {exc}")
            else:
                st.success(f"Projected malaria cases for the next week: {prediction_value:.2f}")

# -----------------------
# Multi-week prediction
# -----------------------
st.subheader("🔮 Multi-Week Future Prediction")
n_weeks = st.slider("Number of weeks to predict", min_value=1, max_value=12, value=4, key="multi_week_slider")
if st.button("Run Multi-Week Prediction", key="multi_week_button"):
    try:
        predictions = predict_future_incidence(
            woreda=selected_woreda,
            n_weeks=n_weeks,
            model_type=selected_model_type
        )
        st.subheader("Multi-Week Predictions")
        pred_df = pd.DataFrame({
            "Week": [f"Week +{i+1}" for i in range(n_weeks)],
            "Predicted Cases": predictions
        })
        st.dataframe(pred_df)
        st.line_chart(pred_df.set_index("Week"))
    except Exception as e:
        st.error(f"Multi-week prediction failed: {e}")

# -----------------------
# Best-model comparison across families
# -----------------------
overall_metrics = load_all_metrics(BASE_DIR, model_types)
if not overall_metrics.empty:
    woreda_all = overall_metrics[overall_metrics["Woreda"] == selected_woreda]
    if not woreda_all.empty:
        st.subheader("🏆 Best Model Across All Families")
        best_row = woreda_all.sort_values("R2", ascending=False).head(1)
        best_model_name = best_row.iloc[0]["Model"]
        best_r2 = best_row.iloc[0]["R2"]
        st.write(f"**Top performer:** {best_model_name} (R² = {best_r2:.3f})")
        st.dataframe(woreda_all.sort_values("R2", ascending=False).reset_index(drop=True))

# -----------------------
# Model artifact preview
# -----------------------
st.subheader("🧠 Model Artifacts")
model_matches = find_matching_files(models_dir, selected_woreda, MODEL_EXTS)
if model_matches:
    artifact = st.selectbox("Select artifact", model_matches, key="artifact_select")
    artifact_path = os.path.join(models_dir, artifact)
    st.caption(f"File: {artifact}")
    ext = os.path.splitext(artifact)[1].lower()
    if ext in KERAS_EXTS:
        if st.button("Load Keras model summary", key=f"load_summary_{artifact}"):
            with st.spinner("Loading model…"):
                summary_text = render_keras_summary(artifact_path)
            st.text(summary_text)
    elif ext == ".pkl":
        if st.button("Show training info", key=f"load_pickle_{artifact}"):
            payload = load_pickle_payload(artifact_path)
            if payload is not None:
                if isinstance(payload, (dict, list)):
                    st.json(payload)
                else:
                    st.write(payload)
    else:
        st.info("Artifact preview only available for .keras and .pkl files. Download from the section below if needed.")
else:
    st.info("No model artifact found for this woreda.")

# -----------------------
# Scaler preview
# -----------------------
st.subheader("🧪 Scaler Details")
scaler_matches = find_matching_files(scalers_dir, selected_woreda, SCALER_EXTS)
if scaler_matches:
    scaler_file = st.selectbox("Select scaler", scaler_matches, key="scaler_select")
    scaler_path = os.path.join(scalers_dir, scaler_file)
    st.caption(f"Scaler file: {scaler_file}")
    if st.button("Show scaler payload", key=f"scaler_payload_{scaler_file}"):
        payload = load_pickle_payload(scaler_path)
        if payload is not None:
            if isinstance(payload, (dict, list)):
                st.json(payload)
            else:
                st.write(payload)
else:
    st.info("No scaler .pkl file found for this woreda.")

# -----------------------
# Download helper
# -----------------------
st.subheader("💾 Download Any File")
all_files = []
for root, _, files in os.walk(model_dir):
    for file in files:
        all_files.append(os.path.join(root, file))

if all_files:
    download_choice = st.selectbox("Choose file", all_files, key="download_choice")
    with open(download_choice, "rb") as fh:
        st.download_button("Download", fh, file_name=os.path.basename(download_choice))
else:
    st.info("No files available for download in this model folder.")