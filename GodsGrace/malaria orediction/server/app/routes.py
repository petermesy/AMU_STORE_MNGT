"""REST API endpoints mirroring Streamlit helper logic."""
from __future__ import annotations

import os
import io
import json
import pickle
import warnings
from typing import Iterable, List, Optional, Tuple

from flask import Blueprint, jsonify, request, send_file, abort
import numpy as np
import pandas as pd
import joblib
from tensorflow.keras.models import load_model
from tensorflow.keras import Model as KerasModel
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))
from utils.prediction import predict_future_incidence

try:
    from sklearn.exceptions import InconsistentVersionWarning
except ImportError:  # pragma: no cover
    InconsistentVersionWarning = None

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "data1"))
ARTIFACTS_DIR = "Artifacts"
GLOBAL_ASSET_DIR = "data"
PLOT_EXTS = (".png", ".jpg", ".jpeg")
PRED_EXTS = (".csv",)
MODEL_EXTS = (".keras", ".h5", ".hdf5", ".pkl", ".joblib", ".sav")
KERAS_EXTS = {".keras", ".h5", ".hdf5"}
SCALER_EXTS = (".pkl",)

api_bp = Blueprint("api", __name__)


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
    return pd.read_csv(path)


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


def load_pickle_payload(model_path: str):
    with open(model_path, "rb") as fh:
        return pickle.load(fh)


def load_joblib_artifact(path: str):
    if not path or not os.path.exists(path):
        return None
    with warnings.catch_warnings():
        if InconsistentVersionWarning:
            warnings.simplefilter("ignore", category=InconsistentVersionWarning)
        return joblib.load(path)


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
                raise ValueError(c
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
    # Look for scaler and model in data1/<model_type>/scalers and models, matching your actual folder structure and naming
    base_dir = BASE_DIR
    scaler_dir = os.path.join(base_dir, model_type, "scalers")
    model_dir = os.path.join(base_dir, model_type, "models")
    # Normalize woreda name to match file naming (replace spaces with underscores)
    woreda_norm = woreda.replace(" ", "_")
    scaler_pattern = f"{woreda_norm}_{model_type}_scaler.pkl"
    scaler_path = os.path.join(scaler_dir, scaler_pattern)
    print(f"[DEBUG] Looking for scaler at: {scaler_path}")
    # Find a model file (optional, just return first if exists)
    model_path = ""
    if os.path.isdir(model_dir):
        for fname in os.listdir(model_dir):
            if woreda_norm in fname and (fname.endswith(".h5") or fname.endswith(".pkl") or fname.endswith(".joblib") or fname.endswith(".sav")):
                model_path = os.path.join(model_dir, fname)
                break
    # Features and default_row are not available in your structure, so return empty/defaults
    features = []
    feature_count = 0
    history = np.empty((0, 1))
    default_row = None
    return {
        "scaler_path": scaler_path if os.path.exists(scaler_path) else "",
        "model_path": model_path,
        "features": features,
        "feature_count": feature_count,
        "history": history,
        "default_row": default_row,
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


@api_bp.get("/models")
def get_models():
    return jsonify(list_model_types(BASE_DIR))


@api_bp.get("/models/<model>/metrics")
def get_metrics(model: str):
    metrics_dir = os.path.join(BASE_DIR, model, "metrics")
    path = locate_csv_with_keywords(metrics_dir, f"{model}_metrics.csv", ("metrics",))
    df = read_csv(path)
    return df.to_json(orient="records")


@api_bp.get("/models/<model>/metrics/high-accuracy")
def get_high_accuracy(model: str):
    metrics_dir = os.path.join(BASE_DIR, model, "metrics")
    path = locate_csv_with_keywords(metrics_dir, f"{model}_metrics.csv", ("metrics",))
    df = read_csv(path)
    filtered, threshold, column, is_fraction = filter_high_accuracy(df)
    payload = {
        "threshold": threshold,
        "column": column,
        "is_fraction": is_fraction,
        "rows": json.loads(filtered.to_json(orient="records")),
    }
    return jsonify(payload)


@api_bp.get("/models/<model>/woredas")
def get_woredas(model: str):
    metrics_dir = os.path.join(BASE_DIR, model, "metrics")
    path = locate_csv_with_keywords(metrics_dir, f"{model}_metrics.csv", ("metrics",))
    df = read_csv(path)
    if df.empty:
        plots_dir = os.path.join(BASE_DIR, model, "plots")
        if not os.path.isdir(plots_dir):
            return jsonify([])
        names = {normalize_name(f).replace("_", " ").title() for f in os.listdir(plots_dir)}
        return jsonify(sorted(names))
    return jsonify(sorted(df["Woreda"].dropna().unique()))


@api_bp.get("/models/<model>/woredas/<woreda>/plots")
def get_plots(model: str, woreda: str):
    plots_dir = os.path.join(BASE_DIR, model, "plots")
    matches = find_matching_files(plots_dir, woreda, PLOT_EXTS)
    return jsonify(matches)


@api_bp.get("/models/<model>/woredas/<woreda>/plots/<path:filename>")
def stream_plot(model: str, woreda: str, filename: str):
    full = os.path.join(BASE_DIR, model, "plots", filename)
    if not os.path.exists(full):
        abort(404)
    return send_file(full)


@api_bp.get("/models/<model>/diagnostics")
def get_global_diagnostics(model: str):
    return jsonify(find_global_model_images(model))


@api_bp.get("/models/<model>/woredas/<woreda>/predictions")
def get_prediction_table(model: str, woreda: str):
    pred_dir = os.path.join(BASE_DIR, model, "predictions")
    matches = find_matching_files(pred_dir, woreda, PRED_EXTS)
    if not matches:
        return jsonify([])
    df = read_csv(os.path.join(pred_dir, matches[0]))
    return df.to_json(orient="records")


@api_bp.get("/models/<model>/woredas/<woreda>/artifact")
def get_artifact_bundle(model: str, woreda: str):
    bundle = load_artifact_bundle(model, woreda)
    if not bundle:
        abort(404)
    serialized = {
        key: (value.tolist() if isinstance(value, np.ndarray) else value)
        for key, value in bundle.items()
    }
    return jsonify(serialized)


@api_bp.post("/models/<model>/woredas/<woreda>/predict/multi")
def post_multi_future_prediction(model: str, woreda: str):
    payload = request.get_json(force=True, silent=True) or {}
    n_weeks = payload.get("n_weeks", 4)
    try:
        predictions = predict_future_incidence(
            woreda=woreda,
            n_weeks=n_weeks,
            model_type=model
        )
        print(f"Predictions for {woreda}: {predictions}")
    except Exception as exc:
        import traceback
        print(f"[ERROR] Exception in /predict/multi: {exc}")
        traceback.print_exc()
        return jsonify({"error": str(exc)}), 400
    return jsonify({"predictions": predictions})


@api_bp.get("/models/<model>/woredas/<woreda>/artifacts")
def list_model_artifacts(model: str, woreda: str):
    models_dir = os.path.join(BASE_DIR, model, "models")
    scalers_dir = os.path.join(BASE_DIR, model, "scalers")
    return jsonify({
        "models": find_matching_files(models_dir, woreda, MODEL_EXTS),
        "scalers": find_matching_files(scalers_dir, woreda, SCALER_EXTS),
    })


@api_bp.get("/best-model/<woreda>")
def get_best_model_for_woreda(woreda: str):
    """Get the best performing model for a given woreda across all models."""
    model_types = list_model_types(BASE_DIR)
    results = []

    for model_type in model_types:
        metrics_dir = os.path.join(BASE_DIR, model_type, "metrics")
        metrics_path = locate_csv_with_keywords(
            metrics_dir,
            f"{model_type}_metrics.csv",
            keywords=("metrics",)
        )
        if os.path.exists(metrics_path):
            df = pd.read_csv(metrics_path)
            # Try to find row for this woreda
            row = df[df["Woreda"] == woreda]
            if not row.empty:
                def get_val(col):
                    try:
                        return float(row[col].values[0])
                    except Exception:
                        return None
                results.append({
                    "Model": model_type,
                    "R2": get_val("R2"),
                    "RMSE": get_val("RMSE"),
                    "MAE": get_val("MAE"),
                })

    # Return list (possibly empty) sorted by R2 desc (None last)
    results_sorted = sorted(results, key=lambda x: (x["R2"] is None, -(x["R2"] or 0)))
    return jsonify({"models": results_sorted})


@api_bp.get("/download")
def download_file():
    path = request.args.get("path")
    if not path or not os.path.exists(path):
        abort(404)
    return send_file(path, as_attachment=True)
