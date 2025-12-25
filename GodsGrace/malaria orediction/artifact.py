import os
import json
import joblib
import numpy as np
import streamlit as st
from tensorflow.keras.models import load_model
from tensorflow.keras import Model as KerasModel
from sklearn.preprocessing import StandardScaler


def reshape_sequence(array_like, feature_count):
    """Return array with shape (timesteps, features) when possible."""
    arr = np.asarray(array_like)
    if arr.ndim == 1 and feature_count > 0 and arr.size % feature_count == 0:
        timesteps = arr.size // feature_count
        return arr.reshape(timesteps, feature_count)
    return arr

# -----------------------------
# CONFIG
# -----------------------------
ARTIFACTS_DIR = r"C:\Users\peter\GodsGrace\malaria orediction\Artifacts"
MODELS = ["ANN", "LSTM", "GRU", "SVR", "GPR"]


def reshape_sequence(array_like, feature_count):
    arr = np.asarray(array_like)
    if arr.ndim == 1 and feature_count and arr.size % feature_count == 0:
        timesteps = arr.size // feature_count
        return arr.reshape(timesteps, feature_count)
    return arr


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
            if seq.ndim == 2:
                if timesteps and seq.shape[0] != timesteps:
                    if seq.shape[0] > timesteps:
                        seq = seq[-timesteps:, :]
                    else:
                        st.error(
                            f"Sequence shorter ({seq.shape[0]}) than required timesteps ({timesteps})."
                        )
                        st.stop()
                if seq.shape[1] != features:
                    st.error(
                        f"Sequence feature size {seq.shape[1]} does not match model expectation {features}."
                    )
                    st.stop()
                return seq.reshape(1, seq.shape[0], seq.shape[1])
            st.error(f"Scaled sequence must be 2D for sequence models. Got {seq.shape}.")
            st.stop()
        else:
            expected_features = input_shape[1] if input_shape else scaler_feature_count
            vector = scaled_sequence.reshape(1, -1) if scaled_sequence.ndim > 2 else scaled_sequence
            if vector.ndim == 2 and vector.shape[0] > 1:
                vector = vector[-1].reshape(1, -1)
            if expected_features and vector.shape[1] != expected_features:
                flattened = scaled_sequence.reshape(1, -1)
                if flattened.shape[1] == expected_features:
                    vector = flattened
                elif scaled_sequence.ndim == 2 and scaled_sequence.shape[1] == expected_features:
                    vector = scaled_sequence[-1].reshape(1, -1)
                else:
                    st.error(
                        f"Vector length {vector.shape[1]} does not match expected {expected_features}."
                    )
                    st.stop()
            return vector
    # Non-Keras models expect 2D arrays
    if scaled_sequence.ndim == 2 and scaled_sequence.shape[0] > 1:
        return scaled_sequence[-1].reshape(1, -1)
    if scaled_sequence.ndim == 1:
        return scaled_sequence.reshape(1, -1)
    return scaled_sequence

st.title("Malaria Prediction Artifacts Loader")

# -----------------------------
# SELECT MODEL AND WOREDA
# -----------------------------
selected_model = st.selectbox("Select Model", MODELS)

# List all woredas for the selected model
model_dir = os.path.join(ARTIFACTS_DIR, selected_model)
woredas = [d for d in os.listdir(model_dir) if os.path.isdir(os.path.join(model_dir, d))]
selected_woreda = st.selectbox("Select Woreda", woredas)

# -----------------------------
# BUILD PATHS
# -----------------------------
woreda_path = os.path.join(model_dir, selected_woreda)
scaler_path = os.path.join(woreda_path, "scaler.pkl")
model_path = os.path.join(woreda_path, "model.keras")
last_sequence_path = os.path.join(woreda_path, "last_sequence.npy")
features_path = os.path.join(woreda_path, "features.json")
metrics_path = os.path.join(woreda_path, "metrics.json")

# -----------------------------
# LOAD ARTIFACTS
# -----------------------------
# Scaler
scaler = joblib.load(scaler_path)

# Model
if selected_model in ["ANN", "LSTM", "GRU"]:
    model = load_model(model_path)
else:  # SVR or GPR
    model = joblib.load(model_path)

# Last sequence (for time series models)
last_sequence = np.load(last_sequence_path)

# Features
with open(features_path, "r") as f:
    features = json.load(f)

# Metrics
with open(metrics_path, "r") as f:
    metrics = json.load(f)

# -----------------------------
# DISPLAY INFO
# -----------------------------
st.subheader(f"Loaded {selected_model} for {selected_woreda}")
st.write("Features:", features)
st.write("Metrics:", metrics)
st.write("Last sequence shape:", last_sequence.shape)

# -----------------------------
# PREDICTION EXAMPLE
# -----------------------------
# -----------------------------
# PREDICTION EXAMPLE
# -----------------------------
st.subheader("Predict Next Value")

scaler_feature_count = getattr(scaler, "n_features_in_", None)
feature_count = len(features) if isinstance(features, list) else scaler_feature_count
reshaped_seq = reshape_sequence(last_sequence, feature_count)

if scaler_feature_count and reshaped_seq.ndim == 2 and reshaped_seq.shape[1] != scaler_feature_count:
    st.error(
        f"Scaler expects {scaler_feature_count} features but got {reshaped_seq.shape[1]} per timestep."
    )
    st.stop()

scaled = prepare_scaled_input(reshaped_seq, scaler)
model_ready_input = build_model_input(model, scaled, scaler_feature_count)

if isinstance(model, KerasModel):
    prediction = model.predict(model_ready_input, verbose=0)
else:
    prediction = model.predict(model_ready_input)

prediction_value = float(np.asarray(prediction).flatten()[0])

st.write(f"### Next prediction: {prediction_value}")

