import numpy as np
import pandas as pd
import joblib
import os

def predict_future_incidence(
    woreda,
    n_weeks,
    model_type="ANN",   # ANN, SVR, GPR
    look_back=3
):
    # Normalize woreda name
    woreda_normalized = woreda.replace(" ", "_")
    
    # -----------------------
    # Load data
    # -----------------------
    data_path = os.path.join(os.path.dirname(__file__), "..", "malaria_weather_merged_final1.xlsx")
    df = pd.read_excel(data_path)
    df = df[df["Woreda"] == woreda].sort_values(["Year", "Epi_Week"])

    # Feature engineering (MUST match training)
    df["Rain_3wk_sum"] = df["Epi_Week_Precipitation"].rolling(3).sum().shift(1)
    df["Rain_4wk_sum"] = df["Epi_Week_Precipitation"].rolling(4).sum().shift(1)
    df["TempMax_lag2"] = df["Epi_Week_Max"].shift(2)
    df["TempMin_lag2"] = df["Epi_Week_Min"].shift(2)
    df["Humidity_lag2"] = df["Epi_Week_Relative"].shift(2)
    df["Humidity_3wk_mean"] = df["Epi_Week_Relative"].rolling(3).mean().shift(1)

    FEATURES = [
        "Total Malaria (Confirmed and Clinical)_SUM",
        "Rain_3wk_sum", "Rain_4wk_sum",
        "TempMax_lag2", "TempMin_lag2",
        "Humidity_lag2", "Humidity_3wk_mean"
    ]

    df = df[FEATURES].dropna()

    # -----------------------
    # Load scaler & model
    # -----------------------
    print(f"[DEBUG] Model type: {model_type}")
    if model_type == "ANN":
        scaler_path = os.path.join(os.path.dirname(__file__), "..", "data1", "ANN", "scalers", f"{woreda_normalized}_ANN_scaler.pkl")
        model_path = os.path.join(os.path.dirname(__file__), "..", "data1", "ANN", "models", f"{woreda_normalized}_ANN_model.pkl")
        print(f"[DEBUG] Loading scaler from: {scaler_path}")
        print(f"[DEBUG] Loading model from: {model_path}")
        scaler = joblib.load(scaler_path)
        model = joblib.load(model_path)
    elif model_type == "LSTM":
        scaler_path = os.path.join(os.path.dirname(__file__), "..", "data1", "LSTM", "scalers", f"scaler_{woreda_normalized}.pkl")
        model_path = os.path.join(os.path.dirname(__file__), "..", "data1", "LSTM", "models", f"LSTM_{woreda_normalized}.h5")
        print(f"[DEBUG] Loading scaler from: {scaler_path}")
        print(f"[DEBUG] Loading model from: {model_path}")
        scaler = joblib.load(scaler_path)
        model = joblib.load(model_path)
    elif model_type == "GRU":
        scaler_path = os.path.join(os.path.dirname(__file__), "..", "data1", "GRU", "scalers", f"scaler_{woreda_normalized}.pkl")
        model_path = os.path.join(os.path.dirname(__file__), "..", "data1", "GRU", "models", f"GRU_{woreda_normalized}.pkl")
        print(f"[DEBUG] Loading scaler from: {scaler_path}")
        print(f"[DEBUG] Loading model from: {model_path}")
        scaler = joblib.load(scaler_path)
        model = joblib.load(model_path)
    elif model_type == "SVR":
        scaler_path = os.path.join(os.path.dirname(__file__), "..", "data1", "SVR", "scalers", f"scaler_{woreda_normalized}.pkl")
        model_path = os.path.join(os.path.dirname(__file__), "..", "data1", "SVR", "models", f"SVR_{woreda_normalized}.pkl")
        print(f"[DEBUG] Loading scaler from: {scaler_path}")
        print(f"[DEBUG] Loading model from: {model_path}")
        scaler = joblib.load(scaler_path)
        model = joblib.load(model_path)
    elif model_type == "GPR":
        scaler_path = os.path.join(os.path.dirname(__file__), "..", "data1", "GPR", "scalers", f"{woreda_normalized}_GPR_scaler.pkl")
        model_path = os.path.join(os.path.dirname(__file__), "..", "data1", "GPR", "models", f"{woreda_normalized}_GPR_model.pkl")
        print(f"[DEBUG] Loading scaler from: {scaler_path}")
        print(f"[DEBUG] Loading model from: {model_path}")
        scaler = joblib.load(scaler_path)
        model = joblib.load(model_path)
    else:
        raise ValueError(f"Unknown model type: {model_type}")

    # -----------------------
    # Start rolling prediction
    # -----------------------
    scaled_data = scaler.transform(df.values)
    history = scaled_data[-look_back:]
    predictions = []

    for _ in range(n_weeks):
        if model_type in ["LSTM", "GRU"]:
            # LSTM and GRU expect input shape (1, 3, 7)
            X = history.reshape(1, 3, 7)
        else:
            X = history.reshape(1, -1)

        y_scaled = model.predict(X).flatten()[0]

        # Inverse transform
        temp = np.zeros((1, scaled_data.shape[1]))
        temp[0, 0] = y_scaled
        y_real = scaler.inverse_transform(temp)[0, 0]

        predictions.append(round(float(y_real), 2))

        # Append prediction for next step
        next_row = history[-1].copy()
        next_row[0] = y_scaled
        history = np.vstack([history[1:], next_row])

    return predictions
