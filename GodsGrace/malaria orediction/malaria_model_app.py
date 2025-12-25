import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

st.set_page_config(page_title="Malaria Prediction Dashboard", layout="wide")
st.title("🦟 Malaria Prediction Analytics Dashboard")

BASE_DIR = r"C:\Users\peter\GodsGrace\malaria orediction\data"

if not os.path.exists(BASE_DIR):
    st.error(f"Folder '{BASE_DIR}' not found")
    st.stop()

# Discover available models via their CSV result files.
result_files = [f for f in os.listdir(BASE_DIR) if f.endswith("_results.csv")]
if not result_files:
    st.error("No <model>_results.csv files found in the data directory.")
    st.stop()

models = sorted([f[:-12] for f in result_files])  # strip '_results.csv'

# Collect all unique woredas from all models
all_woredas = set()
for m in models:
    csv_path = os.path.join(BASE_DIR, f"{m}_results.csv")
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
        all_woredas.update(df["Woreda"].unique())
all_woredas = sorted(all_woredas)

# --------------------------------------------------
# Sidebar
# --------------------------------------------------
st.sidebar.header("Controls")
mode = st.sidebar.radio("Select Mode", ["Single Model Analysis", "Compare Models"])

# Woreda selection for best model display
selected_woreda = st.sidebar.selectbox("Select Woreda for Best Model", all_woredas)

# Find best performing model for selected woreda
best_model_info = None
if selected_woreda:
    best_r2 = -float('inf')
    for m in models:
        csv_path = os.path.join(BASE_DIR, f"{m}_results.csv")
        if os.path.exists(csv_path):
            df = pd.read_csv(csv_path)
            row = df[df["Woreda"] == selected_woreda]
            if not row.empty:
                r2 = row["R2"].values[0]
                if r2 > best_r2:
                    best_r2 = r2
                    best_model_info = {
                        "Model": m,
                        "R2": r2,
                        "RMSE": row["RMSE"].values[0],
                        "MAE": row["MAE"].values[0]
                    }

if best_model_info:
    st.sidebar.subheader(f"🏆 Best Model for {selected_woreda}")
    st.sidebar.write(f"**Model:** {best_model_info['Model']}")
    st.sidebar.write(f"**R²:** {best_model_info['R2']:.3f}")
    st.sidebar.write(f"**RMSE:** {best_model_info['RMSE']:.3f}")
    st.sidebar.write(f"**MAE:** {best_model_info['MAE']:.3f}")


def get_plot_dir(model_name: str) -> str:
    """Return the directory that holds per-woreda plots for a model."""
    candidate = os.path.join(BASE_DIR, f"{model_name}_woreda_plots")
    return candidate if os.path.isdir(candidate) else ""

# ==================================================
# SINGLE MODEL ANALYSIS
# ==================================================
if mode == "Single Model Analysis":

    model = st.sidebar.selectbox("Select Model", models)
    model_plot_dir = get_plot_dir(model)
    csv_path = os.path.join(BASE_DIR, f"{model}_results.csv")

    df_all = None
    if os.path.exists(csv_path):
        df_all = pd.read_csv(csv_path)

        # ------------------ Overall metrics
        st.subheader(f"📊 Overall Performance – {model}")
        overall = (
            df_all[["R2", "RMSE", "MAE"]]
            .agg(["mean", "median", "std"])
            .round(3)
        )
        st.dataframe(overall)

    else:
        st.warning(f"No CSV found for {model}")

    # ------------------ Woreda selection
    if not model_plot_dir:
        st.warning(f"Plot folder for {model} not found. Expected '{model}_woreda_plots'.")
        images = []
    else:
        images = [f for f in os.listdir(model_plot_dir) if f.endswith(".png")]

    woredas = sorted({img.split("_")[0] for img in images}) if images else []
    if not woredas and df_all is not None:
        woredas = sorted(df_all["Woreda"].unique())

    if not woredas:
        st.warning("No woreda plots or entries available for this model.")
        st.stop()
    woreda = st.sidebar.selectbox("Select Woreda", woredas)

    # ------------------ Prediction plot
    st.subheader(f"{woreda} – {model} Prediction")
    for img in images:
        if img.startswith(woreda):
            st.image(os.path.join(model_plot_dir, img), use_column_width=True)
            break

    # ------------------ Per-woreda metrics
    if df_all is not None:
        row = df_all[df_all["Woreda"] == woreda]
        if not row.empty:
            st.subheader("📌 Woreda Performance Metrics")
            st.dataframe(row[["R2", "RMSE", "MAE"]])

        # ------------------ Actual vs Predicted
        if {"Week", "Actual", "Predicted"}.issubset(df_all.columns):
            df_w = df_all[df_all["Woreda"] == woreda]

            fig, ax = plt.subplots(figsize=(9, 4))
            ax.plot(df_w["Week"], df_w["Actual"], label="Actual", color="black")
            ax.plot(df_w["Week"], df_w["Predicted"], "--", label="Predicted")
            ax.set_title("Actual vs Predicted")
            ax.legend()
            st.pyplot(fig)

            # ------------------ Correlation
            feature_cols = [
                c for c in df_all.columns
                if c not in ["Woreda", "Week", "Actual", "Predicted", "R2", "RMSE", "MAE"]
            ]
            if feature_cols:
                st.subheader("🔗 Feature Correlation")
                corr = df_w[feature_cols + ["Actual"]].corr()
                fig, ax = plt.subplots(figsize=(8, 6))
                sns.heatmap(corr, annot=True, cmap="coolwarm", ax=ax)
                st.pyplot(fig)

            # ------------------ Statistics
            st.subheader("📈 Descriptive Statistics")
            st.dataframe(df_w.describe().T)

# ==================================================
# COMPARE MODELS
# ==================================================
else:
    st.subheader("📊 Overall Model Comparison")

    metrics = []

    for m in models:
        csv = os.path.join(BASE_DIR, f"{m}_results.csv")
        if os.path.exists(csv):
            df = pd.read_csv(csv)
            metrics.append({
                "Model": m,
                "Mean R2": df["R2"].mean(),
                "Mean RMSE": df["RMSE"].mean(),
                "Mean MAE": df["MAE"].mean()
            })

    metrics_df = pd.DataFrame(metrics).round(3)

    if metrics_df.empty:
        st.warning("No metrics available.")
        st.stop()

    st.dataframe(metrics_df.sort_values("Mean R2", ascending=False))

    # ------------------ Bar charts
    col1, col2, col3 = st.columns(3)

    with col1:
        fig, ax = plt.subplots()
        ax.bar(metrics_df["Model"], metrics_df["Mean R2"])
        ax.set_title("Mean R²")
        st.pyplot(fig)

    with col2:
        fig, ax = plt.subplots()
        ax.bar(metrics_df["Model"], metrics_df["Mean RMSE"])
        ax.set_title("Mean RMSE")
        st.pyplot(fig)

    with col3:
        fig, ax = plt.subplots()
        ax.bar(metrics_df["Model"], metrics_df["Mean MAE"])
        ax.set_title("Mean MAE")
        st.pyplot(fig)

    # ------------------ Woreda comparison
    st.subheader("🔍 Compare Models for a Woreda")

    all_woredas = sorted({
        w
        for m in models
        if os.path.exists(os.path.join(BASE_DIR, f"{m}_results.csv"))
        for w in pd.read_csv(os.path.join(BASE_DIR, f"{m}_results.csv"))["Woreda"].unique()
    })

    woreda = st.selectbox("Select Woreda", all_woredas)

    rows = []
    for m in models:
        csv = os.path.join(BASE_DIR, f"{m}_results.csv")
        if os.path.exists(csv):
            df = pd.read_csv(csv)
            r = df[df["Woreda"] == woreda]
            if not r.empty:
                rows.append({
                    "Model": m,
                    "R2": r["R2"].values[0],
                    "RMSE": r["RMSE"].values[0],
                    "MAE": r["MAE"].values[0]
                })

    st.dataframe(pd.DataFrame(rows).sort_values("R2", ascending=False))
