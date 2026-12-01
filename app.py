# ==============================================================================
# FILE: app.py — DASHBOARD STREAMLIT HYBRID AI (KELOMPOK 5)
# Topik: Smart Home Appliance Energy Forecasting (GA + PSO + LSTM + Fuzzy)
# ==============================================================================
import os
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

from fuzzy_system import build_energy_fis, evaluate_energy_status

# Konfigurasi Halaman
st.set_page_config(
    page_title="Smart Home Energy Forecasting | Kelompok 5",
    page_icon="⚡",
    layout="wide"
)

# ==============================================================================
# HELPER: LOAD MODEL & SCALER (DENGAN CACHE AGAR CEPAT)
# ==============================================================================
@st.cache_resource
def load_artifacts():
    artifacts = {"model": None, "model_name": None, "scaler_X": None, "scaler_y": None, "window": 12}
    try:
        import tensorflow as tf
        # Prioritaskan GA+LSTM (W14 terbaik di Val RMSE & Test MAE), fallback ke GA+PSO+LSTM
        if os.path.exists("models/model_B_ga_lstm.keras"):
            artifacts["model"] = tf.keras.models.load_model("models/model_B_ga_lstm.keras")
            artifacts["model_name"] = "GA + LSTM (7 Fitur, Window 12)"
            artifacts["window"] = 12
        elif os.path.exists("models/model_D_ga_pso_lstm.keras"):
            artifacts["model"] = tf.keras.models.load_model("models/model_D_ga_pso_lstm.keras")
            artifacts["model_name"] = "GA + PSO + LSTM (7 Fitur, Window 11)"
            artifacts["window"] = 11

        if os.path.exists("models/scaler_X_ga.pkl"):
            artifacts["scaler_X"] = joblib.load("models/scaler_X_ga.pkl")
        if os.path.exists("models/scaler_y.pkl"):
            artifacts["scaler_y"] = joblib.load("models/scaler_y.pkl")
    except Exception as e:
        artifacts["error"] = str(e)
    return artifacts

# Data Rekap 4 Model (Hasil Minggu 14)
COMPARISON_DATA = pd.DataFrame([
    {"Model": "Baseline LSTM",   "Fitur": 29, "Window": 12, "LSTM Units": 64,  "Dropout": 0.200, "LR": 0.00100, "Val RMSE (Wh)": 57.23, "Test RMSE (Wh)": 59.32, "Test MAE (Wh)": 28.25, "Test R²": 0.5751, "Train Time (s)": 89.54},
    {"Model": "GA + LSTM",       "Fitur": 7,  "Window": 12, "LSTM Units": 64,  "Dropout": 0.200, "LR": 0.00100, "Val RMSE (Wh)": 57.05, "Test RMSE (Wh)": 59.83, "Test MAE (Wh)": 27.28, "Test R²": 0.5678, "Train Time (s)": 104.60},
    {"Model": "PSO + LSTM",      "Fitur": 29, "Window": 10, "LSTM Units": 112, "Dropout": 0.211, "LR": 0.00395, "Val RMSE (Wh)": 57.32, "Test RMSE (Wh)": 60.39, "Test MAE (Wh)": 27.75, "Test R²": 0.5594, "Train Time (s)": 103.93},
    {"Model": "GA + PSO + LSTM", "Fitur": 7,  "Window": 11, "LSTM Units": 88,  "Dropout": 0.203, "LR": 0.00510, "Val RMSE (Wh)": 58.73, "Test RMSE (Wh)": 61.90, "Test MAE (Wh)": 31.80, "Test R²": 0.5374, "Train Time (s)": 50.02},
])

GA_SELECTED = ["T3", "T4", "T5", "T7", "Press_mm_hg", "Windspeed"]

# ==============================================================================
# NAVIGASI SIDEBAR (8 MENU WAJIB)
# ==============================================================================
st.sidebar.title("⚡ Kelompok 5 — ITK")
st.sidebar.caption("Hybrid Intelligent System: GA + PSO + LSTM + Fuzzy")

menu = st.sidebar.radio(
    "Pilih Halaman:",
    [
        "1. Overview",
        "2. Dataset Explorer",
        "3. GA Optimization",
        "4. PSO Optimization",
        "5. Neural Network",
        "6. Fuzzy Inference",
        "7. Prediction / Simulation",
        "8. Model Comparison",
    ]
)

st.sidebar.markdown("---")
st.sidebar.info("Mata Kuliah: Kecerdasan Buatan (TE2514031)\nSemester Gasal 2026/2027")

# ==============================================================================
# 1. OVERVIEW
# ==============================================================================
if menu == "1. Overview":
    st.title("⚡ Smart Home Appliance Energy Forecasting")
    st.subheader("Sistem AI Hibrida: Genetic Algorithm + PSO + LSTM + Fuzzy Logic")

    col1, col2 = st.columns([2, 1])
    with col1:
        st.markdown("""
        ### Latar Belakang & Tujuan
        Konsumsi energi peralatan rumah tangga bersifat fluktuatif dan dipengaruhi oleh suhu ruangan,
        kelembapan, kondisi cuaca, serta pola waktu. Proyek ini membangun sistem peramalan dan pendukung
        keputusan energi rumah pintar secara terintegrasi:
        1. **Genetic Algorithm (GA):** Seleksi fitur sensor & cuaca paling informatif (mereduksi 28 kandidat menjadi 6 fitur utama).
        2. **Particle Swarm Optimization (PSO):** Optimasi *hyperparameter* LSTM (`window_length`, `lstm_units`, `dropout`, `learning_rate`).
        3. **Long Short-Term Memory (LSTM):** Memprediksi konsumsi energi (`Appliances` dalam Wh) berbasis deret waktu (*time-series*).
        4. **Fuzzy Inference System (Mamdani):** Mengonversi hasil prediksi energi & suhu ruangan menjadi 5 status keputusan (*Very Low* hingga *Very High*) beserta rekomendasi tindakan.
        """)
    with col2:
        st.markdown("### Anggota Kelompok 5")
        st.table(pd.DataFrame({
            "NIM": ["04231008", "04231044", "04231025", "04231037"],
            "Nama": ["Alvito Virgiawan", "Joshua Jhay Palullungan", "Dwi Pratiwi", "Hafidz Syaifullah"]
        }))

    st.markdown("### Arsitektur Pipeline Sistem")
    st.code(
        "Dataset UCI (ID 374) -> Chronological Split (70/15/15) & MinMaxScaler\n"
        "  -> GA Feature Selection (29 -> 7 fitur)\n"
        "  -> PSO Hyperparameter Tuning (window, units, dropout, lr)\n"
        "  -> LSTM Forecasting Engine (Prediksi Wh)\n"
        "  -> Fuzzy Logic Decision Layer (Status Energi + Rekomendasi)\n"
        "  -> Streamlit Public Dashboard",
        language="text"
    )

# ==============================================================================
# 2. DATASET EXPLORER
# ==============================================================================
elif menu == "2. Dataset Explorer":
