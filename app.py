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
    st.title("📊 Dataset Explorer")
    st.markdown("**Sumber:** [UCI Appliances Energy Prediction (ID 374)](https://archive.ics.uci.edu/dataset/374/appliances+energy+prediction)")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Baris", "19.735")
    c2.metric("Total Kolom Awal", "29")
    c3.metric("Missing Values", "0 (0%)")
    c4.metric("Interval Sampling", "10 Menit")

    st.markdown("""
    ### Protokol Preprocessing & Pencegahan Data Leakage
    * **Pembersihan Noise:** Kolom `rv1` dan `rv2` (variabel acak sintetis) dihapus.
    * **Rekayasa Fitur Temporal:** Ditambahkan `hour_sin`, `hour_cos`, dan `is_weekend`.
    * **Chronological Split:** 70% Train (13.814 baris), 15% Validation (2.960 baris), 15% Test (2.961 baris) tanpa *shuffle*.
    * **Scaling:** `MinMaxScaler` di-*fit* **hanya pada Train Set** lalu ditransformasikan ke Validation dan Test Set.
    """)

    for img_path, caption in [
        ("assets/eda_overview.png", "Distribusi Target & Tren Konsumsi Energi"),
        ("assets/eda_correlation_matrix.png", "Matriks Korelasi Fitur Sensor & Cuaca")
    ]:
        if os.path.exists(img_path):
            st.image(img_path, caption=caption, use_container_width=True)

# ==============================================================================
# 3. GA OPTIMIZATION
# ==============================================================================
elif menu == "3. GA Optimization":
    st.title("🧬 Genetic Algorithm (GA) — Feature Selection")

    st.markdown("### Rumus Objective / Fitness Function (Minimasi)")
    st.latex(r"\text{Fitness} = \text{RMSE}_{\text{val}} + \alpha \cdot \left(\frac{N_{\text{selected}}}{N_{\text{total}}}\right), \quad \alpha = 2.0")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Best Fitness (Seed 25)", "62.597")
    c2.metric("Best Val RMSE", "62.17 Wh")
    c3.metric("Mean ± Std (4 Seed)", "63.42 ± 1.04 Wh")
    c4.metric("Reduksi Fitur", "75.86% (29 → 7)")

    st.markdown("### Log Konvergensi Multi-Run (4 Independent Runs)")
    ga_runs = pd.DataFrame([
        {"Seed": 8,  "Generasi": "4/8", "Best Fitness": 65.825, "Val RMSE (Wh)": 64.97, "Fitur Aktif": "12/28"},
        {"Seed": 25, "Generasi": "7/8", "Best Fitness": 62.597, "Val RMSE (Wh)": 62.17, "Fitur Aktif": "6/28 (Terbaik)"},
        {"Seed": 37, "Generasi": "8/8", "Best Fitness": 63.650, "Val RMSE (Wh)": 62.86, "Fitur Aktif": "11/28"},
        {"Seed": 44, "Generasi": "8/8", "Best Fitness": 64.326, "Val RMSE (Wh)": 63.68, "Fitur Aktif": "9/28"},
    ])
    st.dataframe(ga_runs, use_container_width=True, hide_index=True)

    if os.path.exists("assets/ga_convergence_curve.png"):
        st.image("assets/ga_convergence_curve.png", caption="Kurva Konvergensi GA (4 Seed)", use_container_width=True)

    st.markdown("### Fitur Terpilih (Seed 25)")
    st.success(f"**6 Fitur Terpilih (+1 Lag Target `Appliances`):** {', '.join(GA_SELECTED)}")

# ==============================================================================
# 4. PSO OPTIMIZATION
# ==============================================================================
elif menu == "4. PSO Optimization":
    st.title("🐝 Particle Swarm Optimization (PSO) — Hyperparameter Tuning")

    st.markdown("### Ruang Pencarian (Search Space 4 Dimensi)")
    bounds_df = pd.DataFrame([
        {"Hyperparameter": "window_length", "Lower Bound": 6,      "Upper Bound": 24,   "Best PSO+LSTM": 10,      "Best GA+PSO+LSTM": 11},
        {"Hyperparameter": "lstm_units",    "Lower Bound": 16,     "Upper Bound": 128,  "Best PSO+LSTM": 112,     "Best GA+PSO+LSTM": 88},
        {"Hyperparameter": "dropout",       "Lower Bound": 0.10,   "Upper Bound": 0.50, "Best PSO+LSTM": 0.211,   "Best GA+PSO+LSTM": 0.203},
        {"Hyperparameter": "learning_rate", "Lower Bound": 0.0005, "Upper Bound": 0.01, "Best PSO+LSTM": 0.00395, "Best GA+PSO+LSTM": 0.00510},
    ])
    st.dataframe(bounds_df, use_container_width=True, hide_index=True)

    c1, c2 = st.columns(2)
    c1.info("**PSO + LSTM (4 Seed: 8, 25, 37, 44)**\n- Best Val RMSE: **58.53 Wh** (Seed 44)\n- Mean ± Std: **58.91 ± 0.33 Wh**")
    c2.success("**GA + PSO + LSTM (4 Seed: 8, 25, 37, 44)**\n- Best Val RMSE: **57.70 Wh** (Seed 8)\n- Mean ± Std: **57.94 ± 0.15 Wh**")

    if os.path.exists("assets/pso_gbest_curve_multiseed.png"):
        st.image("assets/pso_gbest_curve_multiseed.png", caption="Kurva Konvergensi gbest PSO (Multi-Seed)", use_container_width=True)

# ==============================================================================
# 5. NEURAL NETWORK
# ==============================================================================
elif menu == "5. Neural Network":
    st.title("🧠 Neural Network — Arsitektur LSTM")

    st.markdown("""
    ### Alasan Pemilihan Arsitektur LSTM
    Data konsumsi energi peralatan rumah tangga adalah deret waktu (*time-series*) dengan dependensi
    jangka pendek dan menengah. **Long Short-Term Memory (LSTM)** memiliki *cell state* dan mekanisme
    *forget/input/output gate* yang efektif menangkap pola sekuensial tanpa mengalami *vanishing gradient*.
    """)

    st.code(
        "Layer 1: LSTM(units, return_sequences=True) -> Dropout(rate)\n"
        "Layer 2: LSTM(units // 2, return_sequences=False) -> Dropout(rate)\n"
        "Layer 3: Dense(16, activation='relu')\n"
        "Output : Dense(1, activation='linear')  # Prediksi Appliances (Wh)\n"
        "Loss   : MSE | Optimizer: Adam | EarlyStopping (patience=5)",
        language="text"
    )

    st.markdown("### Ringkasan Metrik Evaluasi (Test Set)")
    st.dataframe(COMPARISON_DATA[["Model", "Fitur", "Val RMSE (Wh)", "Test RMSE (Wh)", "Test MAE (Wh)", "Test R²"]],
                 use_container_width=True, hide_index=True)

# ==============================================================================
# 6. FUZZY INFERENCE
# ==============================================================================
elif menu == "6. Fuzzy Inference":
    st.title("🎛️ Fuzzy Inference System (FIS — Mamdani)")

    st.markdown("""
    Sistem Fuzzy menerjemahkan angka prediksi energi (**Wh**) dan suhu ruangan **T3 (°C)** menjadi
    5 kategori status keputusan (**Very Low, Low, Normal, High, Very High**) menggunakan metode
    **Mamdani** dan defuzzifikasi **Centroid**.
    """)

    system, energy, temp, status = build_energy_fis()

    # Plot Membership Functions
    st.markdown("### Grafik Membership Functions")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for label in energy.terms:
        axes[0].plot(energy.universe, energy[label].mf, label=label)
    axes[0].set_title("Input 1: Predicted Energy (Wh)")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.3)

    for label in temp.terms:
        axes[1].plot(temp.universe, temp[label].mf, label=label)
    axes[1].set_title("Input 2: Indoor Temp T3 (°C)")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.3)

    for label in status.terms:
        axes[2].plot(status.universe, status[label].mf, label=label)
    axes[2].set_title("Output: Energy Status (0–100)")
    axes[2].legend(fontsize=8)
    axes[2].grid(alpha=0.3)

    plt.tight_layout()
    st.pyplot(fig)

    st.markdown("### Hasil Uji Validasi & Skenario Ekstrem")
    test_cases = [
        (25.0,  20.0, "Dini hari / Standby"),
        (65.0,  22.0, "Beban Ringan"),
        (140.0, 22.5, "Beban Normal"),
        (280.0, 22.0, "Beban Tinggi + Suhu Nyaman"),
        (290.0, 25.5, "Beban Tinggi + Suhu Hangat"),
        (850.0, 28.0, "Skenario Ekstrem (Spike > 600 Wh)")
    ]
    rows = []
    for wh, t, desc in test_cases:
        sc, lbl, act = evaluate_energy_status(wh, t)
        rows.append({"Skenario": desc, "Input Energi (Wh)": wh, "Suhu T3 (°C)": t, "Skor Fuzzy": sc, "Status": lbl, "Rekomendasi": act})
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

# ==============================================================================
# 7. PREDICTION / SIMULATION
# ==============================================================================
elif menu == "7. Prediction / Simulation":
    st.title("🔮 Prediction & Fuzzy Decision Simulation")
    artifacts = load_artifacts()

    if artifacts["model"] is not None:
        st.success(f"Model aktif: **{artifacts['model_name']}**")
    else:
        st.warning("File model `.keras` / scaler `.pkl` belum ditemukan di folder `models/`. Mode simulasi menggunakan estimasi baseline + Fuzzy FIS penuh.")

    tab_manual, tab_csv = st.tabs(["🎚️ Input Manual", "📂 Upload CSV"])

    with tab_manual:
        col1, col2 = st.columns(2)
        with col1:
            last_app = st.slider("Konsumsi Appliances Saat Ini (Wh)", 10.0, 600.0, 110.0, step=10.0)
            t3       = st.slider("Suhu Ruang Laundry — T3 (°C)", 15.0, 30.0, 22.0, step=0.5)
            t4       = st.slider("Suhu Ruang Kerja — T4 (°C)", 15.0, 30.0, 21.0, step=0.5)
            t5       = st.slider("Suhu Kamar Mandi — T5 (°C)", 15.0, 30.0, 20.0, step=0.5)
        with col2:
            t7       = st.slider("Suhu Ruang Setrika — T7 (°C)", 15.0, 30.0, 20.5, step=0.5)
            press    = st.slider("Tekanan Udara — Press_mm_hg (mmHg)", 725.0, 775.0, 755.0, step=0.5)
            wind     = st.slider("Kecepatan Angin — Windspeed (m/s)", 0.0, 14.0, 4.0, step=0.5)

        if st.button("🚀 Jalankan Prediksi & Keputusan Fuzzy", type="primary"):
            input_row = np.array([[last_app, t3, t4, t5, t7, press, wind]])

            if artifacts["model"] is not None and artifacts["scaler_X"] is not None and artifacts["scaler_y"] is not None:
                scaled_row = artifacts["scaler_X"].transform(input_row)
                seq = np.repeat(scaled_row, artifacts["window"], axis=0).reshape(1, artifacts["window"], 7)
                pred_scaled = artifacts["model"].predict(seq, verbose=0).flatten()[0]
                pred_wh = float(artifacts["scaler_y"].inverse_transform([[pred_scaled]])[0][0])
            else:
                # Fallback estimasi sederhana jika artefak .keras belum diunggah
                pred_wh = float(np.clip(last_app * 0.95 + (t3 - 20.0) * 3.5, 10.0, 800.0))

            score, status_lbl, action = evaluate_energy_status(pred_wh, t3)

            st.markdown("---")
            m1, m2, m3 = st.columns(3)
            m1.metric("Prediksi Energi Berikutnya", f"{pred_wh:.2f} Wh")
            m2.metric("Skor Fuzzy", f"{score:.2f} / 100")
            m3.metric("Status Energi", status_lbl)
            st.info(f"**Rekomendasi Sistem:** {action}")

    with tab_csv:
        st.markdown("Unggah file CSV dengan kolom: `Appliances, T3, T4, T5, T7, Press_mm_hg, Windspeed`")
        uploaded = st.file_uploader("Pilih file CSV", type=["csv"])
        if uploaded is not None:
            df_up = pd.read_csv(uploaded)
            req_cols = ["Appliances", "T3", "T4", "T5", "T7", "Press_mm_hg", "Windspeed"]
            if all(c in df_up.columns for c in req_cols):
                st.dataframe(df_up[req_cols].head(10), use_container_width=True)
                preds, scores, labels = [], [], []
                for _, r in df_up[req_cols].head(50).iterrows():
                    val_wh = float(r["Appliances"])
                    sc, lbl, _ = evaluate_energy_status(val_wh, float(r["T3"]))
                    preds.append(round(val_wh, 2))
                    scores.append(sc)
                    labels.append(lbl)
                res_df = df_up[req_cols].head(50).copy()
                res_df["Fuzzy_Score"] = scores
                res_df["Energy_Status"] = labels
                st.markdown("### Hasil Evaluasi Batch (Maks. 50 Baris Pertama)")
                st.dataframe(res_df, use_container_width=True)
            else:
                st.error(f"Kolom wajib tidak lengkap. Pastikan CSV memiliki kolom: {req_cols}")

# ==============================================================================
# 8. MODEL COMPARISON
# ==============================================================================
elif menu == "8. Model Comparison":
    st.title("🏆 Model Comparison (4 Konfigurasi Wajib)")

    st.dataframe(COMPARISON_DATA, use_container_width=True, hide_index=True)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    models = COMPARISON_DATA["Model"]
    axes[0].bar(models, COMPARISON_DATA["Test RMSE (Wh)"], color=["#1f77b4", "#2ca02c", "#ff7f0e", "#d62728"])
    axes[0].set_title("Perbandingan Test RMSE (Wh) — Lebih Kecil Lebih Baik")
    axes[0].set_ylabel("RMSE (Wh)")
    axes[0].tick_params(axis='x', rotation=15)
    axes[0].grid(axis='y', alpha=0.3)

    axes[1].bar(models, COMPARISON_DATA["Train Time (s)"], color=["#1f77b4", "#2ca02c", "#ff7f0e", "#d62728"])
    axes[1].set_title("Perbandingan Waktu Training (Detik)")
    axes[1].set_ylabel("Detik")
    axes[1].tick_params(axis='x', rotation=15)
    axes[1].grid(axis='y', alpha=0.3)

    plt.tight_layout()
    st.pyplot(fig)

    st.markdown("""
    ### Ringkasan Analisis Komparatif
    * **Baseline LSTM** meraih Test RMSE terendah (**59.32 Wh**) dan Test R² tertinggi (**0.5751**), namun membutuhkan seluruh 29 fitur.
    * **GA + LSTM** meraih Val RMSE terbaik (**57.05 Wh**) dan Test MAE terbaik (**27.28 Wh**) dengan mereduksi dimensi input hingga **75,86%** (29 → 7 fitur).
    * **GA + PSO + LSTM** mencatat waktu pelatihan tercepat (**50.02 detik**, hampir 2× lebih cepat dari Baseline), namun *learning rate* agresif hasil *proxy* 5 epoch (`0.0051`) sedikit menurunkan generalisasi pada pelatihan penuh 25 epoch.
    """)
