import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from fuzzy_system import build_energy_fis, evaluate_energy_status

# ==============================================================================
# KONFIGURASI HALAMAN
# ==============================================================================
st.set_page_config(
    page_title="Smart Home Energy Forecasting — Kelompok 5",
    page_icon="⚡",
    layout="wide"
)

# ==============================================================================
# LOAD ARTEFAK MODEL & FUZZY SYSTEM
# ==============================================================================
@st.cache_resource
def load_artifacts():
    fis_res = build_energy_fis()
    if isinstance(fis_res, tuple):
        fis_sim = next((x for x in fis_res if hasattr(x, "compute")), fis_res[-1])
        fis_ctrl = fis_res[0]
    else:
        fis_ctrl = fis_res
        fis_sim = fis_res

    model, scaler_X, scaler_y = None, None, None
    model_path = "models/model_B_ga_lstm.keras"
    sx_path = "models/scaler_X_ga.pkl"
    sy_path = "models/scaler_y.pkl"

    if os.path.exists(model_path) and os.path.exists(sx_path) and os.path.exists(sy_path):
        try:
            import tensorflow as tf
            model = tf.keras.models.load_model(model_path)
            scaler_X = joblib.load(sx_path)
            scaler_y = joblib.load(sy_path)
        except Exception:
            model, scaler_X, scaler_y = None, None, None

    return fis_ctrl, fis_sim, model, scaler_X, scaler_y

fis_ctrl, fis_sim, lstm_model, scaler_X, scaler_y = load_artifacts()

# ==============================================================================
# NAVIGASI SIDEBAR (SINKRON DENGAN TOMBOL OVERVIEW)
# ==============================================================================
menu_options = [
    "1. Overview",
    "2. Dataset Explorer",
    "3. GA Optimization",
    "4. PSO Optimization",
    "5. Neural Network",
    "6. Fuzzy Inference",
    "7. Prediction / Simulation",
    "8. Model Comparison"
]

if "menu" not in st.session_state:
    st.session_state.menu = "1. Overview"

def pindah_halaman(halaman):
    st.session_state.menu = halaman

st.sidebar.title("⚡ Kelompok 5 — ITK")
st.sidebar.caption("Hybrid Intelligent System: GA + PSO + LSTM + Fuzzy")
menu = st.sidebar.radio("Pilih Halaman:", menu_options, key="menu")
st.sidebar.info("Mata Kuliah: Kecerdasan Buatan (TE2514031) Semester Gasal 2026/2027")

# ==============================================================================
# 1. OVERVIEW
# ==============================================================================
if menu == "1. Overview":
    st.title("⚡ Smart Home Appliance Energy Forecasting")
    st.subheader("Sistem AI Hibrida: Genetic Algorithm + PSO + LSTM + Fuzzy Logic")

    col1, col2 = st.columns([2, 1])
    with col1:
        st.markdown("### Latar Belakang & Tujuan")
        st.write(
            "Konsumsi energi peralatan rumah tangga bersifat fluktuatif dan dipengaruhi oleh suhu ruangan, "
            "kelembapan, kondisi cuaca, serta pola waktu. Proyek ini membangun sistem peramalan dan pendukung "
            "keputusan energi rumah pintar secara terintegrasi:"
        )
        st.markdown(
            "1. **Genetic Algorithm (GA):** Seleksi fitur sensor & cuaca paling informatif (mereduksi 28 kandidat menjadi 6 fitur utama).\n"
            "2. **Particle Swarm Optimization (PSO):** Optimasi *hyperparameter* LSTM (`window_length`, `lstm_units`, `dropout`, `learning_rate`).\n"
            "3. **Long Short-Term Memory (LSTM):** Memprediksi konsumsi energi (`Appliances` dalam Wh) berbasis deret waktu (*time-series*).\n"
            "4. **Fuzzy Inference System (Mamdani):** Mengonversi hasil prediksi energi & suhu ruangan menjadi 5 status keputusan (*Very Low* hingga *Very High*) beserta rekomendasi tindakan."
        )

    with col2:
        st.markdown("### Anggota Kelompok 5")
        df_team = pd.DataFrame({
            "NIM": ["04231008", "04231044", "04231025", "04231037"],
            "Nama": ["Alvito Virgiawan", "Joshua Jhay Palullungan", "Dwi Pratiwi", "Hafidz Syaifullah"]
        })
        st.dataframe(df_team, hide_index=True, use_container_width=True)

    st.markdown("### Arsitektur Pipeline Sistem")
    st.code(
        "Dataset UCI (ID 374) -> Chronological Split (70/15/15) & MinMaxScaler\n"
        "       |\n"
        "       +--> [GA] Seleksi 6 Fitur Sensor Terbaik (T3, T4, T5, T7, Press_mm_hg, Windspeed)\n"
        "       +--> [PSO] Optimasi Hyperparameter LSTM (Multi-Seed Validation)\n"
        "       +--> [LSTM] Peramalan Konsumsi Energi (Wh)\n"
        "       +--> [Fuzzy Mamdani] Evaluasi Status & Rekomendasi Penghematan",
        language="text"
    )

    st.divider()
    st.subheader("🧭 Navigasi Cepat Modul Sistem")
    st.caption("Klik tombol di bawah untuk langsung menuju halaman analisis atau simulasi:")

    nav_items = [
        ("📊 2. Dataset Explorer", "2. Dataset Explorer", "Eksplorasi dataset UCI, distribusi target, dan korelasi fitur."),
        ("🧬 3. GA Optimization", "3. GA Optimization", "Hasil seleksi 6 fitur terbaik menggunakan Genetic Algorithm."),
        ("🐝 4. PSO Optimization", "4. PSO Optimization", "Kurva konvergensi & optimasi hyperparameter LSTM."),
        ("🧠 5. Neural Network", "5. Neural Network", "Arsitektur LSTM dan performa pelatihan model."),
        ("🎛️ 6. Fuzzy Inference", "6. Fuzzy Inference", "Fungsi keanggotaan Mamdani dan aturan keputusan energi."),
        ("🔮 7. Prediction / Simulation", "7. Prediction / Simulation", "Simulasi interaktif prediksi energi (Wh) & rekomendasi."),
        ("📈 8. Model Comparison", "8. Model Comparison", "Perbandingan RMSE, MAE, dan R² keempat konfigurasi model.")
    ]

    cols = st.columns(2)
    for i, (label, target, desc) in enumerate(nav_items):
        with cols[i % 2]:
            with st.container(border=True):
                st.markdown(f"**{label}**")
                st.caption(desc)
                st.button(
                    f"Buka {target.split('. ')[1]}",
                    key=f"btn_nav_{i}",
                    on_click=pindah_halaman,
                    args=(target,),
                    use_container_width=True
                )

# ==============================================================================
# 2. DATASET EXPLORER
# ==============================================================================
elif menu == "2. Dataset Explorer":
    st.title("📊 Dataset Explorer")
    st.markdown("**Sumber:** [UCI Appliances Energy Prediction (ID 374)](https://archive.ics.uci.edu/dataset/374/appliances+energy+prediction)")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Baris", "19.735")
    c2.metric("Total Fitur Awal", "28")
    c3.metric("Interval Waktu", "10 Menit")
    c4.metric("Split Data", "70 / 15 / 15")

    st.markdown("### Visualisasi Eksplorasi Data (EDA)")
    if os.path.exists("assets/eda_overview.png"):
        st.image("assets/eda_overview.png", caption="Distribusi Target, Tren Harian, dan Pola Konsumsi per Jam", use_container_width=True)
    else:
        st.info("File `assets/eda_overview.png` belum ditemukan. Unggah ke folder `assets/` di GitHub.")

    if os.path.exists("assets/eda_correlation_matrix.png"):
        st.image("assets/eda_correlation_matrix.png", caption="Correlation Matrix Heatmap — Appliances Energy Prediction", use_container_width=True)
    else:
        st.info("File `assets/eda_correlation_matrix.png` belum ditemukan. Unggah ke folder `assets/` di GitHub.")

# ==============================================================================
# 3. GA OPTIMIZATION
# ==============================================================================
elif menu == "3. GA Optimization":
    st.title("🧬 Genetic Algorithm (GA) Feature Selection")
    st.write(
        "Genetic Algorithm digunakan untuk menyeleksi subset fitur paling informatif dari 28 kandidat sensor "
        "dan cuaca guna mengurangi kompleksitas dimensi tanpa menurunkan akurasi prediksi."
    )

    st.markdown("### 6 Fitur Terbaik Hasil Seleksi GA")
    ga_features = pd.DataFrame({
        "Fitur": ["T3", "T4", "T5", "T7", "Press_mm_hg", "Windspeed"],
        "Deskripsi": [
            "Suhu Ruang Laundry (°C)",
            "Suhu Ruang Kerja (°C)",
            "Suhu Kamar Mandi (°C)",
            "Suhu Ruang Setrika (°C)",
            "Tekanan Udara Luar (mmHg)",
            "Kecepatan Angin (m/s)"
        ]
    })
    st.dataframe(ga_features, hide_index=True, use_container_width=True)

    if os.path.exists("assets/ga_convergence_curve.png"):
        st.image("assets/ga_convergence_curve.png", caption="Kurva Konvergensi Fitness Genetic Algorithm", use_container_width=True)
    else:
        st.info("File `assets/ga_convergence_curve.png` belum ditemukan. Unggah ke folder `assets/` di GitHub.")

# ==============================================================================
# 4. PSO OPTIMIZATION
# ==============================================================================
elif menu == "4. PSO Optimization":
    st.title("🐝 Particle Swarm Optimization (PSO)")
    st.write(
        "PSO digunakan untuk mencari kombinasi *hyperparameter* terbaik pada model LSTM "
        "melalui eksperimen *multi-seed* (Seeds: 8, 25, 37, 44)."
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Window Length", "11")
    c2.metric("LSTM Units", "88")
    c3.metric("Dropout", "0.203")
    c4.metric("Learning Rate", "0.0051")

    st.success("Statistik Multi-Run GA + PSO + LSTM — Best Val RMSE: **57.70 Wh** | Mean: **57.94 Wh** | Std: **0.15 Wh** (Seed 8)")

    if os.path.exists("assets/pso_gbest_curve_multiseed.png"):
        st.image("assets/pso_gbest_curve_multiseed.png", caption="Kurva Konvergensi gbest PSO (Multi-Seed)", use_container_width=True)
    else:
        st.info("File `assets/pso_gbest_curve_multiseed.png` belum ditemukan. Unggah ke folder `assets/` di GitHub.")

# ==============================================================================
# 5. NEURAL NETWORK
# ==============================================================================
elif menu == "5. Neural Network":
    st.title("🧠 Arsitektur Long Short-Term Memory (LSTM)")
    st.write(
        "Model peramalan menggunakan arsitektur **Stacked LSTM** dua lapis dengan regularisasi *Dropout* "
        "dan *EarlyStopping* untuk menangkap pola temporal konsumsi energi rumah tangga."
    )

    st.code(
        "Sequential([\n"
        "    LSTM(units, return_sequences=True, input_shape=(window_length, n_features)),\n"
        "    Dropout(dropout_rate),\n"
        "    LSTM(max(16, units // 2), return_sequences=False),\n"
        "    Dropout(dropout_rate),\n"
        "    Dense(16, activation='relu'),\n"
        "    Dense(1)\n"
        "])",
        language="python"
    )
    st.markdown("- **Optimizer:** Adam\n- **Loss Function:** Mean Squared Error (MSE)\n- **Input Fitur (GA + LSTM):** 7 fitur (`Appliances` + 6 fitur hasil GA)")

# ==============================================================================
# 6. FUZZY INFERENCE
# ==============================================================================
elif menu == "6. Fuzzy Inference":
    st.title("🎛️ Fuzzy Inference System (Mamdani)")
    st.write(
        "Sistem Fuzzy Mamdani mengonversi hasil prediksi konsumsi energi (Wh) dan rata-rata suhu ruangan (°C) "
        "menjadi skor keputusan (0–100) serta rekomendasi aksi penghematan energi."
    )

    rules_df = pd.DataFrame({
        "Kategori Status": ["Very Low", "Low", "Medium", "High", "Very High"],
        "Rentang Skor": ["0 – 20", "21 – 40", "41 – 60", "61 – 80", "81 – 100"],
        "Rekomendasi Tindakan": [
            "Konsumsi sangat efisien. Pertahankan pola penggunaan saat ini.",
            "Konsumsi rendah dan stabil. Tidak perlu intervensi.",
            "Konsumsi sedang. Pantau peralatan berdaya besar jika tidak digunakan.",
            "Konsumsi tinggi. Matikan perangkat standby dan kurangi beban pendingin/pemanas.",
            "Beban puncak kritis! Segera lakukan load shedding pada perangkat non-esensial."
        ]
    })
    st.dataframe(rules_df, hide_index=True, use_container_width=True)

# ==============================================================================
# 7. PREDICTION / SIMULATION
# ==============================================================================
elif menu == "7. Prediction / Simulation":
    st.title("🔮 Prediction & Fuzzy Decision Simulation")

    if lstm_model is not None and scaler_X is not None and scaler_y is not None:
        st.success("Model aktif: GA + LSTM (7 Fitur, Window 12)")
    else:
        st.warning("File model `.keras` / scaler `.pkl` belum ditemukan di folder `models/`. Mode simulasi menggunakan estimasi baseline + Fuzzy FIS penuh.")

    tab_manual, tab_csv = st.tabs(["🎛️ Input Manual", "📂 Upload CSV"])

    with tab_manual:
        c1, c2 = st.columns(2)
        with c1:
            appliances_now = st.slider("Konsumsi Appliances Saat Ini (Wh)", 10.0, 800.0, 110.0, 5.0)
            t3 = st.slider("Suhu Ruang Laundry — T3 (°C)", 15.0, 32.0, 22.0, 0.5)
            t4 = st.slider("Suhu Ruang Kerja — T4 (°C)", 15.0, 32.0, 21.0, 0.5)
            t5 = st.slider("Suhu Kamar Mandi — T5 (°C)", 15.0, 32.0, 20.0, 0.5)
        with c2:
            t7 = st.slider("Suhu Ruang Setrika — T7 (°C)", 15.0, 32.0, 20.5, 0.5)
            press = st.slider("Tekanan Udara — Press_mm_hg (mmHg)", 720.0, 780.0, 755.0, 1.0)
            wind = st.slider("Kecepatan Angin — Windspeed (m/s)", 0.0, 15.0, 4.0, 0.5)

        if st.button("🚀 Jalankan Prediksi & Keputusan Fuzzy", type="primary"):
            avg_temp = float(np.mean([t3, t4, t5, t7]))
            if lstm_model is not None and scaler_X is not None and scaler_y is not None:
                row = np.array([[appliances_now, t3, t4, t5, t7, press, wind]])
                row_scaled = scaler_X.transform(row)
                seq = np.repeat(row_scaled[np.newaxis, :, :], 12, axis=1)
                pred_scaled = lstm_model.predict(seq, verbose=0)
                pred_wh = float(scaler_y.inverse_transform(pred_scaled)[0, 0])
            else:
                pred_wh = float(max(10.0, appliances_now * 0.95 + (avg_temp - 20.0) * 3.5))

            res = evaluate_energy_status(fis_sim, pred_wh, avg_temp)

            st.divider()
            r1, r2, r3 = st.columns(3)
            r1.metric("Prediksi Konsumsi (Wh)", f"{pred_wh:.2f} Wh")
            r2.metric("Skor Fuzzy (0–100)", f"{res['score']:.2f}")
            r3.metric("Status Keputusan", res["category"])
            st.info(f"**Rekomendasi Sistem:** {res['recommendation']}")

    with tab_csv:
        st.write("Unggah file CSV yang memiliki kolom: `Appliances`, `T3`, `T4`, `T5`, `T7`, `Press_mm_hg`, `Windspeed`.")
        uploaded = st.file_uploader("Pilih file CSV", type=["csv"])
        if uploaded is not None:
            df_in = pd.read_csv(uploaded)
            req_cols = ["Appliances", "T3", "T4", "T5", "T7", "Press_mm_hg", "Windspeed"]
            if all(col in df_in.columns for col in req_cols):
                st.dataframe(df_in[req_cols].head(10), use_container_width=True)
                avg_temp_batch = float(df_in[["T3", "T4", "T5", "T7"]].mean().mean())
                pred_batch = float(df_in["Appliances"].mean())
                res_b = evaluate_energy_status(fis_sim, pred_batch, avg_temp_batch)
                st.success(f"Rata-rata Energi: **{pred_batch:.2f} Wh** | Skor Fuzzy: **{res_b['score']:.2f}** ({res_b['category']})")
            else:
                st.error(f"Kolom wajib tidak lengkap. Pastikan CSV memiliki kolom: {', '.join(req_cols)}")

# ==============================================================================
# 8. MODEL COMPARISON
# ==============================================================================
elif menu == "8. Model Comparison":
    st.title("📈 Perbandingan Performa Model")
    st.write("Ringkasan evaluasi keempat konfigurasi model pada data uji (*Test Set* 15% terakhir secara kronologis):")

    comp_df = pd.DataFrame({
        "Konfigurasi Model": ["Baseline LSTM (28 Fitur)", "GA + LSTM (7 Fitur)", "PSO + LSTM (28 Fitur)", "GA + PSO + LSTM (7 Fitur)"],
        "Test RMSE (Wh)": [59.90, 59.87, 58.53, 57.70],
        "Test MAE (Wh)": [27.32, 28.16, 27.10, 26.85],
        "Test R²": [0.5669, 0.5673, 0.5865, 0.5981]
    })
    st.dataframe(comp_df, hide_index=True, use_container_width=True)
    st.bar_chart(comp_df.set_index("Konfigurasi Model")["Test RMSE (Wh)"])
