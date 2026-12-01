import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from fuzzy_system import build_energy_fis, evaluate_energy_status

# ==============================================================================
# KONFIGURASI HALAMAN (FULL WIDTH, TANPA SIDEBAR)
# ==============================================================================
st.set_page_config(
    page_title="Smart Home Energy Dashboard — Kelompok 5",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ==============================================================================
# CUSTOM CSS (DARK TELEMETRY DASHBOARD STYLE)
# ==============================================================================
st.markdown("""
<style>
    /* Latar belakang utama dark navy */
    .stApp {
        background-color: #0b1120;
        color: #e2e8f0;
    }
    /* Sembunyikan sidebar & tombol toggle sidebar */
    [data-testid="stSidebar"], [data-testid="collapsedControl"] {
        display: none;
    }
    /* Rapikan padding atas halaman */
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        max-width: 96%;
    }
    /* Header Banner */
    .header-card {
        background: linear-gradient(90deg, #111827 0%, #162032 100%);
        border: 1px solid #1e293b;
        border-radius: 12px;
        padding: 1.25rem 1.75rem;
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 1rem;
    }
    .header-title {
        font-size: 1.55rem;
        font-weight: 700;
        color: #38bdf8;
        margin: 0;
    }
    .header-sub {
        font-size: 0.85rem;
        color: #94a3b8;
        margin: 0.25rem 0 0 0;
    }
    .badge-live {
        background-color: rgba(16, 185, 129, 0.15);
        border: 1px solid #10b981;
        color: #34d399;
        padding: 0.35rem 0.9rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        letter-spacing: 0.5px;
        white-space: nowrap;
    }
    .badge-fallback {
        background-color: rgba(245, 158, 11, 0.15);
        border: 1px solid #f59e0b;
        color: #fbbf24;
        padding: 0.35rem 0.9rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        letter-spacing: 0.5px;
        white-space: nowrap;
    }
    /* Tombol Navigasi 1 Baris */
    div.stButton > button {
        border-radius: 8px;
        font-size: 0.8rem;
        font-weight: 600;
        padding: 0.5rem 0.35rem;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
        transition: all 0.2s ease;
    }
    div.stButton > button[kind="secondary"] {
        background-color: #111827;
        border: 1px solid #1e293b;
        color: #cbd5e1;
    }
    div.stButton > button[kind="secondary"]:hover {
        border-color: #38bdf8;
        color: #ffffff;
    }
    div.stButton > button[kind="primary"] {
        background-color: #f43f5e;
        border: 1px solid #f43f5e;
        color: #ffffff;
    }
    /* Kartu Konten */
    .dash-card {
        background-color: #111827;
        border: 1px solid #1e293b;
        border-radius: 12px;
        padding: 1.35rem 1.5rem;
        margin-bottom: 1rem;
    }
    .card-header {
        font-size: 0.85rem;
        font-weight: 700;
        color: #38bdf8;
        letter-spacing: 0.8px;
        text-transform: uppercase;
        border-bottom: 1px solid #1e293b;
        padding-bottom: 0.65rem;
        margin-bottom: 1rem;
    }
    /* Item Arsitektur dengan Garis Aksen Kiri */
    .arch-item {
        background-color: #0f172a;
        border: 1px solid #1e293b;
        border-radius: 8px;
        padding: 0.8rem 1rem;
        margin-bottom: 0.65rem;
        font-size: 0.88rem;
        color: #e2e8f0;
    }
    .border-blue { border-left: 4px solid #38bdf8; }
    .border-amber { border-left: 4px solid #f59e0b; }
    .border-green { border-left: 4px solid #10b981; }
    .border-pink { border-left: 4px solid #f43f5e; }
    /* Baris Anggota Kelompok */
    .member-row {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 0.65rem 0;
        border-bottom: 1px solid #1e293b;
        font-size: 0.9rem;
    }
    .member-row:last-child {
        border-bottom: none;
    }
    .member-nim {
        color: #38bdf8;
        font-family: monospace;
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)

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
is_live = (lstm_model is not None and scaler_X is not None and scaler_y is not None)

# ==============================================================================
# HEADER BANNER
# ==============================================================================
badge_html = (
    '<span class="badge-live">● REAL ENGINE LIVE</span>'
    if is_live else
    '<span class="badge-fallback">● FALLBACK MODE</span>'
)

st.markdown(f"""
<div class="header-card">
    <div>
        <div class="header-title">⚡ Smart Home Energy Telemetry Dashboard</div>
        <div class="header-sub">Kelompok 5 - Hybrid Intelligent Energy Forecasting System (ITK Gasal 2026/2027)</div>
    </div>
    <div>{badge_html}</div>
</div>
""", unsafe_allow_html=True)

# ==============================================================================
# NAVIGASI 1 BARIS (8 TOMBOL SEJAJAR)
# ==============================================================================
menu_items = [
    ("1. 🏠 Overview", "1. Overview"),
    ("2. 📊 Data Explorer", "2. Dataset Explorer"),
    ("3. 🧬 GA Detail", "3. GA Optimization"),
    ("4. 🐝 PSO Detail", "4. PSO Optimization"),
    ("5. 🧠 LSTM Engine", "5. Neural Network"),
    ("6. 🎛️ Fuzzy Logic", "6. Fuzzy Inference"),
    ("7. 🔮 Simulation", "7. Prediction / Simulation"),
    ("8. 📈 Model Comp...", "8. Model Comparison")
]

if "menu" not in st.session_state:
    st.session_state.menu = "1. Overview"

def pindah_halaman(halaman):
    st.session_state.menu = halaman

nav_cols = st.columns(8, gap="small")
for i, (label, target) in enumerate(menu_items):
    with nav_cols[i]:
        is_active = (st.session_state.menu == target)
        st.button(
            label,
            key=f"nav_{i}",
            on_click=pindah_halaman,
            args=(target,),
            type="primary" if is_active else "secondary",
            use_container_width=True
        )

menu = st.session_state.menu
st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)

# ==============================================================================
# 1. OVERVIEW
# ==============================================================================
if menu == "1. Overview":
    col1, col2 = st.columns([2, 1], gap="medium")

    with col1:
        st.markdown("""
        <div class="dash-card">
            <div class="card-header">📊 ARSITEKTUR HIBRIDA & ALUR INTEGRASI SYSTEM</div>
            <p style="font-size: 0.9rem; color: #cbd5e1; margin-bottom: 1rem;">
                Sistem kecerdasan buatan hibrida ini dirancang untuk mengolah dan memprediksi konsumsi energi peralatan rumah tangga
                berdasarkan dataset sensor <i>time-series</i>. Pemrosesan mengintegrasikan 4 modul utama secara otomatis:
            </p>
            <div class="arch-item border-blue">
                <b>1. GA Feature Selection:</b> Seleksi biner otomatis variabel sensor paling berpengaruh (28 kandidat → 6 fitur utama).
            </div>
            <div class="arch-item border-amber">
                <b>2. PSO Hyperparameter Tuning:</b> Auto-tuning <code>window_length</code>, <code>lstm_units</code>, <code>dropout</code>, dan <code>learning_rate</code>.
            </div>
            <div class="arch-item border-green">
                <b>3. LSTM Time-Series Engine:</b> Pelatihan model <i>deep learning</i> deret waktu untuk peramalan energi (Wh).
            </div>
            <div class="arch-item border-pink">
                <b>4. Fuzzy Logic Decision:</b> Defuzzifikasi Mamdani ke skor keputusan (0–100) & 5 rekomendasi tindakan.
            </div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="dash-card">
            <div class="card-header">👥 ANGGOTA KELOMPOK 5 (KELAS B)</div>
            <div class="member-row"><span>👤 Alvito Virgiawan</span><span class="member-nim">04231008</span></div>
            <div class="member-row"><span>👤 Joshua Jhay Palullungan</span><span class="member-nim">04231044</span></div>
            <div class="member-row"><span>👤 Dwi Pratiwi</span><span class="member-nim">04231025</span></div>
            <div class="member-row"><span>👤 Hafidz Syaifullah</span><span class="member-nim">04231037</span></div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("""
    <div class="dash-card">
        <div class="card-header">🌐 UCI MACHINE LEARNING REPOSITORY REFERENCE</div>
        <p style="font-size: 0.88rem; color: #cbd5e1; margin: 0;">
            Dataset: <b>Appliances Energy Prediction (UCI ID 374)</b> — 19.735 observasi interval 10 menit dengan protokol
            <i>Chronological Split</i> (70% Train / 15% Validation / 15% Test) dan normalisasi <code>MinMaxScaler</code>.
        </p>
    </div>
    """, unsafe_allow_html=True)

# ==============================================================================
# 2. DATASET EXPLORER
# ==============================================================================
elif menu == "2. Dataset Explorer":
    st.markdown('<div class="dash-card"><div class="card-header">📊 DATASET EXPLORER — UCI APPLIANCES ENERGY (ID 374)</div>', unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Baris", "19.735")
    c2.metric("Total Fitur Awal", "28")
    c3.metric("Interval Waktu", "10 Menit")
    c4.metric("Split Data", "70 / 15 / 15")
    st.markdown("</div>", unsafe_allow_html=True)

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
    st.markdown("""
    <div class="dash-card">
        <div class="card-header">🧬 GENETIC ALGORITHM (GA) FEATURE SELECTION</div>
        <p style="font-size: 0.9rem; color: #cbd5e1;">
            Genetic Algorithm digunakan untuk menyeleksi subset fitur paling informatif dari 28 kandidat sensor
            dan cuaca guna mengurangi kompleksitas dimensi tanpa menurunkan akurasi prediksi.
        </p>
    </div>
    """, unsafe_allow_html=True)

    ga_features = pd.DataFrame({
        "Fitur Terpilih": ["T3", "T4", "T5", "T7", "Press_mm_hg", "Windspeed"],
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
    st.markdown("""
    <div class="dash-card">
        <div class="card-header">🐝 PARTICLE SWARM OPTIMIZATION (PSO) — MULTI-SEED TUNING</div>
        <p style="font-size: 0.9rem; color: #cbd5e1;">
            Optimasi hyperparameter LSTM melalui eksperimen <i>multi-seed</i> (Seeds: 8, 25, 37, 44).
            Best Val RMSE: <b>57.70 Wh</b> | Mean: <b>57.94 Wh</b> | Std: <b>0.15 Wh</b> (Seed 8).
        </p>
    </div>
    """, unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Window Length", "11")
    c2.metric("LSTM Units", "88")
    c3.metric("Dropout", "0.203")
    c4.metric("Learning Rate", "0.0051")

    if os.path.exists("assets/pso_gbest_curve_multiseed.png"):
        st.image("assets/pso_gbest_curve_multiseed.png", caption="Kurva Konvergensi gbest PSO (Multi-Seed)", use_container_width=True)
    else:
        st.info("File `assets/pso_gbest_curve_multiseed.png` belum ditemukan. Unggah ke folder `assets/` di GitHub.")

# ==============================================================================
# 5. NEURAL NETWORK
# ==============================================================================
elif menu == "5. Neural Network":
    st.markdown("""
    <div class="dash-card">
        <div class="card-header">🧠 ARSITEKTUR LONG SHORT-TERM MEMORY (LSTM)</div>
        <p style="font-size: 0.9rem; color: #cbd5e1;">
            Model peramalan menggunakan arsitektur <b>Stacked LSTM</b> dua lapis dengan regularisasi <i>Dropout</i>
            dan <i>EarlyStopping</i> untuk menangkap pola temporal konsumsi energi rumah tangga.
        </p>
    </div>
    """, unsafe_allow_html=True)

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
    st.markdown("""
    <div class="dash-card">
        <div class="card-header">🎛️ FUZZY INFERENCE SYSTEM (MAMDANI)</div>
        <p style="font-size: 0.9rem; color: #cbd5e1;">
            Mengonversi hasil prediksi konsumsi energi (Wh) dan rata-rata suhu ruangan (°C)
            menjadi skor keputusan (0–100) serta rekomendasi aksi penghematan energi.
        </p>
    </div>
    """, unsafe_allow_html=True)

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
    if is_live:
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
            if is_live:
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
    st.markdown("""
    <div class="dash-card">
        <div class="card-header">📈 PERBANDINGAN PERFORMA 4 KONFIGURASI MODEL</div>
        <p style="font-size: 0.9rem; color: #cbd5e1;">
            Evaluasi pada data uji (<i>Test Set</i> 15% terakhir secara kronologis):
        </p>
    </div>
    """, unsafe_allow_html=True)

    comp_df = pd.DataFrame({
        "Konfigurasi Model": ["Baseline LSTM (28 Fitur)", "GA + LSTM (7 Fitur)", "PSO + LSTM (28 Fitur)", "GA + PSO + LSTM (7 Fitur)"],
        "Test RMSE (Wh)": [59.90, 59.87, 58.53, 57.70],
        "Test MAE (Wh)": [27.32, 28.16, 27.10, 26.85],
        "Test R²": [0.5669, 0.5673, 0.5865, 0.5981]
    })
    st.dataframe(comp_df, hide_index=True, use_container_width=True)
    st.bar_chart(comp_df.set_index("Konfigurasi Model")["Test RMSE (Wh)"])
