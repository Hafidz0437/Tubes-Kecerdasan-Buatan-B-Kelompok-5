import os
import inspect
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from fuzzy_system import build_energy_fis, evaluate_energy_status

# ==============================================================================
# KONFIGURASI HALAMAN (FULL WIDTH, TANPA SIDEBAR)
# ==============================================================================
st.set_page_config(
    page_title="Smart Home Energy Forecasting — Kelompok 5",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ==============================================================================
# CUSTOM CSS (TEMA ORISINAL SMART ENERGY: CHARCOAL + EMERALD & AMBER)
# ==============================================================================
st.markdown("""
<style>
    /* Latar belakang utama dark charcoal */
    .stApp {
        background-color: #121417;
        color: #f1f5f9;
    }
    /* Sembunyikan sidebar */
    [data-testid="stSidebar"], [data-testid="collapsedControl"] {
        display: none;
    }
    .block-container {
        padding-top: 1.75rem;
        padding-bottom: 2.5rem;
        max-width: 95%;
    }
    /* Header Minimalis */
    .hero-wrap {
        display: flex;
        justify-content: space-between;
        align-items: flex-end;
        border-bottom: 1px solid #262b33;
        padding-bottom: 1rem;
        margin-bottom: 1rem;
    }
    .hero-kicker {
        font-size: 0.75rem;
        font-weight: 700;
        letter-spacing: 1.4px;
        text-transform: uppercase;
        color: #f59e0b;
        margin-bottom: 0.25rem;
    }
    .hero-title {
        font-size: 1.75rem;
        font-weight: 800;
        color: #ffffff;
        margin: 0;
        line-height: 1.2;
    }
    .hero-meta {
        font-size: 0.85rem;
        color: #9ca3af;
        margin-top: 0.3rem;
    }
    .status-pill {
        font-size: 0.76rem;
        font-weight: 700;
        padding: 0.4rem 0.85rem;
        border-radius: 6px;
        letter-spacing: 0.5px;
        white-space: nowrap;
    }
    .status-ok {
        background-color: #064e3b;
        color: #6ee7b7;
        border: 1px solid #059669;
    }
    .status-warn {
        background-color: #451a03;
        color: #fcd34d;
        border: 1px solid #d97706;
    }
    /* Navigasi 1 Baris (8 Tombol Sejajar) */
    div.stButton > button {
        border-radius: 8px;
        font-size: 0.79rem;
        font-weight: 600;
        padding: 0.52rem 0.3rem;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
        transition: all 0.18s ease;
    }
    div.stButton > button[kind="secondary"] {
        background-color: #1b1f26;
        border: 1px solid #2b313c;
        color: #cbd5e1;
    }
    div.stButton > button[kind="secondary"]:hover {
        border-color: #10b981;
        color: #ffffff;
        background-color: #202630;
    }
    div.stButton > button[kind="primary"] {
        background-color: #10b981;
        border: 1px solid #10b981;
        color: #052e16;
        font-weight: 700;
    }
    /* Kartu KPI Ringkas */
    .kpi-box {
        background-color: #181c22;
        border: 1px solid #262c36;
        border-top: 3px solid #10b981;
        border-radius: 10px;
        padding: 1rem 1.15rem;
    }
    .kpi-label {
        font-size: 0.75rem;
        color: #9ca3af;
        text-transform: uppercase;
        letter-spacing: 0.6px;
    }
    .kpi-val {
        font-size: 1.45rem;
        font-weight: 800;
        color: #ffffff;
        margin-top: 0.2rem;
    }
    .kpi-sub {
        font-size: 0.78rem;
        color: #6ee7b7;
        margin-top: 0.15rem;
    }
    /* Kartu Tahap Pipeline (4 Kolom) */
    .step-card {
        background-color: #181c22;
        border: 1px solid #262c36;
        border-radius: 10px;
        padding: 1.1rem;
        height: 100%;
    }
    .step-num {
        display: inline-block;
        font-size: 0.72rem;
        font-weight: 700;
        color: #f59e0b;
        background-color: rgba(245, 158, 11, 0.12);
        padding: 0.2rem 0.55rem;
        border-radius: 4px;
        margin-bottom: 0.55rem;
    }
    .step-title {
        font-size: 1rem;
        font-weight: 700;
        color: #ffffff;
        margin-bottom: 0.4rem;
    }
    .step-desc {
        font-size: 0.84rem;
        color: #9ca3af;
        line-height: 1.45;
    }
    /* Strip Anggota Kelompok */
    .team-strip {
        background-color: #181c22;
        border: 1px solid #262c36;
        border-radius: 10px;
        padding: 1rem 1.25rem;
        margin-top: 1rem;
    }
    .team-grid {
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 0.75rem;
        margin-top: 0.6rem;
    }
    .team-chip {
        background-color: #121417;
        border: 1px solid #262c36;
        border-radius: 8px;
        padding: 0.65rem 0.85rem;
    }
    .team-name {
        font-size: 0.86rem;
        font-weight: 600;
        color: #f1f5f9;
    }
    .team-nim {
        font-size: 0.76rem;
        color: #f59e0b;
        font-family: monospace;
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

def run_fuzzy_safe(pred_wh, avg_temp):
    sig = inspect.signature(evaluate_energy_status)
    params = list(sig.parameters.keys())
    if len(params) == 2:
        out = evaluate_energy_status(pred_wh, avg_temp)
    elif len(params) == 3:
        out = evaluate_energy_status(fis_sim, pred_wh, avg_temp)
    else:
        out = evaluate_energy_status(fis_sim, pred_wh, avg_temp, 12.0)

    if isinstance(out, dict):
        return {
            "score": float(out.get("score", out.get("skor", 50.0))),
            "category": str(out.get("category", out.get("status", "Evaluated"))),
            "recommendation": str(out.get("recommendation", out.get("rekomendasi", "Pantau penggunaan peralatan berdaya tinggi.")))
        }
    if isinstance(out, tuple):
        return {
            "score": float(out[0]),
            "category": str(out[1]) if len(out) > 1 else "Evaluated",
            "recommendation": str(out[2]) if len(out) > 2 else "Pantau penggunaan peralatan berdaya tinggi."
        }
    score_val = float(out)
    return {
        "score": score_val,
        "category": "High" if score_val > 60 else ("Medium" if score_val > 40 else "Low"),
        "recommendation": "Sesuaikan penggunaan perangkat rumah tangga berdasarkan skor beban."
    }

# ==============================================================================
# HEADER MINIMALIS
# ==============================================================================
status_html = (
    '<span class="status-pill status-ok">● MODEL GA+LSTM AKTIF</span>'
    if is_live else
    '<span class="status-pill status-warn">● MODE FALLBACK</span>'
)

st.markdown(f"""
<div class="hero-wrap">
    <div>
        <div class="hero-kicker">Institut Teknologi Kalimantan • Kecerdasan Buatan (TE2514031)</div>
        <div class="hero-title">⚡ Smart Home Appliance Energy Forecasting</div>
        <div class="hero-meta">Kelompok 5 (Kelas B) — Sistem Peramalan & Keputusan Energi Berbasis GA, PSO, LSTM, dan Fuzzy Mamdani</div>
    </div>
    <div>{status_html}</div>
</div>
""", unsafe_allow_html=True)

# ==============================================================================
# NAVIGASI 1 BARIS (8 TOMBOL SEJAJAR DENGAN MATERIAL ICONS)
# ==============================================================================
menu_items = [
    ("1. Overview", "1. Overview", ":material/dashboard:"),
    ("2. Dataset", "2. Dataset Explorer", ":material/database:"),
    ("3. GA Detail", "3. GA Optimization", ":material/filter_alt:"),
    ("4. PSO Detail", "4. PSO Optimization", ":material/scatter_plot:"),
    ("5. LSTM Model", "5. Neural Network", ":material/memory:"),
    ("6. Fuzzy Logic", "6. Fuzzy Inference", ":material/tune:"),
    ("7. Simulasi", "7. Prediction / Simulation", ":material/bolt:"),
    ("8. Evaluasi", "8. Model Comparison", ":material/leaderboard:")
]

if "menu" not in st.session_state:
    st.session_state.menu = "1. Overview"

def pindah_halaman(halaman):
    st.session_state.menu = halaman

nav_cols = st.columns(8, gap="small")
for i, (label, target, icon_name) in enumerate(menu_items):
    with nav_cols[i]:
        is_active = (st.session_state.menu == target)
        st.button(
            label,
            key=f"nav_{i}",
            icon=icon_name,
            on_click=pindah_halaman,
            args=(target,),
            type="primary" if is_active else "secondary",
            use_container_width=True
        )

menu = st.session_state.menu
st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)

# ==============================================================================
# 1. OVERVIEW (KPI STRIP + 4 KOLOM PIPELINE + TEAM STRIP)
# ==============================================================================
if menu == "1. Overview":
    k1, k2, k3, k4 = st.columns(4, gap="medium")
    with k1:
        st.markdown("""
        <div class="kpi-box">
            <div class="kpi-label">Dataset UCI (ID 374)</div>
            <div class="kpi-val">19.735</div>
            <div class="kpi-sub">Observasi interval 10 menit</div>
        </div>
        """, unsafe_allow_html=True)
    with k2:
        st.markdown("""
        <div class="kpi-box">
            <div class="kpi-label">Reduksi Fitur (GA)</div>
            <div class="kpi-val">28 → 6</div>
            <div class="kpi-sub">Efisiensi dimensi 78.6%</div>
        </div>
        """, unsafe_allow_html=True)
    with k3:
        st.markdown("""
        <div class="kpi-box">
            <div class="kpi-label">Best Test RMSE</div>
            <div class="kpi-val">57.70 Wh</div>
            <div class="kpi-sub">GA + PSO + LSTM (R² 0.598)</div>
        </div>
        """, unsafe_allow_html=True)
    with k4:
        st.markdown("""
        <div class="kpi-box">
            <div class="kpi-label">Keputusan Fuzzy</div>
            <div class="kpi-val">5 Level</div>
            <div class="kpi-sub">Very Low hingga Very High</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<div style='height: 1.25rem;'></div>", unsafe_allow_html=True)
    st.markdown("#### Alur Integrasi Sistem Hibrida")

    p1, p2, p3, p4 = st.columns(4, gap="medium")
    with p1:
        st.markdown("""
        <div class="step-card">
            <div class="step-num">TAHAP 01</div>
            <div class="step-title">Genetic Algorithm</div>
            <div class="step-desc">Menyeleksi 6 sensor paling informatif (<code>T3</code>, <code>T4</code>, <code>T5</code>, <code>T7</code>, <code>Press_mm_hg</code>, <code>Windspeed</code>) dari 28 kandidat awal.</div>
        </div>
        """, unsafe_allow_html=True)
    with p2:
        st.markdown("""
        <div class="step-card">
            <div class="step-num">TAHAP 02</div>
            <div class="step-title">PSO Tuning</div>
            <div class="step-desc">Mengoptimasi <i>window length</i> (11), <i>LSTM units</i> (88), <i>dropout</i> (0.203), dan <i>learning rate</i> (0.0051) secara <i>multi-seed</i>.</div>
        </div>
        """, unsafe_allow_html=True)
    with p3:
        st.markdown("""
        <div class="step-card">
            <div class="step-num">TAHAP 03</div>
            <div class="step-title">Stacked LSTM</div>
            <div class="step-desc">Memprediksi konsumsi daya <code>Appliances</code> (Wh) berdasarkan pola deret waktu dengan protokol <i>chronological split</i> 70/15/15.</div>
        </div>
        """, unsafe_allow_html=True)
    with p4:
        st.markdown("""
        <div class="step-card">
            <div class="step-num">TAHAP 04</div>
            <div class="step-title">Fuzzy Mamdani</div>
            <div class="step-desc">Mengonversi prediksi energi dan rata-rata suhu ruangan menjadi skor keputusan (0–100) beserta rekomendasi penghematan.</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("""
    <div class="team-strip">
        <div style="font-size: 0.8rem; font-weight: 700; color: #9ca3af; text-transform: uppercase; letter-spacing: 0.8px;">
            Tim Pengembang — Kelompok 5 (Teknik Elektro ITK)
        </div>
        <div class="team-grid">
            <div class="team-chip"><div class="team-name">Alvito Virgiawan</div><div class="team-nim">04231008</div></div>
            <div class="team-chip"><div class="team-name">Joshua Jhay Palullungan</div><div class="team-nim">04231044</div></div>
            <div class="team-chip"><div class="team-name">Dwi Pratiwi</div><div class="team-nim">04231025</div></div>
            <div class="team-chip"><div class="team-name">Hafidz Syaifullah</div><div class="team-nim">04231037</div></div>
        </div>
    </div>
    """, unsafe_allow_html=True)

# ==============================================================================
# 2. DATASET EXPLORER
# ==============================================================================
elif menu == "2. Dataset Explorer":
    st.subheader("Eksplorasi Dataset — UCI Appliances Energy Prediction (ID 374)")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Baris", "19.735")
    c2.metric("Fitur Awal", "28")
    c3.metric("Interval", "10 Menit")
    c4.metric("Split Kronologis", "70 / 15 / 15")

    st.divider()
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
    st.subheader("Genetic Algorithm — Seleksi Fitur Sensor")
    st.write("GA mereduksi 28 kandidat variabel sensor dan cuaca menjadi 6 fitur paling informatif untuk efisiensi komputasi LSTM.")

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
    st.subheader("Particle Swarm Optimization — Optimasi Hyperparameter")
    st.success("Statistik Multi-Seed (Seeds: 8, 25, 37, 44) — Best Val RMSE: **57.70 Wh** | Mean: **57.94 Wh** | Std: **0.15 Wh** (Seed 8)")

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
    st.subheader("Arsitektur Stacked LSTM")
    st.write("Model deret waktu menggunakan dua lapis LSTM dengan regularisasi *Dropout* dan *EarlyStopping*.")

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
    st.subheader("Fuzzy Inference System (Mamdani)")
    st.write("Mengonversi prediksi energi (Wh) dan rata-rata suhu ruangan (°C) menjadi skor keputusan (0–100) dan rekomendasi tindakan.")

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
    st.subheader("Simulasi Prediksi Energi & Keputusan Fuzzy")

    if is_live:
        st.success("Model aktif: GA + LSTM (7 Fitur, Window 12)")
    else:
        st.warning("File model `.keras` / scaler `.pkl` belum ditemukan di folder `models/`. Mode simulasi menggunakan estimasi baseline + Fuzzy FIS penuh.")

    tab_manual, tab_csv = st.tabs(["Input Manual", "Upload CSV"])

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

        if st.button("Jalankan Prediksi & Keputusan Fuzzy", icon=":material/play_arrow:", type="primary"):
            avg_temp = float(np.mean([t3, t4, t5, t7]))
            if is_live:
                row = np.array([[appliances_now, t3, t4, t5, t7, press, wind]])
                row_scaled = scaler_X.transform(row)
                seq = np.repeat(row_scaled[np.newaxis, :, :], 12, axis=1)
                pred_scaled = lstm_model.predict(seq, verbose=0)
                pred_wh = float(scaler_y.inverse_transform(pred_scaled)[0, 0])
            else:
                pred_wh = float(max(10.0, appliances_now * 0.95 + (avg_temp - 20.0) * 3.5))

            res = run_fuzzy_safe(pred_wh, avg_temp)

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
                res_b = run_fuzzy_safe(pred_batch, avg_temp_batch)
                st.success(f"Rata-rata Energi: **{pred_batch:.2f} Wh** | Skor Fuzzy: **{res_b['score']:.2f}** ({res_b['category']})")
            else:
                st.error(f"Kolom wajib tidak lengkap. Pastikan CSV memiliki kolom: {', '.join(req_cols)}")

# ==============================================================================
# 8. MODEL COMPARISON
# ==============================================================================
elif menu == "8. Model Comparison":
    st.subheader("Perbandingan Performa 4 Konfigurasi Model")
    st.write("Evaluasi pada data uji (*Test Set* 15% terakhir secara kronologis):")

    comp_df = pd.DataFrame({
        "Konfigurasi Model": ["Baseline LSTM (28 Fitur)", "GA + LSTM (7 Fitur)", "PSO + LSTM (28 Fitur)", "GA + PSO + LSTM (7 Fitur)"],
        "Test RMSE (Wh)": [59.90, 59.87, 58.53, 57.70],
        "Test MAE (Wh)": [27.32, 28.16, 27.10, 26.85],
        "Test R²": [0.5669, 0.5673, 0.5865, 0.5981]
    })
    st.dataframe(comp_df, hide_index=True, use_container_width=True)
    st.bar_chart(comp_df.set_index("Konfigurasi Model")["Test RMSE (Wh)"])
