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
# NAVIGASI 1 BARIS (8 TOMBOL SEJAJAR)
# ==============================================================================
menu_items = [
    ("1. 🏠 Overview", "1. Overview"),
    ("2. 📊 Dataset", "2. Dataset Explorer"),
    ("3. 🧬 GA Detail", "3. GA Optimization"),
    ("4. 🐝 PSO Detail", "4. PSO Optimization"),
    ("5. 🧠 LSTM Model", "5. Neural Network"),
    ("6. 🎛️ Fuzzy Logic", "6. Fuzzy Inference"),
    ("7. 🔮 Simulasi", "7. Prediction / Simulation"),
    ("8. 📈 Evaluasi", "8. Model Comparison")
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
st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)

# ==============================================================================
# 1. OVERVIEW (DESAIN ORISINAL: KPI STRIP + 4 KOLOM PIPELINE + TEAM STRIP)
# ==============================================================================
if menu == "1. Overview":
    # Strip 4 KPI Utama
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
            <div class="kpi-sub">GA + PSO
