# ==============================================================================
# FILE: fuzzy_system.py — FUZZY INFERENCE SYSTEM (KELOMPOK 5)
# Install terlebih dahulu: pip install scikit-fuzzy
# ==============================================================================
import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl
import matplotlib.pyplot as plt

def build_energy_fis():
    # 1. Definisi Semesta Pembicaraan (Antecedents & Consequent)
    energy = ctrl.Antecedent(np.arange(0, 601, 1), 'predicted_energy')
    temp   = ctrl.Antecedent(np.arange(15, 31, 0.5), 'indoor_temp')
    status = ctrl.Consequent(np.arange(0, 101, 1), 'energy_status')

    # 2. Membership Functions — Input 1: Predicted Energy (Wh)
    energy['very_low']  = fuzz.trapmf(energy.universe, [0, 0, 30, 55])
    energy['low']       = fuzz.trimf(energy.universe, [40, 70, 105])
    energy['normal']    = fuzz.trimf(energy.universe, [85, 140, 210])
    energy['high']      = fuzz.trimf(energy.universe, [180, 280, 380])
    energy['very_high'] = fuzz.trapmf(energy.universe, [330, 420, 600, 600])

    # 3. Membership Functions — Input 2: Suhu Ruangan T3 (°C)
    temp['cool']    = fuzz.trapmf(temp.universe, [15, 15, 18, 20.5])
    temp['comfort'] = fuzz.trimf(temp.universe, [19.5, 22, 24.5])
    temp['warm']    = fuzz.trapmf(temp.universe, [23.5, 26, 30, 30])

    # 4. Membership Functions — Output: Energy Status (0 - 100)
    status['very_low']  = fuzz.trapmf(status.universe, [0, 0, 12, 25])
    status['low']       = fuzz.trimf(status.universe, [18, 32, 46])
    status['normal']    = fuzz.trimf(status.universe, [38, 52, 66])
    status['high']      = fuzz.trimf(status.universe, [58, 72, 85])
    status['very_high'] = fuzz.trapmf(status.universe, [78, 88, 100, 100])

    # 5. Rule Base (15 Aturan Lengkap — 5 Energy x 3 Temp, Konsisten & Tanpa Celah)
    rules = [
        # Energy Very Low
        ctrl.Rule(energy['very_low'] & temp['cool'],    status['very_low']),
        ctrl.Rule(energy['very_low'] & temp['comfort'], status['very_low']),
        ctrl.Rule(energy['very_low'] & temp['warm'],    status['low']),
        # Energy Low
        ctrl.Rule(energy['low'] & temp['cool'],         status['low']),
        ctrl.Rule(energy['low'] & temp['comfort'],      status['low']),
        ctrl.Rule(energy['low'] & temp['warm'],         status['normal']),
        # Energy Normal
        ctrl.Rule(energy['normal'] & temp['cool'],      status['normal']),
        ctrl.Rule(energy['normal'] & temp['comfort'],   status['normal']),
        ctrl.Rule(energy['normal'] & temp['warm'],      status['high']),
        # Energy High
        ctrl.Rule(energy['high'] & temp['cool'],        status['high']),
        ctrl.Rule(energy['high'] & temp['comfort'],     status['high']),
        ctrl.Rule(energy['high'] & temp['warm'],        status['very_high']),
        # Energy Very High
        ctrl.Rule(energy['very_high'] & temp['cool'],    status['very_high']),
        ctrl.Rule(energy['very_high'] & temp['comfort'], status['very_high']),
        ctrl.Rule(energy['very_high'] & temp['warm'],    status['very_high']),
    ]

    system = ctrl.ControlSystem(rules)
    return system, energy, temp, status

def evaluate_energy_status(pred_wh, temp_c):
    system, _, _, _ = build_energy_fis()
    sim = ctrl.ControlSystemSimulation(system)

    # Clipping agar aman terhadap skenario ekstrem (> 600 Wh atau di luar rentang suhu)
    sim.input['predicted_energy'] = float(np.clip(pred_wh, 0, 600))
    sim.input['indoor_temp']      = float(np.clip(temp_c, 15, 30))
    sim.compute()

    score = float(sim.output['energy_status'])

    if score < 22:
        label, action = "Very Low", "Konsumsi sangat hemat. Sistem dalam kondisi standby/optimal."
    elif score < 42:
        label, action = "Low", "Konsumsi rendah dan efisien. Tidak perlu tindakan khusus."
    elif score < 62:
        label, action = "Normal", "Beban operasional normal. Pertahankan pola penggunaan."
    elif score < 80:
        label, action = "High", "Beban tinggi. Periksa perangkat berdaya besar yang menyala bersamaan."
    else:
        label, action = "Very High", "Peringatan beban puncak! Segera matikan perangkat non-esensial."

    return round(score, 2), label, action

# Uji Skenario Normal & Ekstrem (Wajib untuk Validasi Konsistensi Rule di Laporan W15)
if __name__ == "__main__":
    test_cases = [
        (25.0,  20.0, "Dini hari / Standby"),
        (65.0,  22.0, "Beban Ringan"),
        (140.0, 22.5, "Beban Normal"),
        (290.0, 25.5, "Beban Tinggi + Suhu Hangat"),
        (850.0, 28.0, "Skenario Ekstrem (Lonjakan Spike > 600 Wh)")
    ]
    print("=== UJI VALIDASI & SKENARIO EKSTREM FIS ===")
    for wh, t, desc in test_cases:
        sc, lbl, act = evaluate_energy_status(wh, t)
        print(f"[{desc}] Input: {wh} Wh, {t}°C -> Skor: {sc} | Status: {lbl} | Aksi: {act}")
