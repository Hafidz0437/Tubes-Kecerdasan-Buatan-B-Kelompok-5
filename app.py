import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl


def _build_fuzzy_control():
    # Universe of Discourse
    energy = ctrl.Antecedent(np.arange(0, 501, 1), "energy")
    temp = ctrl.Antecedent(np.arange(14, 30.1, 0.1), "temp")
    score = ctrl.Consequent(np.arange(0, 101, 1), "score")

    # Membership Functions: Prediksi Konsumsi Energi (Wh)
    energy["low"] = fuzz.trapmf(energy.universe, [0, 0, 50, 100])
    energy["medium"] = fuzz.trimf(energy.universe, [70, 140, 220])
    energy["high"] = fuzz.trapmf(energy.universe, [180, 260, 500, 500])

    # Membership Functions: Rata-rata Suhu Ruangan (°C)
    temp["cool"] = fuzz.trapmf(temp.universe, [14, 14, 17, 20])
    temp["normal"] = fuzz.trimf(temp.universe, [18.5, 21.5, 24.5])
    temp["warm"] = fuzz.trapmf(temp.universe, [23, 26, 30, 30])

    # Membership Functions: Skor Keputusan Fuzzy (0-100)
    score["very_low"] = fuzz.trapmf(score.universe, [0, 0, 12, 22])
    score["low"] = fuzz.trimf(score.universe, [18, 30, 42])
    score["medium"] = fuzz.trimf(score.universe, [38, 50, 62])
    score["high"] = fuzz.trimf(score.universe, [58, 70, 82])
    score["very_high"] = fuzz.trapmf(score.universe, [78, 88, 100, 100])

    # Rule Base Mamdani (9 Aturan)
    rules = [
        ctrl.Rule(energy["low"] & temp["cool"], score["very_low"]),
        ctrl.Rule(energy["low"] & temp["normal"], score["low"]),
        ctrl.Rule(energy["low"] & temp["warm"], score["medium"]),
        ctrl.Rule(energy["medium"] & temp["cool"], score["low"]),
        ctrl.Rule(energy["medium"] & temp["normal"], score["medium"]),
        ctrl.Rule(energy["medium"] & temp["warm"], score["high"]),
        ctrl.Rule(energy["high"] & temp["cool"], score["medium"]),
        ctrl.Rule(energy["high"] & temp["normal"], score["high"]),
        ctrl.Rule(energy["high"] & temp["warm"], score["very_high"]),
    ]

    system = ctrl.ControlSystem(rules)
    return system, energy, temp, score


_SYSTEM, ENERGY_VAR, TEMP_VAR, SCORE_VAR = _build_fuzzy_control()


def evaluate_fuzzy(pred_energy_wh: float, avg_temp_c: float) -> dict:
    sim = ctrl.ControlSystemSimulation(_SYSTEM)
    sim.input["energy"] = float(np.clip(pred_energy_wh, 0, 500))
    sim.input["temp"] = float(np.clip(avg_temp_c, 14, 30))
    sim.compute()

    fuzzy_score = float(sim.output["score"])

    if fuzzy_score <= 20:
        status = "Very Low"
        recommendation = "Konsumsi sangat efisien. Pertahankan pola penggunaan saat ini."
    elif fuzzy_score <= 40:
        status = "Low"
        recommendation = "Konsumsi rendah dan stabil. Tidak perlu intervensi."
    elif fuzzy_score <= 60:
        status = "Normal"
        recommendation = "Beban operasional normal. Pertahankan pola penggunaan."
    elif fuzzy_score <= 80:
        status = "High"
        recommendation = "Konsumsi tinggi. Matikan perangkat standby dan kurangi beban pendingin/pemanas."
    else:
        status = "Very High"
        recommendation = "Beban puncak kritis! Segera lakukan load shedding pada perangkat non-esensial."

    return {
        "score": round(fuzzy_score, 2),
        "status": status,
        "recommendation": recommendation,
    }
