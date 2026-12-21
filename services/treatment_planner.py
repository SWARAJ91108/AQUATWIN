from pathlib import Path
import pandas as pd

from services.ml_service import predict_sample


ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "aquatwin_wastewater_dataset.csv"

# Four treatment scenarios compared side by side
SCENARIOS = [
    {
        "key": "primary",
        "name": "Primary Treatment",
        "category": "Primary",
        "type": "Primary Sedimentation",
        "description": "The simplest cleaning step. Heavy dirt and solid pieces sink to the bottom of a tank and are removed. Cheapest option, but the water still needs more cleaning before most reuse.",
        "best_for": "First-stage cleaning before stronger treatment"
    },
    {
        "key": "secondary",
        "name": "Secondary Treatment",
        "category": "Secondary",
        "type": "Activated Sludge Process",
        "description": "Helpful bacteria eat away the invisible waste inside the water, much like nature cleans a river. Good balance between cost and water cleanliness.",
        "best_for": "Everyday plant cleaning at moderate cost"
    },
    {
        "key": "tertiary",
        "name": "Tertiary Treatment",
        "category": "Tertiary",
        "type": "Sand-Carbon Filtration + Disinfection",
        "description": "Water passes through sand and carbon filters to catch tiny particles and odors, then gets disinfected to reduce germs. Produces much cleaner water for reuse.",
        "best_for": "Gardening, landscaping, and general non-drinking reuse"
    },
    {
        "key": "advanced",
        "name": "Advanced Treatment",
        "category": "Advanced",
        "type": "Ultrafiltration + Reverse Osmosis",
        "description": "Water is pushed through ultra-fine membranes that block almost all dirt, salts, and tiny impurities. Highest water quality, but costs more money and electricity.",
        "best_for": "High-quality industrial reuse where very clean water is needed"
    },
]

_stats_cache = None


# 1. Compute average cost, energy, and recovery directly from the dataset
def load_scenario_benchmarks():

    global _stats_cache
    if _stats_cache is not None:
        return _stats_cache

    benchmarks = {}

    if not DATA_PATH.exists():
        _stats_cache = benchmarks
        return benchmarks

    df = pd.read_csv(
        DATA_PATH,
        usecols=[
            "Treatment_Type",
            "Cost_Per_m3",
            "Energy_Per_m3",
            "Water_Recovery_Percentage",
        ],
    )

    grouped = df.groupby("Treatment_Type").agg(
        avg_cost=("Cost_Per_m3", "mean"),
        avg_energy=("Energy_Per_m3", "mean"),
        avg_recovery=("Water_Recovery_Percentage", "mean"),
        sample_count=("Treatment_Type", "count"),
    )

    for t_type, row in grouped.iterrows():
        benchmarks[t_type] = {
            "cost_per_m3": round(float(row["avg_cost"]), 2),
            "energy_kwh_per_m3": round(float(row["avg_energy"]), 3),
            "recovery_pct": round(float(row["avg_recovery"]), 1),
            "sample_count": int(row["sample_count"]),
        }

    _stats_cache = benchmarks
    return benchmarks


def _normalize_low_good(value, min_val, max_val):
    if value is None or max_val == min_val:
        return 0.5
    return max(0.0, min(1.0, (max_val - value) / (max_val - min_val)))


def _normalize_high_good(value, min_val, max_val):
    if value is None or max_val == min_val:
        return 0.5
    return max(0.0, min(1.0, (value - min_val) / (max_val - min_val)))


# 2. Score scenarios transparently and pick the best balanced recommendation
def recommend_best_scenario(scenarios):
    if not scenarios:
        return None

    bod_vals = [s["predictions"]["Treated_BOD_mg_L"] for s in scenarios]
    cod_vals = [s["predictions"]["Treated_COD_mg_L"] for s in scenarios]
    tss_vals = [s["predictions"]["Treated_TSS_mg_L"] for s in scenarios]
    costs = [s["cost_per_m3"] for s in scenarios if s["cost_per_m3"] is not None]
    energies = [s["energy_kwh_per_m3"] for s in scenarios if s["energy_kwh_per_m3"] is not None]
    recoveries = [s["recovery_pct"] for s in scenarios if s["recovery_pct"] is not None]

    # Transparent weights: 45% water quality, 20% cost, 15% energy, 20% recovery
    best = None
    best_score = -1.0

    for sc in scenarios:
        q_bod = _normalize_low_good(sc["predictions"]["Treated_BOD_mg_L"], min(bod_vals), max(bod_vals))
        q_cod = _normalize_low_good(sc["predictions"]["Treated_COD_mg_L"], min(cod_vals), max(cod_vals))
        q_tss = _normalize_low_good(sc["predictions"]["Treated_TSS_mg_L"], min(tss_vals), max(tss_vals))
        quality_score = (q_bod + q_cod + q_tss) / 3.0

        cost_score = _normalize_low_good(sc["cost_per_m3"], min(costs), max(costs)) if costs else 0.5
        energy_score = _normalize_low_good(sc["energy_kwh_per_m3"], min(energies), max(energies)) if energies else 0.5
        recovery_score = _normalize_high_good(sc["recovery_pct"], min(recoveries), max(recoveries)) if recoveries else 0.5

        total_score = round(
            (0.45 * quality_score + 0.20 * cost_score + 0.15 * energy_score + 0.20 * recovery_score) * 100,
            1,
        )
        sc["balance_score"] = total_score
        sc["is_recommended"] = False

        if total_score > best_score:
            best_score = total_score
            best = sc

    if best:
        best["is_recommended"] = True
        reasons = []
        bod_rem = best["removal_percentages"].get("BOD_Removal_Pct", 0)
        cod_rem = best["removal_percentages"].get("COD_Removal_Pct", 0)
        reasons.append(f"Strong estimated reduction in BOD (~{bod_rem}%) and COD (~{cod_rem}%).")
        if best["energy_kwh_per_m3"] is not None:
            reasons.append(f"Estimated energy usage of {best['energy_kwh_per_m3']} kWh/m³ (balanced against output quality).")
        if best["cost_per_m3"] is not None and best["recovery_pct"] is not None:
            reasons.append(
                f"Estimated cost of ₹{best['cost_per_m3']}/m³ with ~{best['recovery_pct']}% water recovery."
            )
        reasons.append("Selected using transparent weighted scoring: 45% water quality, 20% cost, 15% energy, 20% recovery.")
        best["recommendation_reasons"] = reasons

    return best


# 3. Run ML predictions for all 4 scenarios on the same raw sample
def compare_scenarios(base_input):

    benchmarks = load_scenario_benchmarks()
    results = []

    for sc in SCENARIOS:
        scenario_input = dict(base_input)
        scenario_input["Treatment_Category"] = sc["category"]
        scenario_input["Treatment_Type"] = sc["type"]

        ml_out = predict_sample(scenario_input)
        bench = benchmarks.get(sc["type"], {
            "cost_per_m3": None,
            "energy_kwh_per_m3": None,
            "recovery_pct": None,
            "sample_count": 0,
        })

        results.append({
            "key": sc["key"],
            "name": sc["name"],
            "category": sc["category"],
            "type": sc["type"],
            "description": sc["description"],
            "best_for": sc["best_for"],
            "predictions": ml_out["predictions"],
            "confidence": ml_out["confidence"],
            "removal_percentages": ml_out["removal_percentages"],
            "cost_per_m3": bench["cost_per_m3"],
            "energy_kwh_per_m3": bench["energy_kwh_per_m3"],
            "recovery_pct": bench["recovery_pct"],
            "sample_count": bench["sample_count"],
        })

    recommend_best_scenario(results)
    return results
