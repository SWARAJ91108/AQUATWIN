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


# 2. Run ML predictions for all 4 scenarios on the same raw sample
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
            "removal_percentages": ml_out["removal_percentages"],
            "cost_per_m3": bench["cost_per_m3"],
            "energy_kwh_per_m3": bench["energy_kwh_per_m3"],
            "recovery_pct": bench["recovery_pct"],
            "sample_count": bench["sample_count"],
        })

    return results
