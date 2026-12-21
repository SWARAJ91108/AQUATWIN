"""AquaTwin Context-Aware Chatbot Service.

Answers all 50 questions across 5 categories using clear, student-friendly
explanations combined with the user's REAL MySQL sample data, ML predictions,
treatment scenario comparisons, and measured post-treatment reuse checks.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from services.ml_service import predict_sample
from services.rag_service import retrieve as rag_retrieve
from services.reuse_rules import evaluate_reuse
from services.treatment_planner import compare_scenarios

# Illustrative normal influent / warning checks for raw sample analysis
RAW_LIMITS = {
    "pH": (6.5, 8.5, "pH"),
    "BOD": (0.0, 300.0, "mg/L"),
    "COD": (0.0, 600.0, "mg/L"),
    "TSS": (0.0, 300.0, "mg/L"),
    "TDS": (0.0, 2100.0, "mg/L"),
    "NH3N": (0.0, 50.0, "mg/L"),
}

# All 50 suggested questions grouped by category for the UI
QUESTION_CATALOG = {
    "1. Water Quality Understanding": [
        "What does pH indicate about my wastewater?",
        "Why is the pH level of my sample too high?",
        "Why is the pH level of my sample too low?",
        "What is BOD, and why is it important?",
        "What is COD, and what does a high COD value indicate?",
        "What is the difference between BOD and COD?",
        "What does TSS tell us about wastewater quality?",
        "What is TDS, and how does it affect water reuse?",
        "What does NH3-N indicate in wastewater?",
        "What are the ideal BOD and COD levels for treated wastewater?",
    ],
    "2. Sample Analysis": [
        "Is my wastewater sample within the normal quality range?",
        "Which parameters in my sample are outside the recommended limits?",
        "Why is my COD value unusually high?",
        "Why is my BOD value higher than expected?",
        "Which parameter is causing the biggest water quality problem?",
        "What does my sample's BOD-to-COD ratio indicate?",
        "Is my sample suitable for biological treatment?",
        "Are there any unusual patterns in my sample measurements?",
        "Compare my current sample with my previous sample.",
        "Give me a summary of my wastewater sample in simple language.",
    ],
    "3. Treatment Recommendations": [
        "Which treatment method is best for my wastewater sample?",
        "Should I choose primary, secondary or tertiary treatment?",
        "Why is secondary treatment recommended for my sample?",
        "How does the activated sludge process work?",
        "What happens during primary sedimentation?",
        "When should I consider tertiary treatment?",
        "Is reverse osmosis necessary for my wastewater?",
        "Which treatment method can reduce BOD most effectively?",
        "How can I reduce high COD levels?",
        "What treatment process would you recommend for high TSS?",
    ],
    "4. Treatment Scenario Comparison": [
        "Compare all four treatment scenarios for my sample.",
        "Which treatment scenario has the lowest estimated cost?",
        "Which treatment scenario consumes the least energy?",
        "Which treatment scenario provides the highest water recovery?",
        "Why is advanced treatment more expensive?",
        "Is the most expensive treatment always the best option?",
        "Which treatment scenario provides the best balance between cost and water quality?",
        "What happens if I increase treatment duration?",
        "How can I reduce treatment energy consumption?",
        "Explain the predicted treatment results for my selected scenario.",
    ],
    "5. Treated Water & Reuse Assessment": [
        "Does my treated wastewater meet the selected reuse requirements?",
        "Why did my sample fail the reuse assessment?",
        "Which parameters are still missing from my post-treatment readings?",
        "Can this treated water be used for gardening?",
        "Is this water suitable for agricultural irrigation?",
        "Can this water be reused for industrial purposes?",
        "Which parameters need further treatment before reuse?",
        "Compare my raw wastewater and treated wastewater quality.",
        "How much water can potentially be recovered from this treatment process?",
        "Generate a simple summary of my sample's treatment and reuse assessment.",
    ],
}


def _fmt(val: Any, unit: str = "") -> str:
    if val is None:
        return "not recorded"
    return f"{round(float(val), 2)}{(' ' + unit) if unit else ''}"


def _build_ml_input(raw_map: Dict[str, float]) -> Dict[str, Any]:
    return {
        "pH": raw_map.get("pH"),
        "COD_mg_L": raw_map.get("COD"),
        "BOD_mg_L": raw_map.get("BOD"),
        "TSS_mg_L": raw_map.get("TSS"),
        "TDS_mg_L": raw_map.get("TDS"),
        "Ammonia_Nitrogen_mg_L": raw_map.get("NH3N"),
        "Turbidity_NTU": raw_map.get("Turbidity"),
        "Dissolved_Oxygen_mg_L": raw_map.get("DO"),
        "Temperature_C": raw_map.get("Temperature"),
        "Electrical_Conductivity_uS_cm": raw_map.get("EC"),
        "Wastewater_Source": "Municipal",
        "Industry_Category": "Sewage Network",
        "Treatment_Category": "Secondary",
        "Treatment_Type": "Activated Sludge Process",
    }


def _outside_raw_params(raw_map: Dict[str, float]) -> List[str]:
    issues = []
    for key, (lo, hi, unit) in RAW_LIMITS.items():
        if key in raw_map and raw_map[key] is not None:
            v = float(raw_map[key])
            if v < lo or v > hi:
                direction = "too low" if v < lo else "too high"
                issues.append(f"{key} is {_fmt(v, unit)} ({direction}; typical range {lo}–{hi} {unit})")
    return issues


def _bod_cod_ratio(raw_map: Dict[str, float]) -> Optional[float]:
    bod = raw_map.get("BOD")
    cod = raw_map.get("COD")
    if bod is not None and cod is not None and float(cod) > 0:
        return round(float(bod) / float(cod), 2)
    return None


def answer_question(
    question: str,
    sample_ctx: Optional[Dict[str, Any]] = None,
    prev_sample_ctx: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Return a context-aware answer dictionary for any of the 50 AquaTwin questions."""
    q = (question or "").strip().lower().replace("₃", "3").replace("₅", "5")
    sample_ctx = sample_ctx or {}
    prev_sample_ctx = prev_sample_ctx or {}

    code = sample_ctx.get("sample_code")
    raw_map: Dict[str, float] = sample_ctx.get("raw_map", {})
    post_map: Dict[str, Optional[float]] = sample_ctx.get("post_map", {})
    flow_m3 = sample_ctx.get("flow_volume_m3")
    selected_scenario = sample_ctx.get("selected_scenario")

    def need_sample_msg() -> str:
        return (
            "No sample is selected yet. Create a sample and enter water quality readings "
            "first so I can give you answers based on your actual data!"
        )

    def get_ml() -> Optional[Dict[str, Any]]:
        if not raw_map:
            return None
        try:
            return predict_sample(_build_ml_input(raw_map))
        except Exception:
            return None

    def get_scenarios() -> List[Dict[str, Any]]:
        if not raw_map:
            return []
        try:
            return compare_scenarios(_build_ml_input(raw_map))
        except Exception:
            return []

    def get_reuse() -> List[Dict[str, Any]]:
        if not post_map:
            return []
        return evaluate_reuse(post_map)

    # ------------------------------------------------------------------
    # Category 1: Water Quality Understanding (Q1–Q10)
    # ------------------------------------------------------------------
    if "difference between bod and cod" in q or ("bod" in q and "cod" in q and "difference" in q):
        return _reply(
            "Water Quality Understanding",
            "**BOD (Biochemical Oxygen Demand)** measures oxygen needed by *bacteria* to break down "
            "biodegradable organic waste (usually over 5 days).\n\n"
            "**COD (Chemical Oxygen Demand)** measures oxygen needed to *chemically* break down "
            "both biodegradable and non-biodegradable substances.\n\n"
            "Because COD counts everything, **COD is almost always higher than BOD**.",
            code,
        )

    if "ideal bod" in q or ("ideal" in q and "cod" in q and "treated" in q):
        return _reply(
            "Water Quality Understanding",
            "Illustrative treated wastewater targets for non-potable reuse typically aim for:\n"
            "- **BOD:** ≤ 10–30 mg/L (stricter for toilet flushing, higher allowance for some landscaping/cooling)\n"
            "- **COD:** ≤ 50–100 mg/L\n"
            "- **TSS:** ≤ 10–30 mg/L\n"
            "- **pH:** 6.5–8.5\n\n"
            "Always confirm the exact legal standard for your location and reuse purpose.",
            code,
        )

    if "ph" in q and "too high" in q:
        ph_val = raw_map.get("pH")
        prefix = f"Your sample ({code}) has pH **{_fmt(ph_val)}**. " if ph_val is not None else ""
        return _reply(
            "Water Quality Understanding",
            prefix
            + "High pH (alkaline, > 8.5) can come from detergents, caustic cleaning agents, textile dyes, "
            "lime dosing, or chemical industrial discharges. High pH can hurt treatment bacteria and "
            "reduce disinfection efficiency — neutralization (acid dosing) is often reviewed.",
            code,
        )

    if "ph" in q and "too low" in q:
        ph_val = raw_map.get("pH")
        prefix = f"Your sample ({code}) has pH **{_fmt(ph_val)}**. " if ph_val is not None else ""
        return _reply(
            "Water Quality Understanding",
            prefix
            + "Low pH (acidic, < 6.5) is commonly caused by acidic industrial effluent, dairy/food "
            "fermentation, or nitrification processes. Low pH can corrode pipes and slow down biological "
            "treatment — alkaline adjustment (like lime/caustic soda) is typically evaluated.",
            code,
        )

    if "what does ph" in q or ("ph" in q and "indicate" in q):
        ph_val = raw_map.get("pH")
        extra = f"\n\nYour current sample ({code}) has pH **{_fmt(ph_val)}**." if ph_val is not None else ""
        return _reply(
            "Water Quality Understanding",
            "**pH** shows how acidic (below 7), neutral (7), or alkaline (above 7) your wastewater is. "
            "Most biological treatment bacteria work best around **pH 6.5–8.5**." + extra,
            code,
        )

    if "what is bod" in q or ("bod" in q and "important" in q):
        bod = raw_map.get("BOD")
        extra = f"\n\nYour current sample ({code}) has BOD **{_fmt(bod, 'mg/L')}**." if bod is not None else ""
        return _reply(
            "Water Quality Understanding",
            "**BOD (Biochemical Oxygen Demand)** measures how much oxygen tiny microorganisms need to "
            "eat biodegradable waste in water. High BOD means strong organic pollution — if discharged "
            "untreated, it steals oxygen from rivers and harms fish." + extra,
            code,
        )

    if "what is cod" in q or ("high cod" in q and "indicate" in q):
        cod = raw_map.get("COD")
        extra = f"\n\nYour current sample ({code}) has COD **{_fmt(cod, 'mg/L')}**." if cod is not None else ""
        return _reply(
            "Water Quality Understanding",
            "**COD (Chemical Oxygen Demand)** measures the total amount of organic and chemically "
            "oxidizable pollution in water. A **high COD** usually means heavy organic load, oils, "
            "chemicals, dyes, or industrial waste that may need stronger treatment." + extra,
            code,
        )

    if "what does tss" in q or ("tss" in q and "tell" in q):
        tss = raw_map.get("TSS")
        extra = f"\n\nYour current sample ({code}) has TSS **{_fmt(tss, 'mg/L')}**." if tss is not None else ""
        return _reply(
            "Water Quality Understanding",
            "**TSS (Total Suspended Solids)** measures visible floating or suspended dirt, silt, and "
            "organic particles in water. High TSS makes water cloudy, clogs filters/pipes, and reduces "
            "disinfection effectiveness." + extra,
            code,
        )

    if "what is tds" in q or ("tds" in q and "reuse" in q):
        tds = raw_map.get("TDS")
        extra = f"\n\nYour current sample ({code}) has TDS **{_fmt(tds, 'mg/L')}**." if tds is not None else ""
        return _reply(
            "Water Quality Understanding",
            "**TDS (Total Dissolved Solids)** measures dissolved salts and minerals in water. High TDS "
            "can damage soil/plants during irrigation, cause scaling in cooling towers, and usually "
            "needs **Reverse Osmosis (RO)** to reduce significantly." + extra,
            code,
        )

    if "nh3" in q or "ammonia" in q:
        nh3 = raw_map.get("NH3N")
        extra = f"\n\nYour current sample ({code}) has NH₃-N **{_fmt(nh3, 'mg/L')}**." if nh3 is not None else ""
        return _reply(
            "Water Quality Understanding",
            "**NH₃-N (Ammoniacal Nitrogen)** indicates nitrogen pollution from sewage, urine, food waste, "
            "or fertilizers. High ammonia can be toxic to aquatic life and creates odor — biological "
            "nitrification/denitrification helps lower it." + extra,
            code,
        )

    # ------------------------------------------------------------------
    # Category 5: Treated Water & Reuse Assessment (Q41–Q50)
    # ------------------------------------------------------------------
    if "missing" in q and ("post" in q or "reading" in q or "parameter" in q):
        if not code:
            return _reply("Reuse Assessment", need_sample_msg())
        expected = ["pH", "BOD", "COD", "TSS", "TDS", "NH3N"]
        missing = [p for p in expected if post_map.get(p) is None]
        if not post_map:
            return _reply(
                "Reuse Assessment",
                f"No post-treatment laboratory readings have been entered yet for **{code}**. "
                f"Missing parameters: **{', '.join(expected)}**.",
                code,
            )
        if not missing:
            return _reply("Reuse Assessment", f"All 6 core post-treatment parameters are entered for **{code}**!", code)
        return _reply(
            "Reuse Assessment",
            f"Still missing from post-treatment readings for **{code}**: **{', '.join(missing)}**.\n\n"
            "AquaTwin marks reuse checks as **Incomplete** whenever a required lab reading is missing.",
            code,
        )

    if "fail" in q and "reuse" in q:
        if not post_map:
            return _reply("Reuse Assessment", f"No post-treatment readings recorded yet for **{code or 'this sample'}**.", code)
        assessments = get_reuse()
        failed_details = []
        for a in assessments:
            bad = [f"{c['parameter']} ({c['measured']} {c['unit']} vs {c['rule']})" for c in a["checks"] if c["status"] == "fail"]
            if bad:
                failed_details.append(f"- **{a['name']}:** " + ", ".join(bad))
        if not failed_details:
            return _reply(
                "Reuse Assessment",
                f"No measured parameter failed in **{code}** (check if any parameters are marked **Missing / Incomplete**).",
                code,
            )
        return _reply("Reuse Assessment", "Failed criteria from your **measured post-treatment readings**:\n" + "\n".join(failed_details), code)

    if any(word in q for word in ["gardening", "agricultural", "irrigation", "industrial purpose", "toilet flushing", "landscaping"]):
        if not post_map:
            return _reply(
                "Reuse Assessment",
                "I can't confirm reuse suitability yet because **actual post-treatment lab readings** "
                "haven't been entered. Never rely only on ML predictions before reusing water.",
                code,
            )
        assessments = get_reuse()
        target_key = None
        if "gardening" in q:
            target_key = "gardening"
        elif "agricultur" in q or "irrigation" in q:
            target_key = "agricultural_irrigation"
        elif "industrial" in q or "cooling" in q:
            target_key = "industrial_cooling"
        elif "toilet" in q or "flushing" in q:
            target_key = "toilet_flushing"
        elif "landscaping" in q:
            target_key = "landscaping"

        chosen = next((a for a in assessments if a["key"] == target_key), assessments[0])
        lines = [f"**{chosen['name']}:** {chosen['status_label']}"]
        for c in chosen["checks"]:
            val_txt = f"{c['measured']} {c['unit']}" if c["measured"] is not None else "Missing"
            lines.append(f"- {c['parameter']}: {val_txt} (limit: {c['rule']}) → **{c['status'].upper()}**")
        lines.append("\n*Based on actual measured post-treatment readings only (not a legal safety certification).*")
        return _reply("Reuse Assessment", "\n".join(lines), code)

    if "need further treatment" in q:
        if not post_map:
            return _reply("Reuse Assessment", "Enter post-treatment lab readings first so I can pinpoint which parameters need further polishing.", code)
        assessments = get_reuse()
        bad_params = sorted({c["parameter"] for a in assessments for c in a["checks"] if c["status"] == "fail"})
        if not bad_params:
            return _reply("Reuse Assessment", "No measured post-treatment parameters exceeded the configured limits (verify any missing tests).", code)
        return _reply("Reuse Assessment", f"Parameters exceeding one or more reuse limits and needing further treatment: **{', '.join(bad_params)}**.", code)

    if "compare" in q and "raw" in q and "treated" in q:
        if not raw_map:
            return _reply("Reuse Assessment", need_sample_msg())
        lines = [f"**Raw vs. Post-Treatment Comparison ({code}):**"]
        for p in ["pH", "BOD", "COD", "TSS", "TDS", "NH3N"]:
            r_val = raw_map.get(p)
            t_val = post_map.get(p)
            if r_val is None and t_val is None:
                continue
            unit = "pH" if p == "pH" else "mg/L"
            lines.append(f"- **{p}:** Raw `{_fmt(r_val, unit)}` → Treated `{_fmt(t_val, unit)}`")
        if not post_map:
            lines.append("\n*(Post-treatment lab readings have not been entered yet.)*")
        return _reply("Reuse Assessment", "\n".join(lines), code)

    if "how much water can potentially be recovered" in q or "water can be recovered" in q:
        if selected_scenario and selected_scenario.get("recovery_pct") is not None:
            pct = float(selected_scenario["recovery_pct"])
            vol_txt = (
                f" (~**{round(float(flow_m3) * pct / 100, 2)} m³** from {flow_m3} m³ input)"
                if flow_m3
                else " (add flow volume on the sample to calculate exact m³)"
            )
            return _reply(
                "Reuse Assessment",
                f"For your selected scenario (**{selected_scenario['name']}**), estimated water recovery is **{pct}%**{vol_txt}.",
                code,
            )
        scenarios = get_scenarios()
        if scenarios:
            rec = next((s for s in scenarios if s.get("is_recommended")), scenarios[0])
            return _reply(
                "Reuse Assessment",
                f"Estimated recovery ranges from **{min(s['recovery_pct'] for s in scenarios if s['recovery_pct'] is not None)}%** to "
                f"**{max(s['recovery_pct'] for s in scenarios if s['recovery_pct'] is not None)}%** across scenarios. "
                f"The recommended **{rec['name']}** averages **~{rec['recovery_pct']}%** recovery.",
                code,
            )
        return _reply("Reuse Assessment", need_sample_msg())

    if "summary" in q and ("reuse" in q or "treatment" in q):
        if not raw_map:
            return _reply("Reuse Assessment", need_sample_msg())
        parts = [f"**Simple Treatment & Reuse Summary ({code}):**"]
        ml = get_ml()
        if ml:
            parts.append(
                f"- **Predicted Treated Output:** BOD `{ml['predictions']['Treated_BOD_mg_L']}`, "
                f"COD `{ml['predictions']['Treated_COD_mg_L']}`, TSS `{ml['predictions']['Treated_TSS_mg_L']}` mg/L."
            )
        if selected_scenario:
            parts.append(
                f"- **Selected Scenario:** {selected_scenario['name']} "
                f"(~₹{selected_scenario.get('cost_per_m3')}/m³, {selected_scenario.get('energy_kwh_per_m3')} kWh/m³, "
                f"~{selected_scenario.get('recovery_pct')}% recovery)."
            )
        if post_map:
            assessments = get_reuse()
            passed = [a["name"] for a in assessments if a["status"] == "meets_configured_criteria"]
            parts.append(
                "- **Measured Reuse Matches:** " + (", ".join(passed) if passed else "None fully passed yet (check fails/missing).")
            )
        else:
            parts.append("- **Post-Treatment Lab Check:** Pending — enter measured outlet readings to confirm reuse.")
        return _reply("Reuse Assessment", "\n".join(parts), code)

    if "meet the selected reuse" in q or ("treated wastewater" in q and "meet" in q):
        if not post_map:
            return _reply("Reuse Assessment", "Not yet — please enter **measured post-treatment lab readings** first.", code)
        assessments = get_reuse()
        lines = [f"**Measured Reuse Status for {code}:**"]
        for a in assessments:
            lines.append(f"- **{a['name']}:** {a['status_label']}")
        return _reply("Reuse Assessment", "\n".join(lines), code)

    # ------------------------------------------------------------------
    # Category 4: Treatment Scenario Comparison (Q31–Q40)
    # ------------------------------------------------------------------
    if "compare all four" in q or ("compare" in q and "scenario" in q):
        scenarios = get_scenarios()
        if not scenarios:
            return _reply("Treatment Scenario Comparison", need_sample_msg())
        lines = [f"**4-Scenario Comparison for {code}:**"]
        for s in scenarios:
            star = " ⭐ Recommended" if s.get("is_recommended") else ""
            lines.append(
                f"- **{s['name']}{star}** — BOD `{s['predictions']['Treated_BOD_mg_L']}`, "
                f"COD `{s['predictions']['Treated_COD_mg_L']}`, TSS `{s['predictions']['Treated_TSS_mg_L']}` mg/L | "
                f"₹{s['cost_per_m3']}/m³ | {s['energy_kwh_per_m3']} kWh/m³ | {s['recovery_pct']}% recovery"
            )
        return _reply("Treatment Scenario Comparison", "\n".join(lines), code)

    if "lowest estimated cost" in q or "cheapest" in q:
        scenarios = get_scenarios()
        if not scenarios:
            return _reply("Treatment Scenario Comparison", need_sample_msg())
        best = min(scenarios, key=lambda s: s["cost_per_m3"] if s["cost_per_m3"] is not None else 999999)
        return _reply(
            "Treatment Scenario Comparison",
            f"**{best['name']} ({best['type']})** has the lowest estimated cost at **₹{best['cost_per_m3']}/m³** "
            "(based on dataset averages).",
            code,
        )

    if "least energy" in q or "lowest energy" in q:
        scenarios = get_scenarios()
        if not scenarios:
            return _reply("Treatment Scenario Comparison", need_sample_msg())
        best = min(scenarios, key=lambda s: s["energy_kwh_per_m3"] if s["energy_kwh_per_m3"] is not None else 999999)
        return _reply(
            "Treatment Scenario Comparison",
            f"**{best['name']} ({best['type']})** consumes the least energy at **~{best['energy_kwh_per_m3']} kWh/m³**.",
            code,
        )

    if "highest water recovery" in q or "most water recovery" in q:
        scenarios = get_scenarios()
        if not scenarios:
            return _reply("Treatment Scenario Comparison", need_sample_msg())
        best = max(scenarios, key=lambda s: s["recovery_pct"] if s["recovery_pct"] is not None else -1)
        return _reply(
            "Treatment Scenario Comparison",
            f"**{best['name']} ({best['type']})** averages the highest water recovery at **~{best['recovery_pct']}%** "
            "(though higher recovery does not automatically mean cleanest water — always compare BOD/COD/TSS too!).",
            code,
        )

    if "why is advanced" in q and "expensive" in q:
        return _reply(
            "Treatment Scenario Comparison",
            "**Advanced Treatment (UF + RO)** is more expensive because high-pressure pumps use much more "
            "electricity, membranes require periodic cleaning/replacement, and extra brine/concentrate handling is needed.",
            code,
        )

    if "most expensive" in q and "always" in q:
        return _reply(
            "Treatment Scenario Comparison",
            "**No!** The most expensive option (like RO) is only worth it when you need very low salts/TDS "
            "or high-purity reuse. For gardening or general flushing, **Secondary or Tertiary** treatment often "
            "gives a much better balance of cost, energy, and water quality.",
            code,
        )

    if "best balance" in q:
        scenarios = get_scenarios()
        if not scenarios:
            return _reply("Treatment Scenario Comparison", need_sample_msg())
        rec = next((s for s in scenarios if s.get("is_recommended")), scenarios[0])
        return _reply(
            "Treatment Scenario Comparison",
            f"For **{code}**, **{rec['name']} ({rec['type']})** achieves the best balance score (**{rec['balance_score']}/100**):\n"
            + "\n".join(f"- {r}" for r in rec.get("recommendation_reasons", [])),
            code,
        )

    if "increase treatment duration" in q or "treatment duration" in q:
        return _reply(
            "Treatment Scenario Comparison",
            "Increasing **treatment duration (retention time)** generally gives settling tanks and bacteria more "
            "time to remove pollutants — improving BOD/COD/TSS removal — but it also increases **tank size, "
            "aeration electricity use, and operating cost**.",
            code,
        )

    if "reduce treatment energy" in q or ("reduce" in q and "energy" in q):
        return _reply(
            "Treatment Scenario Comparison",
            "Common ways plants reduce treatment energy:\n"
            "- Optimize aeration blowers using dissolved oxygen (DO) sensors\n"
            "- Use variable-frequency drives (VFDs) on pumps\n"
            "- Avoid over-treating (don't run RO when Tertiary meets your reuse target)\n"
            "- Keep screens and filters clean to reduce pumping resistance",
            code,
        )

    if "explain the predicted treatment results" in q or "selected scenario" in q:
        if selected_scenario:
            preds = selected_scenario.get("predicted_values") or {}
            return _reply(
                "Treatment Scenario Comparison",
                f"Your selected scenario **{selected_scenario['name']}** predicts:\n"
                f"- **Treated BOD:** `{preds.get('Treated_BOD_mg_L', '—')} mg/L`\n"
                f"- **Treated COD:** `{preds.get('Treated_COD_mg_L', '—')} mg/L`\n"
                f"- **Treated TSS:** `{preds.get('Treated_TSS_mg_L', '—')} mg/L`\n"
                f"- **Estimated Cost:** `₹{selected_scenario.get('cost_per_m3', '—')}/m³` | "
                f"**Energy:** `{selected_scenario.get('energy_kwh_per_m3', '—')} kWh/m³` | "
                f"**Recovery:** `{selected_scenario.get('recovery_pct', '—')}%`\n\n"
                "*Verify with actual post-treatment lab readings before reuse.*",
                code,
            )
        return _reply(
            "Treatment Scenario Comparison",
            "You haven't selected a treatment scenario yet. Open the **Treatment Planner** and click **Select Scenario**.",
            code,
        )

    # ------------------------------------------------------------------
    # Category 3: Treatment Recommendations (Q21–Q30)
    # ------------------------------------------------------------------
    if "activated sludge" in q:
        return _reply(
            "Treatment Recommendations",
            "In the **Activated Sludge Process**, air is pumped into a tank full of helpful bacteria. "
            "Those bacteria eat the dissolved organic waste (lowering BOD and COD). The water then flows "
            "to a calm settling tank where the bacteria clump together and sink, leaving clearer water on top.",
            code,
        )

    if "primary sedimentation" in q:
        return _reply(
            "Treatment Recommendations",
            "During **Primary Sedimentation**, wastewater slows down in a large tank so heavy dirt, grit, "
            "and suspended solids sink to the bottom (as sludge) while oils/grease float to the top to be skimmed off. "
            "It removes a lot of **TSS** cheaply, with low energy.",
            code,
        )

    if "when should i consider tertiary" in q:
        return _reply(
            "Treatment Recommendations",
            "Consider **Tertiary Treatment** (filtration + disinfection) when Secondary treatment alone isn't "
            "clean enough for your target reuse — for example, **gardening, landscaping, toilet flushing**, "
            "or whenever TSS/BOD/turbidity need extra polishing and germ reduction.",
            code,
        )

    if "reverse osmosis" in q or "ro necessary" in q:
        tds = raw_map.get("TDS")
        if tds is not None:
            if float(tds) > 1500:
                return _reply(
                    "Treatment Recommendations",
                    f"Your sample ({code}) has **TDS = {_fmt(tds, 'mg/L')}** (elevated). **Reverse Osmosis (RO)** "
                    "is worth considering if you need low-salt water for industrial cooling or high-purity reuse.",
                    code,
                )
            return _reply(
                "Treatment Recommendations",
                f"Your sample ({code}) has **TDS = {_fmt(tds, 'mg/L')}**, which is moderate. **RO is probably not "
                "necessary** for basic gardening or landscaping — Tertiary treatment is usually cheaper and lower-energy.",
                code,
            )
        return _reply(
            "Treatment Recommendations",
            "**Reverse Osmosis (RO)** is mainly needed when **TDS (dissolved salts)** is very high or when "
            "ultra-clean industrial reuse water is required. For normal non-potable reuse, simpler stages often suffice.",
            code,
        )

    if "reduce bod most effectively" in q:
        return _reply(
            "Treatment Recommendations",
            "**Secondary (Biological)**, **Tertiary**, and **Advanced (UF + RO / MBR)** treatments reduce BOD "
            "most effectively — helpful microbes break down biodegradable organic matter far better than settling alone.",
            code,
        )

    if "reduce high cod" in q:
        return _reply(
            "Treatment Recommendations",
            "To reduce **high COD**, combine biological treatment (**Secondary**) with **coagulation/flocculation, "
            "activated carbon filtration (Tertiary)**, or **membrane treatment (UF + RO)** if non-biodegradable "
            "industrial chemicals are present.",
            code,
        )

    if "high tss" in q:
        return _reply(
            "Treatment Recommendations",
            "For **high TSS**, start with **Primary Sedimentation** or **Dissolved Air Flotation (DAF)** to drop "
            "heavy solids, followed by **Sand/Carbon Filtration (Tertiary)** or **Ultrafiltration** for polishing.",
            code,
        )

    if "why is secondary treatment recommended" in q:
        return _reply(
            "Treatment Recommendations",
            "**Secondary Treatment** removes the majority of biodegradable organic pollution (**BOD & COD**) at a "
            "much lower cost and energy than RO membranes — making it a strong workhorse stage when paired with "
            "good biodegradability (`BOD/COD ≥ 0.4`).",
            code,
        )

    if "which treatment method is best" in q or "should i choose primary" in q:
        scenarios = get_scenarios()
        if not scenarios:
            return _reply("Treatment Recommendations", need_sample_msg())
        rec = next((s for s in scenarios if s.get("is_recommended")), scenarios[0])
        return _reply(
            "Treatment Recommendations",
            f"Based on your sample **{code}**, AquaTwin's balanced recommendation is **{rec['name']} ({rec['type']})** "
            f"(Score: **{rec['balance_score']}/100**):\n"
            + "\n".join(f"- {r}" for r in rec.get("recommendation_reasons", [])),
            code,
        )

    # ------------------------------------------------------------------
    # Category 2: Sample Analysis (Q11–Q20)
    # ------------------------------------------------------------------
    if "bod-to-cod" in q or "bod/cod" in q or "ratio" in q:
        if not raw_map:
            return _reply("Sample Analysis", need_sample_msg())
        ratio = _bod_cod_ratio(raw_map)
        if ratio is None:
            return _reply("Sample Analysis", f"Both **BOD** and **COD** are needed to calculate the ratio for **{code}**.", code)
        if ratio >= 0.4:
            meaning = "easily biodegradable — **good candidate for biological treatment**!"
        elif ratio >= 0.25:
            meaning = "moderately biodegradable — biological treatment helps, often with chemical/filtration support."
        else:
            meaning = "poorly biodegradable — may contain industrial chemicals needing advanced/chemical treatment."
        return _reply("Sample Analysis", f"For **{code}**, `BOD / COD` = **{ratio}** → {meaning}", code)

    if "suitable for biological treatment" in q:
        if not raw_map:
            return _reply("Sample Analysis", need_sample_msg())
        ratio = _bod_cod_ratio(raw_map)
        ph = raw_map.get("pH")
        notes = []
        if ratio is not None:
            notes.append(f"BOD/COD ratio = **{ratio}** ({'good ≥ 0.4' if ratio >= 0.4 else 'low < 0.4'}).")
        if ph is not None:
            notes.append(f"pH = **{ph}** ({'healthy 6.5–8.5' if 6.5 <= ph <= 8.5 else 'outside ideal 6.5–8.5'}).")
        verdict = "Likely **suitable**" if (ratio is None or ratio >= 0.35) and (ph is None or 6.5 <= ph <= 8.5) else "May need **pre-treatment / pH adjustment**"
        return _reply("Sample Analysis", f"{verdict} for biological treatment.\n" + "\n".join(f"- {n}" for n in notes), code)

    if "unusual pattern" in q or "anomaly" in q:
        ml = get_ml()
        if not ml:
            return _reply("Sample Analysis", need_sample_msg())
        if ml["is_anomaly"]:
            return _reply(
                "Sample Analysis",
                f"⚠️ Yes — **Isolation Forest flagged {code}** as having an unusual combination of readings. "
                "Please double-check lab entries and sampling conditions before making treatment decisions.",
                code,
            )
        return _reply("Sample Analysis", f"✅ No — **Isolation Forest** found **{code}** within the normal pattern of the dataset.", code)

    if "compare" in q and "previous" in q:
        if not raw_map:
            return _reply("Sample Analysis", need_sample_msg())
        if not prev_sample_ctx or not prev_sample_ctx.get("raw_map"):
            return _reply("Sample Analysis", f"There is no previous sample to compare with **{code}** yet. Add a second sample first!", code)
        p_raw = prev_sample_ctx["raw_map"]
        lines = [f"**{code}** (current) vs. **{prev_sample_ctx['sample_code']}** (previous):"]
        for p in ["pH", "BOD", "COD", "TSS", "TDS", "NH3N"]:
            if p in raw_map and p in p_raw:
                diff = round(float(raw_map[p]) - float(p_raw[p]), 2)
                sign = "+" if diff > 0 else ""
                lines.append(f"- **{p}:** {p_raw[p]} → {raw_map[p]} ({sign}{diff})")
        return _reply("Sample Analysis", "\n".join(lines), code)

    if "why is my cod" in q and "high" in q:
        cod = raw_map.get("COD")
        txt = f"Your sample **{code}** has COD **{_fmt(cod, 'mg/L')}**. " if cod is not None else ""
        return _reply(
            "Sample Analysis",
            txt
            + "Unusually high COD can come from heavy organic waste, oils/grease, detergents, dyes, "
            "food-processing effluent, chemical spills, or a lab dilution/unit entry mistake — always verify the reading.",
            code,
        )

    if "why is my bod" in q and ("high" in q or "expected" in q):
        bod = raw_map.get("BOD")
        txt = f"Your sample **{code}** has BOD **{_fmt(bod, 'mg/L')}**. " if bod is not None else ""
        return _reply(
            "Sample Analysis",
            txt
            + "Higher-than-expected BOD usually points to strong biodegradable waste (sewage peak hours, "
            "food/dairy waste, reduced dilution from low flow) or a measurement/temperature difference.",
            code,
        )

    if "biggest water quality problem" in q:
        if not raw_map:
            return _reply("Sample Analysis", need_sample_msg())
        worst_param, worst_ratio = None, 0.0
        for p in ["BOD", "COD", "TSS", "TDS", "NH3N"]:
            if p in raw_map and raw_map[p] is not None:
                hi = RAW_LIMITS[p][1]
                r = float(raw_map[p]) / hi
                if r > worst_ratio:
                    worst_ratio = r
                    worst_param = p
        if not worst_param:
            return _reply("Sample Analysis", f"Not enough readings entered yet for **{code}**.", code)
        return _reply(
            "Sample Analysis",
            f"Relative to typical limits, **{worst_param}** (`{_fmt(raw_map[worst_param], 'mg/L')}`) is currently "
            f"your highest concern in **{code}** (limit ~{RAW_LIMITS[worst_param][1]} mg/L).",
            code,
        )

    if "outside" in q and ("limit" in q or "recommended" in q):
        if not raw_map:
            return _reply("Sample Analysis", need_sample_msg())
        issues = _outside_raw_params(raw_map)
        if not issues:
            return _reply("Sample Analysis", f"All recorded raw parameters in **{code}** are within typical influent ranges!", code)
        return _reply("Sample Analysis", f"Parameters outside typical range in **{code}**:\n" + "\n".join(f"- {i}" for i in issues), code)

    if "within the normal quality range" in q:
        if not raw_map:
            return _reply("Sample Analysis", need_sample_msg())
        issues = _outside_raw_params(raw_map)
        if not issues:
            return _reply("Sample Analysis", f"✅ Yes — all entered parameters for **{code}** fall within typical raw wastewater ranges.", code)
        return _reply("Sample Analysis", f"⚠️ Not completely — **{len(issues)} parameter(s)** need attention:\n" + "\n".join(f"- {i}" for i in issues), code)

    if "summary" in q:
        if not raw_map:
            return _reply("Sample Analysis", need_sample_msg())
        issues = _outside_raw_params(raw_map)
        ratio = _bod_cod_ratio(raw_map)
        ml = get_ml()
        lines = [
            f"**Simple Summary for Sample {code}:**",
            f"- Recorded values: " + ", ".join(f"{k}={v}" for k, v in raw_map.items()),
            f"- Range check: {'All within typical raw limits.' if not issues else f'{len(issues)} parameter(s) outside typical range.'}",
        ]
        if ratio is not None:
            lines.append(f"- BOD/COD ratio: **{ratio}** ({'good for biological treatment' if ratio >= 0.4 else 'may need chemical/advanced help'})")
        if ml:
            lines.append(f"- ML Anomaly Check: **{'Flagged for review' if ml['is_anomaly'] else 'Normal pattern'}**")
        return _reply("Sample Analysis", "\n".join(lines), code)

    # Fallback helpful reply
    return _reply(
        "AquaTwin Assistant",
        "I can answer questions about water quality (pH, BOD, COD, TSS, TDS, NH₃-N), "
        "your sample analysis, treatment recommendations, scenario comparisons, and post-treatment reuse checks.\n\n"
        "Try clicking one of the quick questions on the left, or ask something like: "
        "*\"Compare all four treatment scenarios for my sample.\"*",
        code,
    )


def _reply(
    category: str,
    answer: str,
    sample_code: Optional[str] = None,
    route: str = "ML",
    sources: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    return {
        "category": category,
        "answer": answer,
        "sample_code": sample_code,
        "route": route,
        "sources": sources or [],
    }


def classify_question(question: str) -> str:
    """Classify a user question into RAG, ML, or HYBRID (RAG + ML)."""
    q = (question or "").strip().lower().replace("₃", "3").replace("₅", "5")

    ml_keywords = [
        "my sample", "current sample", "previous sample", "compare all four",
        "lowest estimated cost", "least energy", "highest water recovery",
        "best balance", "unusual pattern", "anomaly", "outside", "normal quality range",
        "biggest water quality problem", "ratio", "suitable for biological",
        "missing from my post", "fail the reuse", "meet the selected reuse",
        "selected scenario", "how much water can potentially be recovered",
        "compare my raw", "need further treatment", "gardening", "agricultural",
        "irrigation", "industrial purpose", "toilet flushing", "landscaping",
        "summary", "which treatment method is best", "should i choose",
    ]
    rag_keywords = [
        "what is", "what does", "difference between", "how does", "what happens",
        "why is", "when should", "ideal", "always the best", "increase treatment duration",
        "reduce treatment energy", "reduce bod", "reduce high cod", "high tss",
        "reverse osmosis", "activated sludge", "primary sedimentation", "explain",
        "more expensive",
    ]

    needs_ml = any(k in q for k in ml_keywords)
    needs_rag = any(k in q for k in rag_keywords)

    if needs_ml and needs_rag:
        return "HYBRID"
    if needs_ml:
        return "ML"
    if needs_rag:
        return "RAG"
    return "HYBRID"


def build_rag_ml_response(
    question: str,
    sample_ctx: Optional[Dict[str, Any]] = None,
    prev_sample_ctx: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Full pipeline: Question Classification -> RAG + ML -> Response Builder."""
    route = classify_question(question)

    rag_docs: List[Dict[str, Any]] = []
    if route in ("RAG", "HYBRID"):
        rag_docs = rag_retrieve(question, top_k=2)

    ml_result = answer_question(question, sample_ctx=sample_ctx, prev_sample_ctx=prev_sample_ctx)
    answer_text = ml_result["answer"]

    # If the question fell back to the generic reply and RAG found strong context, build answer from RAG
    if (
        ml_result.get("category") == "AquaTwin Assistant"
        and rag_docs
    ):
        chunks = [f"**{d['title']}**\n{d['content']}" for d in rag_docs]
        answer_text = "\n\n".join(chunks)
        route = "RAG"

    # For HYBRID answers, add concise retrieved knowledge-base context if not already generic
    elif route == "HYBRID" and rag_docs and ml_result.get("category") != "AquaTwin Assistant":
        top = rag_docs[0]
        answer_text = (
            answer_text
            + f"\n\n**Knowledge Base Context ({top['title']}):** {top['content']}"
        )

    sources = [
        {"title": d["title"], "source": d["source"], "score": d["score"]}
        for d in rag_docs
    ]

    return _reply(
        category=ml_result["category"],
        answer=answer_text,
        sample_code=ml_result.get("sample_code"),
        route=route,
        sources=sources,
    )
