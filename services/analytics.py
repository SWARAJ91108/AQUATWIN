"""Water-quality analytics computed strictly from stored database records.

Uses Pandas/NumPy for descriptive statistics, time-series trends, and stage
comparisons (raw vs intermediate vs post-treatment). Never fabricates values.
"""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd

from services.validation import PARAMETERS, SUPPORTED_PARAMETERS


def samples_to_dataframe(samples: List[Any]) -> pd.DataFrame:
    """Convert ORM Sample objects with loaded measurements into a tidy DataFrame."""
    rows: List[Dict[str, Any]] = []
    for s in samples:
        for m in s.measurements:
            rows.append(
                {
                    "sample_id": s.sample_id,
                    "sample_code": s.sample_code,
                    "sample_date": s.sample_date,
                    "sampling_point": s.sampling_point,
                    "sample_stage": s.sample_stage,
                    "status": s.status,
                    "flow_volume_m3": s.flow_volume_m3,
                    "parameter": m.parameter,
                    "value": float(m.value),
                    "unit": m.unit,
                    "qc_status": m.qc_status,
                }
            )
    if not rows:
        return pd.DataFrame(
            columns=[
                "sample_id",
                "sample_code",
                "sample_date",
                "sampling_point",
                "sample_stage",
                "status",
                "flow_volume_m3",
                "parameter",
                "value",
                "unit",
                "qc_status",
            ]
        )
    df = pd.DataFrame(rows)
    df["sample_date"] = pd.to_datetime(df["sample_date"])
    return df


def build_dashboard_analytics(samples: List[Any]) -> Dict[str, Any]:
    """Build KPI cards, descriptive stats, trend series, and stage summaries."""
    total_samples = len(samples)
    raw_count = sum(1 for s in samples if s.sample_stage == "raw")
    post_count = sum(1 for s in samples if s.sample_stage == "post_treatment")
    flagged_count = sum(1 for s in samples if s.status == "needs_review")
    total_volume = sum(float(s.flow_volume_m3) for s in samples if s.flow_volume_m3 is not None)

    df = samples_to_dataframe(samples)

    param_stats: List[Dict[str, Any]] = []
    trend_series: Dict[str, Dict[str, List[Any]]] = {}
    stage_comparison: Dict[str, Dict[str, Any]] = {}

    if not df.empty:
        for param in SUPPORTED_PARAMETERS:
            sub = df[df["parameter"] == param].sort_values("sample_date")
            if sub.empty:
                continue
            vals = sub["value"].to_numpy(dtype=float)
            meta = PARAMETERS[param]
            param_stats.append(
                {
                    "parameter": param,
                    "label": meta["label"],
                    "unit": meta["canonical_unit"],
                    "count": int(len(vals)),
                    "mean": round(float(np.mean(vals)), 2),
                    "median": round(float(np.median(vals)), 2),
                    "min": round(float(np.min(vals)), 2),
                    "max": round(float(np.max(vals)), 2),
                    "std": round(float(np.std(vals, ddof=1)), 2) if len(vals) > 1 else 0.0,
                    "flagged": int((sub["qc_status"] != "ok").sum()),
                }
            )

            # Time-series points grouped by date (mean if multiple samples same day)
            daily = (
                sub.groupby(sub["sample_date"].dt.strftime("%Y-%m-%d"))["value"]
                .mean()
                .sort_index()
            )
            trend_series[param] = {
                "label": meta["label"],
                "unit": meta["canonical_unit"],
                "dates": list(daily.index),
                "values": [round(float(v), 2) for v in daily.values],
            }

            # Stage comparison means
            by_stage = sub.groupby("sample_stage")["value"].mean().to_dict()
            stage_comparison[param] = {
                "label": meta["label"],
                "unit": meta["canonical_unit"],
                "raw": round(float(by_stage["raw"]), 2) if "raw" in by_stage else None,
                "intermediate": (
                    round(float(by_stage["intermediate"]), 2)
                    if "intermediate" in by_stage
                    else None
                ),
                "post_treatment": (
                    round(float(by_stage["post_treatment"]), 2)
                    if "post_treatment" in by_stage
                    else None
                ),
            }

    return {
        "kpis": {
            "total_samples": total_samples,
            "raw_samples": raw_count,
            "post_treatment_samples": post_count,
            "flagged_samples": flagged_count,
            "total_volume_m3": round(total_volume, 2),
        },
        "param_stats": param_stats,
        "trend_series": trend_series,
        "stage_comparison": stage_comparison,
        "has_data": not df.empty,
    }
