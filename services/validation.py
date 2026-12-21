"""Data validation, unit conversion, and CSV ingestion for AquaTwin.

All conversions are strictly limited to scientifically valid unit pairs.
Incompatible units are rejected instead of being silently guessed.
"""

from __future__ import annotations

import io
import math
from datetime import date, datetime
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

# Canonical parameter definitions aligned with AquaTwin planning document Section 7.
PARAMETERS: Dict[str, Dict[str, Any]] = {
    "pH": {
        "label": "pH",
        "description": "How acidic or alkaline the water is.",
        "canonical_unit": "pH",
        "allowed_units": ["pH", "dimensionless", ""],
        "hard_min": 0.0,
        "hard_max": 14.0,
        "warn_min": 4.0,
        "warn_max": 10.5,
        "default_method": "pH meter / Probe",
        "aliases": ["ph"],
    },
    "Turbidity": {
        "label": "Turbidity",
        "description": "Cloudiness caused by suspended particles.",
        "canonical_unit": "NTU",
        "allowed_units": ["NTU", "FNU"],
        "hard_min": 0.0,
        "hard_max": 10000.0,
        "warn_min": 0.0,
        "warn_max": 1000.0,
        "default_method": "Nephelometric",
        "aliases": ["turbidity", "turb", "turbidity_ntu"],
    },
    "BOD": {
        "label": "BOD₅",
        "description": "Oxygen used by microorganisms while degrading biodegradable matter (specify test duration, commonly BOD₅).",
        "canonical_unit": "mg/L",
        "allowed_units": ["mg/L", "g/L", "ppm"],
        "hard_min": 0.0,
        "hard_max": 20000.0,
        "warn_min": 0.0,
        "warn_max": 2000.0,
        "default_method": "BOD5 (5-day, 20°C)",
        "aliases": ["bod", "bod5", "bod_5", "bod_mg_l"],
    },
    "COD": {
        "label": "COD",
        "description": "Oxygen equivalent required to chemically oxidize substances.",
        "canonical_unit": "mg/L",
        "allowed_units": ["mg/L", "g/L", "ppm"],
        "hard_min": 0.0,
        "hard_max": 50000.0,
        "warn_min": 0.0,
        "warn_max": 5000.0,
        "default_method": "Dichromate reflux",
        "aliases": ["cod", "cod_mg_l"],
    },
    "TDS": {
        "label": "TDS",
        "description": "Total dissolved solids.",
        "canonical_unit": "mg/L",
        "allowed_units": ["mg/L", "g/L", "ppm"],
        "hard_min": 0.0,
        "hard_max": 100000.0,
        "warn_min": 0.0,
        "warn_max": 10000.0,
        "default_method": "Gravimetric / Probe",
        "aliases": ["tds", "total_dissolved_solids", "tds_mg_l"],
    },
    "TSS": {
        "label": "TSS",
        "description": "Total suspended solids.",
        "canonical_unit": "mg/L",
        "allowed_units": ["mg/L", "g/L", "ppm"],
        "hard_min": 0.0,
        "hard_max": 50000.0,
        "warn_min": 0.0,
        "warn_max": 2000.0,
        "default_method": "Gravimetric (103–105°C)",
        "aliases": ["tss", "total_suspended_solids", "tss_mg_l"],
    },
    "NH3N": {
        "label": "NH₃-N",
        "description": "Ammoniacal nitrogen concentration.",
        "canonical_unit": "mg/L",
        "allowed_units": ["mg/L", "g/L", "ppm"],
        "hard_min": 0.0,
        "hard_max": 5000.0,
        "warn_min": 0.0,
        "warn_max": 100.0,
        "default_method": "Spectrophotometric / Probe",
        "aliases": ["nh3n", "nh3-n", "nh3_n", "ammonia", "ammoniacal_nitrogen"],
    },
    "DO": {
        "label": "Dissolved Oxygen",
        "description": "Oxygen dissolved in water.",
        "canonical_unit": "mg/L",
        "allowed_units": ["mg/L", "g/L", "ppm"],
        "hard_min": 0.0,
        "hard_max": 25.0,
        "warn_min": 0.0,
        "warn_max": 15.0,
        "default_method": "DO probe / Winkler",
        "aliases": ["do", "dissolved_oxygen", "dissolved oxygen", "do_mg_l"],
    },
    "Temperature": {
        "label": "Temperature",
        "description": "Water temperature; affects biological and chemical processes.",
        "canonical_unit": "°C",
        "allowed_units": ["°C", "C", "degC", "°F", "F", "degF"],
        "hard_min": 0.0,
        "hard_max": 100.0,
        "warn_min": 2.0,
        "warn_max": 55.0,
        "default_method": "Thermometer / Probe",
        "aliases": ["temperature", "temp", "temp_c", "water_temperature"],
    },
    "EC": {
        "label": "Electrical Conductivity",
        "description": "Ability to conduct electricity; related to dissolved ions.",
        "canonical_unit": "µS/cm",
        "allowed_units": ["µS/cm", "uS/cm", "mS/cm", "S/m"],
        "hard_min": 0.0,
        "hard_max": 200000.0,
        "warn_min": 0.0,
        "warn_max": 20000.0,
        "default_method": "Conductivity meter",
        "aliases": [
            "ec",
            "conductivity",
            "electrical_conductivity",
            "electrical conductivity",
            "ec_us_cm",
        ],
    },
}

SUPPORTED_PARAMETERS: List[str] = list(PARAMETERS.keys())

_PARAM_ALIAS_LOOKUP: Dict[str, str] = {}
for _key, _meta in PARAMETERS.items():
    _PARAM_ALIAS_LOOKUP[_key.lower()] = _key
    for _alias in _meta["aliases"]:
        _PARAM_ALIAS_LOOKUP[_alias.lower()] = _key


def normalize_parameter_name(raw_name: str) -> Optional[str]:
    if not raw_name:
        return None
    cleaned = str(raw_name).strip().lower()
    # Strip trailing parenthetical units like "COD (mg/L)"
    if "(" in cleaned and cleaned.endswith(")"):
        cleaned = cleaned.split("(", 1)[0].strip()
    cleaned = cleaned.replace("-", "_")
    return _PARAM_ALIAS_LOOKUP.get(cleaned)


def canonicalize_unit(raw_unit: Optional[str], parameter: str) -> str:
    """Normalize common Unicode/spelling variations for a unit."""
    meta = PARAMETERS[parameter]
    if raw_unit is None or str(raw_unit).strip() == "":
        return meta["canonical_unit"]

    u = str(raw_unit).strip()
    lower = u.lower().replace(" ", "")

    unit_aliases = {
        "ph": "pH",
        "dimensionless": "pH",
        "unitless": "pH",
        "ntu": "NTU",
        "fnu": "FNU",
        "mg/l": "mg/L",
        "mgl": "mg/L",
        "ppm": "ppm",
        "g/l": "g/L",
        "c": "°C",
        "°c": "°C",
        "degc": "°C",
        "celsius": "°C",
        "f": "°F",
        "°f": "°F",
        "degf": "°F",
        "fahrenheit": "°F",
        "us/cm": "µS/cm",
        "µs/cm": "µS/cm",
        "μs/cm": "µS/cm",  # Greek mu
        "ms/cm": "mS/cm",
        "s/m": "S/m",
    }
    return unit_aliases.get(lower, u)


def convert_value(parameter: str, value: float, raw_unit: Optional[str]) -> Tuple[float, str, str]:
    """Convert a measurement into the parameter's canonical unit.

    Returns (converted_value, canonical_unit, original_unit_normalized).
    Raises ValueError if the unit is incompatible with the parameter.
    """
    if parameter not in PARAMETERS:
        raise ValueError(f"Unsupported parameter: {parameter}")

    meta = PARAMETERS[parameter]
    canon_target = meta["canonical_unit"]
    norm_unit = canonicalize_unit(raw_unit, parameter)

    if norm_unit == canon_target:
        return value, canon_target, norm_unit

    # Valid conversions only
    if canon_target == "mg/L":
        if norm_unit == "ppm":
            return value, canon_target, norm_unit
        if norm_unit == "g/L":
            return value * 1000.0, canon_target, norm_unit

    if canon_target == "µS/cm":
        if norm_unit == "mS/cm":
            return value * 1000.0, canon_target, norm_unit
        if norm_unit == "S/m":
            return value * 10000.0, canon_target, norm_unit

    if canon_target == "°C":
        if norm_unit == "°F":
            return (value - 32.0) * (5.0 / 9.0), canon_target, norm_unit

    if canon_target == "NTU" and norm_unit == "FNU":
        # Note: FNU and NTU are closely related optical units; preserve note via qc_message downstream
        return value, canon_target, norm_unit

    raise ValueError(
        f"Incompatible unit '{norm_unit}' for {meta['label']}. "
        f"Expected {canon_target} (or convertible equivalent)."
    )


def validate_measurement(
    parameter: str,
    raw_value: Any,
    raw_unit: Optional[str] = None,
    method: Optional[str] = None,
) -> Dict[str, Any]:
    """Validate and normalize a single water-quality measurement."""
    if parameter not in PARAMETERS:
        return {
            "ok": False,
            "error": f"Unsupported parameter '{parameter}'.",
        }

    meta = PARAMETERS[parameter]
    try:
        orig_val = float(raw_value)
    except (TypeError, ValueError):
        return {
            "ok": False,
            "error": f"{meta['label']}: value '{raw_value}' is not a valid number.",
        }

    if math.isnan(orig_val) or math.isinf(orig_val):
        return {
            "ok": False,
            "error": f"{meta['label']}: value must be a finite number.",
        }

    try:
        canon_val, canon_unit, norm_orig_unit = convert_value(parameter, orig_val, raw_unit)
    except ValueError as exc:
        return {"ok": False, "error": str(exc)}

    canon_val = round(canon_val, 4)
    qc_status = "ok"
    notes: List[str] = []

    if canon_val < meta["hard_min"] or canon_val > meta["hard_max"]:
        qc_status = "error"
        notes.append(
            f"Out of physically allowed range [{meta['hard_min']}, {meta['hard_max']}] {canon_unit}."
        )
    elif canon_val < meta["warn_min"] or canon_val > meta["warn_max"]:
        qc_status = "warning"
        notes.append(
            f"Unusual reading outside typical range [{meta['warn_min']}, {meta['warn_max']}] {canon_unit}; please verify lab result."
        )

    if norm_orig_unit != canon_unit:
        if norm_orig_unit == "FNU" and canon_unit == "NTU":
            notes.append("Recorded in FNU (stored under NTU scale; confirm instrument calibration method).")
            if qc_status == "ok":
                qc_status = "warning"
        else:
            notes.append(f"Converted from {orig_val:g} {norm_orig_unit} to {canon_val:g} {canon_unit}.")

    clean_method = (str(method).strip() if method else "") or meta["default_method"]

    return {
        "ok": True,
        "parameter": parameter,
        "value": canon_val,
        "unit": canon_unit,
        "original_value": round(orig_val, 4),
        "original_unit": norm_orig_unit,
        "method": clean_method,
        "qc_status": qc_status,
        "qc_message": " ".join(notes) if notes else None,
    }


def validate_sample_measurements(measurements: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[str]]:
    """Apply cross-parameter consistency checks across a sample's measurements.

    Returns (updated_measurements, sample_level_warnings).
    """
    sample_warnings: List[str] = []
    by_param = {m["parameter"]: m for m in measurements}

    # Check BOD <= COD (biodegradable oxygen demand should not exceed chemical oxygen demand)
    if "BOD" in by_param and "COD" in by_param:
        bod = by_param["BOD"]
        cod = by_param["COD"]
        if bod["value"] > cod["value"]:
            msg = (
                f"Inconsistent reading: BOD ({bod['value']:g} mg/L) exceeds "
                f"COD ({cod['value']:g} mg/L). Verify laboratory test results."
            )
            sample_warnings.append(msg)
            for item in (bod, cod):
                if item["qc_status"] == "ok":
                    item["qc_status"] = "warning"
                item["qc_message"] = (
                    f"{item['qc_message']} {msg}".strip() if item.get("qc_message") else msg
                )

    # Check missing core parameters
    missing = [p for p in SUPPORTED_PARAMETERS if p not in by_param]
    if missing and len(missing) < len(SUPPORTED_PARAMETERS):
        sample_warnings.append(
            f"Missing parameters (recorded as unavailable, not zero): {', '.join(missing)}."
        )

    # Flag if any measurement has warning/error
    if any(m["qc_status"] in ("warning", "error") for m in measurements):
        sample_warnings.append("One or more measurements are flagged for review.")

    return measurements, sample_warnings


def _parse_date(raw: Any) -> date:
    if isinstance(raw, date) and not isinstance(raw, datetime):
        return raw
    if isinstance(raw, datetime):
        return raw.date()
    text = str(raw).strip()
    if not text:
        raise ValueError("Missing sample_date")
    for fmt in ("%Y-%m-%d", "%d-%m-%Y", "%d/%m/%Y", "%Y/%m/%d", "%m/%d/%Y"):
        try:
            return datetime.strptime(text, fmt).date()
        except ValueError:
            continue
    # Fallback to pandas parser
    parsed = pd.to_datetime(text, errors="coerce")
    if pd.isna(parsed):
        raise ValueError(f"Unrecognized date format: '{text}'")
    return parsed.date()


def parse_samples_csv(file_bytes: bytes, default_source: str = "CSV import") -> Dict[str, Any]:
    """Parse and validate a CSV upload into structured sample records.

    Supports both wide-format CSVs (one row per sample with parameter columns like
    pH, Turbidity, BOD, COD, TDS, DO, Temperature, EC) and optional per-parameter
    unit/method columns (e.g. COD_unit, COD_method).

    Returns:
      {
        "samples": [...],   # validated sample dicts ready to persist
        "errors": [...],    # row-level or file-level errors
        "warnings": [...],  # non-blocking warnings
        "columns_detected": [...],
        "parameter_columns": [...]
      }
    """
    errors: List[str] = []
    warnings: List[str] = []

    if not file_bytes or not file_bytes.strip():
        return {
            "samples": [],
            "errors": ["Uploaded CSV file is empty."],
            "warnings": [],
            "columns_detected": [],
            "parameter_columns": [],
        }

    try:
        text = file_bytes.decode("utf-8-sig")
    except UnicodeDecodeError:
        try:
            text = file_bytes.decode("latin-1")
            warnings.append("File was decoded as Latin-1; UTF-8 is recommended.")
        except UnicodeDecodeError:
            return {
                "samples": [],
                "errors": ["Unable to decode file as UTF-8 or Latin-1 text."],
                "warnings": [],
                "columns_detected": [],
                "parameter_columns": [],
            }

    try:
        df = pd.read_csv(io.StringIO(text))
    except Exception as exc:
        return {
            "samples": [],
            "errors": [f"Malformed CSV file: {exc}"],
            "warnings": [],
            "columns_detected": [],
            "parameter_columns": [],
        }

    if df.empty:
        return {
            "samples": [],
            "errors": ["CSV file contains headers but no data rows."],
            "warnings": [],
            "columns_detected": [str(c) for c in df.columns],
            "parameter_columns": [],
        }

    # Normalize column headers
    col_map: Dict[str, str] = {str(c).strip().lower(): str(c) for c in df.columns}
    columns_detected = [str(c) for c in df.columns]

    # Map parameter columns (e.g. "BOD", "COD (mg/L)", "electrical_conductivity")
    param_cols: Dict[str, Tuple[str, Optional[str]]] = {}
    for orig_col in df.columns:
        low = str(orig_col).strip().lower()
        if low.endswith("_unit") or low.endswith("_method"):
            continue
        matched = normalize_parameter_name(orig_col)
        if matched and matched not in param_cols:
            # Extract inline unit from header like "COD (mg/L)" if present
            header_unit: Optional[str] = None
            col_str = str(orig_col).strip()
            if "(" in col_str and col_str.endswith(")"):
                header_unit = col_str.split("(", 1)[1][:-1].strip()
            param_cols[matched] = (orig_col, header_unit)

    if not param_cols:
        return {
            "samples": [],
            "errors": [
                "No recognized water-quality parameter columns found. "
                f"Supported parameters: {', '.join(SUPPORTED_PARAMETERS)}."
            ],
            "warnings": [],
            "columns_detected": columns_detected,
            "parameter_columns": [],
        }

    samples_out: List[Dict[str, Any]] = []
    seen_codes: set[str] = set()

    for idx, row in df.iterrows():
        row_num = int(idx) + 2  # 1-indexed header + row
        row_errors: List[str] = []

        # Sample code
        code_col = col_map.get("sample_code") or col_map.get("sample_id") or col_map.get("id")
        raw_code = row.get(code_col) if code_col else None
        if pd.isna(raw_code) or str(raw_code).strip() == "":
            sample_code = f"CSV-{row_num:04d}"
        else:
            sample_code = str(raw_code).strip()[:80]

        if sample_code in seen_codes:
            warnings.append(
                f"Row {row_num}: Duplicate sample_code '{sample_code}' detected within CSV."
            )
        seen_codes.add(sample_code)

        # Sample date
        date_col = col_map.get("sample_date") or col_map.get("date")
        try:
            if date_col and not pd.isna(row.get(date_col)):
                sample_date = _parse_date(row.get(date_col))
            else:
                sample_date = date.today()
                warnings.append(
                    f"Row {row_num} ({sample_code}): No sample_date provided; defaulted to {sample_date.isoformat()}."
                )
        except ValueError as exc:
            row_errors.append(f"Row {row_num} ({sample_code}): {exc}")
            errors.extend(row_errors)
            continue

        # Sampling point
        pt_col = col_map.get("sampling_point") or col_map.get("location")
        sampling_point = (
            str(row.get(pt_col)).strip()[:140]
            if pt_col and not pd.isna(row.get(pt_col)) and str(row.get(pt_col)).strip()
            else "Unspecified"
        )

        # Sample stage
        stage_col = col_map.get("sample_stage") or col_map.get("stage")
        raw_stage = (
            str(row.get(stage_col)).strip().lower().replace(" ", "_").replace("-", "_")
            if stage_col and not pd.isna(row.get(stage_col))
            else "raw"
        )
        if raw_stage in ("post", "treated", "effluent", "outlet", "post_treatment"):
            sample_stage = "post_treatment"
        elif raw_stage in ("intermediate", "mid", "primary", "secondary"):
            sample_stage = "intermediate"
        else:
            sample_stage = "raw"

        # Source
        src_col = col_map.get("source")
        source = (
            str(row.get(src_col)).strip()[:180]
            if src_col and not pd.isna(row.get(src_col)) and str(row.get(src_col)).strip()
            else default_source
        )

        # Flow volume
        flow_col = col_map.get("flow_volume_m3") or col_map.get("volume_m3")
        flow_volume_m3: Optional[float] = None
        if flow_col and not pd.isna(row.get(flow_col)) and str(row.get(flow_col)).strip() != "":
            try:
                fv = float(row.get(flow_col))
                if fv < 0:
                    row_errors.append(
                        f"Row {row_num} ({sample_code}): flow_volume_m3 cannot be negative."
                    )
                else:
                    flow_volume_m3 = fv
            except ValueError:
                row_errors.append(
                    f"Row {row_num} ({sample_code}): invalid flow_volume_m3 '{row.get(flow_col)}'."
                )

        # Notes
        notes_col = col_map.get("notes")
        notes = (
            str(row.get(notes_col)).strip()
            if notes_col and not pd.isna(row.get(notes_col)) and str(row.get(notes_col)).strip()
            else None
        )

        # Measurements
        measurements: List[Dict[str, Any]] = []
        for param_key, (col_name, header_unit) in param_cols.items():
            raw_val = row.get(col_name)
            if pd.isna(raw_val) or str(raw_val).strip() == "":
                continue

            # Optional explicit unit / method columns
            unit_col = col_map.get(f"{param_key.lower()}_unit") or col_map.get(
                f"{str(col_name).strip().lower()}_unit"
            )
            method_col = col_map.get(f"{param_key.lower()}_method") or col_map.get(
                f"{str(col_name).strip().lower()}_method"
            )
            raw_unit = (
                row.get(unit_col)
                if unit_col and not pd.isna(row.get(unit_col))
                else header_unit
            )
            raw_method = (
                row.get(method_col)
                if method_col and not pd.isna(row.get(method_col))
                else None
            )

            res = validate_measurement(param_key, raw_val, raw_unit, raw_method)
            if not res["ok"]:
                row_errors.append(f"Row {row_num} ({sample_code}): {res['error']}")
            else:
                measurements.append(res)

        if row_errors:
            errors.extend(row_errors)
            continue

        if not measurements:
            warnings.append(
                f"Row {row_num} ({sample_code}): Skipped because no parameter values were present."
            )
            continue

        measurements, sample_warnings = validate_sample_measurements(measurements)
        has_flag = any(m["qc_status"] in ("warning", "error") for m in measurements)

        samples_out.append(
            {
                "sample_code": sample_code,
                "sample_date": sample_date,
                "sampling_point": sampling_point,
                "sample_stage": sample_stage,
                "source": source,
                "flow_volume_m3": flow_volume_m3,
                "notes": notes,
                "status": "needs_review" if has_flag else "valid",
                "measurements": measurements,
                "warnings": sample_warnings,
            }
        )

    return {
        "samples": samples_out,
        "errors": errors,
        "warnings": warnings,
        "columns_detected": columns_detected,
        "parameter_columns": list(param_cols.keys()),
    }
