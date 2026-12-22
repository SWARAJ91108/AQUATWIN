"""AquaTwin Full Validation Suite.

Covers:
1. ML validation (MAE, RMSE, R2, distinct BOD/COD/TSS outputs, confidence, SHAP check)
2. Database testing (MySQL connection & all 8 required tables)
3. End-to-end testing (Flask test client: Register -> Sample -> WQ -> ML -> Planner -> Reuse -> Report -> Chat)
   *Cleans up its temporary test user automatically after running.*
4. Scientific validation (unit conversions, BOD > COD check, removal % math, reuse incomplete rule, RAG KB)
"""

from __future__ import annotations

import json
import sys
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sqlalchemy import inspect, text

from app import app
from models import User, db
from services.chatbot_service import build_rag_ml_response
from services.ml_service import load_metrics, predict_sample
from services.rag_service import get_kb_stats
from services.reuse_rules import REUSE_APPLICATIONS, evaluate_reuse
from services.treatment_planner import compare_scenarios
from services.validation import convert_value, validate_sample_measurements
from services.xai_service import explain_sample

PASS = "[PASS]"
FAIL = "[FAIL]"
WARN = "[WARN]"


def check_ml() -> bool:
    print("\n=== 1. ML VALIDATION ===")
    ok = True
    metrics = load_metrics()
    reg = metrics.get("regression", {})

    if not reg:
        print(f"  {FAIL} ml/model_metrics.json missing regression metrics. Run: python ml/train_models.py")
        return False

    for target in ("Treated_BOD_mg_L", "Treated_COD_mg_L", "Treated_TSS_mg_L"):
        info = reg.get(target, {})
        mae, rmse, r2 = info.get("MAE"), info.get("RMSE"), info.get("R2")
        best = info.get("best_model", "Unknown")
        if mae is None or rmse is None or r2 is None:
            print(f"  {FAIL} {target}: missing MAE/RMSE/R2")
            ok = False
        else:
            print(f"  {PASS} {target} ({best}): MAE={mae} | RMSE={rmse} | R2={r2}")

    # Test distinct predictions on a realistic sample
    sample_in = {
        "pH": 7.2,
        "COD_mg_L": 495.0,
        "BOD_mg_L": 203.0,
        "TSS_mg_L": 258.0,
        "TDS_mg_L": 630.0,
        "Ammonia_Nitrogen_mg_L": 29.8,
        "Wastewater_Source": "Municipal",
        "Industry_Category": "Sewage Network",
        "Treatment_Category": "Secondary",
        "Treatment_Type": "Activated Sludge Process",
    }
    out = predict_sample(sample_in)
    preds = out["predictions"]
    print(f"  Live predictions: {preds} | Cluster: {out['cluster_group']} | Anomaly: {out['is_anomaly']}")

    if preds["Treated_BOD_mg_L"] == preds["Treated_COD_mg_L"]:
        print(f"  {FAIL} Treated BOD and COD are identical! Re-run: python ml/train_models.py")
        ok = False
    else:
        print(f"  {PASS} BOD and COD models produce distinct predictions.")

    # SHAP check
    xai = explain_sample(sample_in)
    if xai.get("available"):
        print(f"  {PASS} SHAP Explainable AI is installed and working.")
    else:
        print(f"  {WARN} SHAP not active: {xai.get('reason')}")

    return ok


def check_database() -> bool:
    print("\n=== 2. DATABASE TESTING (MySQL) ===")
    required_tables = {
        "users",
        "facilities",
        "samples",
        "sample_measurements",
        "treatment_scenarios",
        "scenario_results",
        "reuse_assessments",
        "reports",
    }
    try:
        with app.app_context():
            db.session.execute(text("SELECT 1"))
            inspector = inspect(db.engine)
            existing = set(inspector.get_table_names())
            missing = sorted(required_tables - existing)
            if missing:
                print(f"  {FAIL} Missing tables: {', '.join(missing)}")
                return False
            print(f"  {PASS} MySQL connected & all 8 required tables exist.")
            for tbl in sorted(required_tables):
                cnt = db.session.execute(text(f"SELECT COUNT(*) FROM {tbl}")).scalar()
                print(f"    - {tbl}: {cnt} row(s)")
            return True
    except Exception as exc:
        print(f"  {FAIL} Database error: {exc}")
        return False


def check_end_to_end() -> bool:
    print("\n=== 3. END-TO-END TESTING (Flask + MySQL + ML) ===")
    app.config["TESTING"] = True
    test_email = f"aquatwin_test_{uuid.uuid4().hex[:8]}@example.com"
    client = app.test_client()
    ok = True

    try:
        def expect(label, resp, expected_codes=(200,)):
            nonlocal ok
            if resp.status_code in expected_codes:
                print(f"  {PASS} {label} (HTTP {resp.status_code})")
            else:
                print(f"  {FAIL} {label} (got HTTP {resp.status_code}, expected {expected_codes})")
                ok = False

        # Public pages
        expect("Landing page /", client.get("/"))
        expect("Login page /login", client.get("/login"))
        expect("Register page /register", client.get("/register"))

        # Register temporary user
        r = client.post(
            "/register",
            data={
                "name": "Validation Tester",
                "email": test_email,
                "phone": "+91 90000 00000",
                "organization_name": "QA Lab",
                "role": "student",
                "password": "TestPassword123",
                "confirm_password": "TestPassword123",
            },
            follow_redirects=True,
        )
        expect("Register -> Dashboard", r)

        # Create New Sample
        r = client.post(
            "/samples/new",
            data={
                "sample_code": "QA-TEST-001",
                "sample_date": "2026-12-22",
                "sampling_point": "Inlet Sump",
                "sample_time": "10:30",
            },
            follow_redirects=True,
        )
        expect("Create New Sample -> Sample Details", r)

        with app.app_context():
            user = User.query.filter_by(email=test_email).first()
            assert user is not None, "Registered user was not saved in MySQL!"
            from models import Facility, Sample
            fac = Facility.query.filter_by(user_id=user.user_id).first()
            sample = Sample.query.filter_by(facility_id=fac.facility_id, sample_code="QA-TEST-001").first()
            assert sample is not None, "Sample was not saved in MySQL!"
            sid = sample.sample_id

        # Enter Water Quality -> ML Results
        r = client.post(
            f"/samples/{sid}/water-quality",
            data={
                "val_pH": "7.2",
                "val_COD": "480",
                "val_BOD": "200",
                "val_TSS": "240",
                "val_TDS": "620",
                "val_NH3N": "28",
            },
            follow_redirects=True,
        )
        expect("Enter Water Quality -> ML Results & SHAP", r)

        # Treatment Planner & select scenario
        expect("Treatment Planner page", client.get(f"/samples/{sid}/treatment-planner"))
        r = client.post(
            f"/samples/{sid}/treatment-planner/select",
            data={"scenario_key": "tertiary"},
            follow_redirects=True,
        )
        expect("Select Scenario -> Post-Treatment form", r)

        # Post-treatment -> Reuse Assessment (intentionally leave NH3N blank to test Incomplete rule)
        r = client.post(
            f"/samples/{sid}/post-treatment",
            data={
                "post_pH": "7.1",
                "post_BOD": "8",
                "post_COD": "38",
                "post_TSS": "8",
                "post_TDS": "590",
                "post_NH3N": "",
            },
            follow_redirects=True,
        )
        expect("Post-Treatment -> Reuse Assessment", r)

        # Simulation Studio + /api/simulate
        expect("Simulation Studio page", client.get(f"/samples/{sid}/simulation"))
        r = client.post(
            "/api/simulate",
            json={
                "sample_id": sid,
                "treatment_category": "Tertiary",
                "treatment_type": "Sand-Carbon Filtration + Disinfection",
                "treatment_duration_hours": 10,
                "chemical_consumption_l": 60,
                "daily_water_volume_m3": 600,
            },
        )
        expect("Simulation API /api/simulate", r)

        # Sustainability Report & My Reports
        expect("Sustainability Report page", client.get(f"/samples/{sid}/report"))
        expect("My Reports page /reports", client.get("/reports"))

        # AI Assistant + /api/chat
        expect("AI Assistant page /assistant", client.get("/assistant"))
        r = client.post(
            "/api/chat",
            json={"question": "Compare all four treatment scenarios for my sample.", "sample_id": sid},
        )
        expect("Chatbot API /api/chat", r)

        # Module picker routes
        for target in ("ml-results", "treatment-planner", "simulation", "reuse-assessment"):
            expect(f"Picker route /go/{target}", client.get(f"/go/{target}"))

    except Exception as exc:
        print(f"  {FAIL} End-to-end exception: {exc}")
        ok = False
    finally:
        # Clean up temporary QA test user (cascades cleanly to facility, sample, reports, etc.)
        with app.app_context():
            temp_user = User.query.filter_by(email=test_email).first()
            if temp_user:
                db.session.delete(temp_user)
                db.session.commit()
                print(f"  {PASS} Cleaned up temporary test user from MySQL.")

    return ok


def check_scientific() -> bool:
    print("\n=== 4. SCIENTIFIC VALIDATION ===")
    ok = True

    # Unit conversion checks
    val_ms, unit_ms, _ = convert_value("EC", 2.5, "mS/cm")
    if val_ms == 2500.0 and unit_ms == "µS/cm":
        print(f"  {PASS} Unit conversion: 2.5 mS/cm == 2500 µS/cm")
    else:
        print(f"  {FAIL} Unit conversion EC failed: got {val_ms} {unit_ms}")
        ok = False

    val_g, unit_g, _ = convert_value("TDS", 1.2, "g/L")
    if val_g == 1200.0 and unit_g == "mg/L":
        print(f"  {PASS} Unit conversion: 1.2 g/L == 1200 mg/L")
    else:
        print(f"  {FAIL} Unit conversion TDS failed: got {val_g} {unit_g}")
        ok = False

    val_f, unit_f, _ = convert_value("Temperature", 68.0, "°F")
    if round(val_f, 2) == 20.0 and unit_f == "°C":
        print(f"  {PASS} Unit conversion: 68 °F == 20.0 °C")
    else:
        print(f"  {FAIL} Unit conversion Temp failed: got {val_f} {unit_f}")
        ok = False

    # Cross-parameter BOD > COD warning check
    _, warnings = validate_sample_measurements([
        {"parameter": "BOD", "value": 300.0, "qc_status": "ok", "qc_message": None},
        {"parameter": "COD", "value": 200.0, "qc_status": "ok", "qc_message": None},
    ])
    if any("BOD" in w and "COD" in w for w in warnings):
        print(f"  {PASS} Consistency rule catches BOD > COD.")
    else:
        print(f"  {FAIL} BOD > COD warning did not trigger.")
        ok = False

    # Reuse assessment: missing NH3N must mark Toilet Flushing as incomplete (never pass!)
    if len(REUSE_APPLICATIONS) == 5:
        print(f"  {PASS} All 5 non-potable reuse categories configured.")
    else:
        print(f"  {FAIL} Expected 5 reuse categories, found {len(REUSE_APPLICATIONS)}")
        ok = False

    assessments = evaluate_reuse({"pH": 7.1, "BOD": 8, "COD": 38, "TSS": 8, "TDS": 590, "NH3N": None})
    tf = next(a for a in assessments if a["key"] == "toilet_flushing")
    if tf["status"] == "incomplete":
        print(f"  {PASS} Missing lab parameter marks Toilet Flushing as 'incomplete' (safe behavior).")
    else:
        print(f"  {FAIL} Expected 'incomplete' for missing NH3-N, got '{tf['status']}'.")
        ok = False

    # Removal efficiency formula check
    sample_in = {
        "pH": 7.2, "COD_mg_L": 400.0, "BOD_mg_L": 200.0,
        "TSS_mg_L": 200.0, "TDS_mg_L": 600.0, "Ammonia_Nitrogen_mg_L": 25.0,
        "Wastewater_Source": "Municipal", "Industry_Category": "Sewage Network",
        "Treatment_Category": "Secondary", "Treatment_Type": "Activated Sludge Process",
    }
    ml = predict_sample(sample_in)
    expected_bod_rem = round(max(0.0, min(100.0, (200.0 - ml["predictions"]["Treated_BOD_mg_L"]) / 200.0 * 100)), 1)
    if ml["removal_percentages"]["BOD_Removal_Pct"] == expected_bod_rem:
        print(f"  {PASS} BOD removal % formula exact ({expected_bod_rem}%).")
    else:
        print(f"  {FAIL} BOD removal % mismatch.")
        ok = False

    # Treatment planner recommendation check
    scenarios = compare_scenarios(sample_in)
    rec_count = sum(1 for s in scenarios if s.get("is_recommended"))
    if len(scenarios) == 4 and rec_count == 1:
        print(f"  {PASS} Treatment Planner compares 4 scenarios and picks 1 balanced recommendation.")
    else:
        print(f"  {FAIL} Treatment Planner check failed (scenarios={len(scenarios)}, recommended={rec_count}).")
        ok = False

    # RAG KB check
    stats = get_kb_stats()
    if stats["total_documents"] >= 70:
        print(f"  {PASS} RAG Knowledge Base loaded ({stats['total_documents']} docs across {len(stats['topics'])} topics).")
    else:
        print(f"  {WARN} RAG KB loaded {stats['total_documents']} docs.")

    # Quick hybrid chatbot check
    chat_res = build_rag_ml_response("What is the difference between BOD and COD?")
    if chat_res.get("route") in ("RAG", "HYBRID") and chat_res.get("answer"):
        print(f"  {PASS} Hybrid RAG+ML Chatbot responding cleanly (route={chat_res['route']}).")
    else:
        print(f"  {FAIL} Chatbot check failed.")
        ok = False

    return ok


def main():
    r1 = check_ml()
    r2 = check_database()
    r3 = check_end_to_end() if r2 else False
    r4 = check_scientific()

    print("\n=== FINAL SUMMARY ===")
    for name, passed in [
        ("1. ML Validation", r1),
        ("2. Database Testing", r2),
        ("3. End-to-End Testing", r3),
        ("4. Scientific Validation", r4),
    ]:
        print(f"  {PASS if passed else FAIL} {name}")


if __name__ == "__main__":
    main()
