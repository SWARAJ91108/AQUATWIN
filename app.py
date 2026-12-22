import os
from datetime import date, datetime
from functools import wraps

from flask import (
    Flask,
    flash,
    redirect,
    render_template,
    request,
    send_file,
    session,
    url_for,
)
from flask_login import (
    LoginManager,
    current_user,
    login_required,
    login_user,
    logout_user,
)
from sqlalchemy.orm import joinedload

from config import Config
from models import Facility, Report, ReuseAssessment, Sample, SampleMeasurement, ScenarioResult, TreatmentScenario, User, db
from services.analytics import build_dashboard_analytics
from services.chatbot_service import QUESTION_CATALOG, build_rag_ml_response
from services.ml_service import predict_sample
from services.reuse_rules import CRITERIA_VERSION, evaluate_reuse
from services.treatment_planner import compare_scenarios, load_scenario_benchmarks
from services.xai_service import explain_sample
from services.validation import (
    PARAMETERS,
    SUPPORTED_PARAMETERS,
    parse_samples_csv,
    validate_measurement,
    validate_sample_measurements,
)


def create_app(config_class=Config) -> Flask:
    app = Flask(__name__)
    app.config.from_object(config_class)

    db.init_app(app)

    login_manager = LoginManager()
    login_manager.login_view = "login"
    login_manager.login_message = "Please sign in to access AquaTwin."
    login_manager.login_message_category = "warning"
    login_manager.init_app(app)

    @login_manager.user_loader
    def load_user(user_id):
        return db.session.get(User, int(user_id))

    @app.cli.command("init-db")
    def init_db_command():
        """Create database tables in the configured MySQL database."""
        with app.app_context():
            db.create_all()
            print("AquaTwin database tables created successfully.")

    def _get_user_facilities():
        if not current_user.is_authenticated:
            return []
        return (
            Facility.query.filter_by(user_id=current_user.user_id)
            .order_by(Facility.created_at.asc())
            .all()
        )

    def _get_active_facility():
        facilities = _get_user_facilities()
        if not facilities:
            return None
        active_id = session.get("active_facility_id")
        if active_id:
            for fac in facilities:
                if fac.facility_id == active_id:
                    return fac
        session["active_facility_id"] = facilities[0].facility_id
        return facilities[0]

    @app.context_processor
    def inject_globals():
        return {
            "active_facility": _get_active_facility() if current_user.is_authenticated else None,
            "user_facilities": _get_user_facilities() if current_user.is_authenticated else [],
            "supported_parameters": SUPPORTED_PARAMETERS,
            "parameter_meta": PARAMETERS,
            "current_year": datetime.now().year,
        }

    def facility_required(fn):
        @wraps(fn)
        def wrapper(*args, **kwargs):
            if not _get_active_facility():
                flash(
                    "Please create a facility profile first to start recording water samples.",
                    "info",
                )
                return redirect(url_for("facilities"))
            return fn(*args, **kwargs)

        return wrapper

    # ------------------------------------------------------------------
    # Authentication
    # ------------------------------------------------------------------
    @app.route("/register", methods=["GET", "POST"])
    def register():
        if current_user.is_authenticated:
            return redirect(url_for("dashboard"))

        if request.method == "POST":
            name = request.form.get("name", "").strip()
            email = request.form.get("email", "").strip().lower()
            phone = request.form.get("phone", "").strip()
            organization_name = request.form.get("organization_name", "").strip() or None
            password = request.form.get("password", "")
            confirm = request.form.get("confirm_password", "")
            role = request.form.get("role", "").strip()

            allowed_roles = {"operator", "manager", "sustainability", "student", "researcher"}

            if not name or not email or not phone or not role or not password or not confirm:
                flash("Please fill in all required fields.", "danger")
                return render_template("register.html")

            if role not in allowed_roles:
                flash("Please select a valid role.", "danger")
                return render_template("register.html")

            if len(password) < 8:
                flash("Password must be at least 8 characters long.", "danger")
                return render_template("register.html")

            if password != confirm:
                flash("Passwords do not match.", "danger")
                return render_template("register.html")

            if User.query.filter_by(email=email).first():
                flash("An account with this email already exists.", "danger")
                return render_template("register.html")

            user = User(
                name=name,
                email=email,
                phone=phone,
                organization_name=organization_name,
                role=role,
            )
            user.set_password(password)
            db.session.add(user)
            db.session.commit()

            login_user(user)
            flash("Account created. Welcome to AquaTwin!", "success")
            return redirect(url_for("dashboard"))

        return render_template("register.html")

    @app.route("/login", methods=["GET", "POST"])
    def login():
        if current_user.is_authenticated:
            return redirect(url_for("dashboard"))

        if request.method == "POST":
            email = request.form.get("email", "").strip().lower()
            password = request.form.get("password", "")
            user = User.query.filter_by(email=email).first()

            if user and user.check_password(password):
                login_user(user)
                next_url = request.args.get("next")
                return redirect(next_url or url_for("dashboard"))

            flash("Invalid email or password.", "danger")

        return render_template("login.html")

    @app.route("/logout", methods=["POST"])
    @login_required
    def logout():
        session.pop("active_facility_id", None)
        logout_user()
        flash("You have been signed out.", "info")
        return redirect(url_for("login"))

    # ------------------------------------------------------------------
    # Facilities
    # ------------------------------------------------------------------
    @app.route("/facilities", methods=["GET", "POST"])
    @login_required
    def facilities():
        if request.method == "POST":
            org = request.form.get("organization_name", "").strip()
            fac_name = request.form.get("facility_name", "").strip()
            fac_type = request.form.get("facility_type", "").strip()
            location = request.form.get("location", "").strip()
            sampling_points = request.form.get("sampling_points", "").strip()

            if not org or not fac_name or not fac_type or not location:
                flash("Organization, facility name, type, and location are required.", "danger")
            else:
                fac = Facility(
                    user_id=current_user.user_id,
                    organization_name=org,
                    facility_name=fac_name,
                    facility_type=fac_type,
                    location=location,
                    sampling_points=sampling_points or None,
                )
                db.session.add(fac)
                db.session.commit()
                session["active_facility_id"] = fac.facility_id
                flash(f"Facility '{fac.facility_name}' saved and set as active.", "success")
                return redirect(url_for("dashboard"))

        all_facilities = _get_user_facilities()
        return render_template("facilities.html", facilities=all_facilities)

    @app.route("/facilities/select/<int:facility_id>", methods=["POST"])
    @login_required
    def select_facility(facility_id):
        fac = Facility.query.filter_by(
            facility_id=facility_id, user_id=current_user.user_id
        ).first_or_404()
        session["active_facility_id"] = fac.facility_id
        flash(f"Switched active facility to '{fac.facility_name}'.", "info")
        return redirect(request.referrer or url_for("dashboard"))

    # ------------------------------------------------------------------
    # Public Landing Page & Frontend Preview
    # ------------------------------------------------------------------
    @app.route("/")
    def landing():
        return render_template("landing.html")

    @app.route("/dashboard-preview")
    def dashboard_preview():
        return render_template("water_analysis.html")

    @app.route("/preview/dashboard")
    def preview_dashboard():
        return render_template(
            "dashboard.html",
            total_samples=24,
            completed_count=20,
            review_count=3,
            reuse_suitable_count=17,
            recent_samples=[],
            preview_user="Swaraj",
        )

    @app.route("/preview/new-sample")
    def preview_new_sample():
        return render_template("new_sample.html", today_iso=date.today().isoformat())

    @app.route("/preview/sample-details")
    def preview_sample_details():
        sample_stub = {
            "sample_id": 1,
            "sample_code": "STP-001",
            "sample_date": date.today(),
            "sampling_point": "Inlet Sump",
            "sample_stage": "raw",
            "status": "valid",
        }
        return render_template(
            "sample_details.html",
            sample=sample_stub,
            sample_time="10:30 AM",
            measurements=[],
        )

    @app.route("/preview/water-quality")
    def preview_water_quality():
        sample_stub = {
            "sample_id": 1,
            "sample_code": "STP-001",
            "sample_date": date.today(),
            "sampling_point": "Inlet Sump",
            "sample_stage": "raw",
            "status": "valid",
        }
        return render_template(
            "enter_water_quality.html",
            sample=sample_stub,
            existing={},
        )

    def _ensure_default_facility():
        fac = _get_active_facility()
        if fac:
            return fac
        fac = Facility(
            user_id=current_user.user_id,
            organization_name=current_user.organization_name or f"{current_user.name}'s Workspace",
            facility_name="Default STP Facility",
            facility_type="Municipal WWTP",
            location="Unspecified",
            sampling_points="Inlet Sump, Primary Clarifier, Aeration Tank, Secondary Clarifier, Final Outlet",
        )
        db.session.add(fac)
        db.session.commit()
        session["active_facility_id"] = fac.facility_id
        return fac

    def _extract_sample_time(sample):
        if sample.notes and "Time:" in sample.notes:
            for part in sample.notes.splitlines():
                if part.strip().startswith("Time:"):
                    return part.split("Time:", 1)[1].strip()
        return None

    # ------------------------------------------------------------------
    # Dashboard & Analytics (Phase 2)
    # ------------------------------------------------------------------
    @app.route("/dashboard")
    @login_required
    def dashboard():
        facility = _ensure_default_facility()

        samples = (
            Sample.query.options(joinedload(Sample.measurements))
            .filter_by(facility_id=facility.facility_id)
            .order_by(Sample.sample_date.desc(), Sample.sample_id.desc())
            .all()
        )
        total_samples = len(samples)
        completed_count = sum(1 for s in samples if s.measurements and s.status == "valid")
        review_count = sum(1 for s in samples if s.status == "needs_review")
        reuse_suitable_count = sum(
            1 for s in samples if s.measurements and s.status == "valid" and s.sample_stage == "post_treatment"
        )
        recent_samples = samples[:6]

        return render_template(
            "dashboard.html",
            total_samples=total_samples,
            completed_count=completed_count,
            review_count=review_count,
            reuse_suitable_count=reuse_suitable_count,
            recent_samples=recent_samples,
        )

    @app.route("/analytics")
    @login_required
    @facility_required
    def analytics_view():
        facility = _get_active_facility()
        samples = (
            Sample.query.options(joinedload(Sample.measurements))
            .filter_by(facility_id=facility.facility_id)
            .order_by(Sample.sample_date.asc(), Sample.sample_id.asc())
            .all()
        )
        analytics = build_dashboard_analytics(samples)
        return render_template("analytics.html", analytics=analytics)

    # ------------------------------------------------------------------
    # Water Samples (Phase 1)
    # ------------------------------------------------------------------
    @app.route("/samples")
    @login_required
    @facility_required
    def samples_list():
        facility = _get_active_facility()
        stage_filter = request.args.get("stage", "").strip()
        status_filter = request.args.get("status", "").strip()
        query_text = request.args.get("q", "").strip()

        q = Sample.query.options(joinedload(Sample.measurements)).filter_by(
            facility_id=facility.facility_id
        )
        if stage_filter in ("raw", "intermediate", "post_treatment"):
            q = q.filter_by(sample_stage=stage_filter)
        if status_filter in ("valid", "needs_review", "archived"):
            q = q.filter_by(status=status_filter)
        if query_text:
            like = f"%{query_text}%"
            q = q.filter(
                db.or_(
                    Sample.sample_code.ilike(like),
                    Sample.sampling_point.ilike(like),
                    Sample.source.ilike(like),
                )
            )

        samples = q.order_by(Sample.sample_date.desc(), Sample.sample_id.desc()).all()
        return render_template(
            "samples.html",
            samples=samples,
            stage_filter=stage_filter,
            status_filter=status_filter,
            query_text=query_text,
        )

    @app.route("/samples/new", methods=["GET", "POST"])
    @login_required
    def sample_new():
        facility = _ensure_default_facility()
        if request.method == "POST":
            sample_code = request.form.get("sample_code", "").strip()
            raw_date = request.form.get("sample_date", "").strip()
            sampling_point = request.form.get("sampling_point", "").strip()
            sample_time = request.form.get("sample_time", "").strip()

            if not sample_code or not raw_date or not sampling_point or not sample_time:
                flash("Please fill in Sample Name, Date, Sampling Point, and Time.", "danger")
                return render_template("new_sample.html", today_iso=date.today().isoformat())

            try:
                sample_date = datetime.strptime(raw_date, "%Y-%m-%d").date()
            except ValueError:
                flash("Please enter a valid date.", "danger")
                return render_template("new_sample.html", today_iso=date.today().isoformat())

            sample_stage = "post_treatment" if "outlet" in sampling_point.lower() else "raw"
            sample = Sample(
                facility_id=facility.facility_id,
                sample_code=sample_code,
                sample_date=sample_date,
                sampling_point=sampling_point,
                sample_stage=sample_stage,
                source="Manual entry",
                status="valid",
                notes=f"Time: {sample_time}",
            )
            db.session.add(sample)
            db.session.commit()
            flash(f"Sample '{sample.sample_code}' created as Draft.", "success")
            return redirect(url_for("sample_detail", sample_id=sample.sample_id))

        return render_template("new_sample.html", today_iso=date.today().isoformat())

    @app.route("/samples/<int:sample_id>/edit", methods=["GET", "POST"])
    @login_required
    @facility_required
    def sample_edit(sample_id):
        facility = _get_active_facility()
        sample = Sample.query.options(joinedload(Sample.measurements)).filter_by(
            sample_id=sample_id, facility_id=facility.facility_id
        ).first_or_404()
        if request.method == "POST":
            return _save_sample_from_form(facility, sample=sample)
        return render_template(
            "sample_form.html",
            sample=sample,
            existing_measurements=sample.measurement_map,
            today_iso=date.today().isoformat(),
        )

    def _save_sample_from_form(facility, sample=None):
        sample_code = request.form.get("sample_code", "").strip()
        raw_date = request.form.get("sample_date", "").strip()
        sampling_point = request.form.get("sampling_point", "").strip()
        sample_stage = request.form.get("sample_stage", "raw").strip()
        source = request.form.get("source", "Manual entry").strip() or "Manual entry"
        raw_flow = request.form.get("flow_volume_m3", "").strip()
        notes = request.form.get("notes", "").strip() or None

        if not sample_code or not raw_date or not sampling_point:
            flash("Sample code, collection date, and sampling point are required.", "danger")
            return render_template(
                "sample_form.html",
                sample=sample,
                existing_measurements=sample.measurement_map if sample else {},
                today_iso=date.today().isoformat(),
            )

        try:
            sample_date = datetime.strptime(raw_date, "%Y-%m-%d").date()
        except ValueError:
            flash("Please enter a valid date (YYYY-MM-DD).", "danger")
            return redirect(request.url)

        if sample_stage not in ("raw", "intermediate", "post_treatment"):
            sample_stage = "raw"

        flow_volume_m3 = None
        if raw_flow:
            try:
                flow_volume_m3 = float(raw_flow)
                if flow_volume_m3 < 0:
                    raise ValueError()
            except ValueError:
                flash("Flow volume (m³) must be a non-negative number.", "danger")
                return redirect(request.url)

        # Duplicate check for new sample
        if sample is None:
            dup = Sample.query.filter_by(
                facility_id=facility.facility_id,
                sample_code=sample_code,
            ).first()
            if dup:
                flash(
                    f"Warning: A sample with code '{sample_code}' already exists in this facility.",
                    "warning",
                )

        measurements = []
        validation_errors = []
        for param in SUPPORTED_PARAMETERS:
            raw_val = request.form.get(f"val_{param}", "").strip()
            if raw_val == "":
                continue
            raw_unit = request.form.get(f"unit_{param}", "").strip()
            method = request.form.get(f"method_{param}", "").strip()
            res = validate_measurement(param, raw_val, raw_unit, method)
            if not res["ok"]:
                validation_errors.append(res["error"])
            else:
                measurements.append(res)

        if validation_errors:
            for err in validation_errors:
                flash(err, "danger")
            return render_template(
                "sample_form.html",
                sample=sample,
                existing_measurements=sample.measurement_map if sample else {},
                today_iso=date.today().isoformat(),
            )

        if not measurements:
            flash("Enter at least one water-quality parameter measurement.", "danger")
            return render_template(
                "sample_form.html",
                sample=sample,
                existing_measurements=sample.measurement_map if sample else {},
                today_iso=date.today().isoformat(),
            )

        measurements, sample_warnings = validate_sample_measurements(measurements)
        has_flag = any(m["qc_status"] in ("warning", "error") for m in measurements)
        status = "needs_review" if has_flag else "valid"

        if sample is None:
            sample = Sample(
                facility_id=facility.facility_id,
                sample_code=sample_code,
                sample_date=sample_date,
                sampling_point=sampling_point,
                sample_stage=sample_stage,
                source=source,
                flow_volume_m3=flow_volume_m3,
                status=status,
                notes=notes,
            )
            db.session.add(sample)
            db.session.flush()
        else:
            sample.sample_code = sample_code
            sample.sample_date = sample_date
            sample.sampling_point = sampling_point
            sample.sample_stage = sample_stage
            sample.source = source
            sample.flow_volume_m3 = flow_volume_m3
            sample.status = status
            sample.notes = notes
            SampleMeasurement.query.filter_by(sample_id=sample.sample_id).delete()

        for m in measurements:
            db.session.add(
                SampleMeasurement(
                    sample_id=sample.sample_id,
                    parameter=m["parameter"],
                    value=m["value"],
                    unit=m["unit"],
                    original_value=m["original_value"],
                    original_unit=m["original_unit"],
                    method=m["method"],
                    qc_status=m["qc_status"],
                    qc_message=m["qc_message"],
                )
            )

        db.session.commit()

        for w in sample_warnings:
            flash(w, "warning")
        flash(f"Sample '{sample.sample_code}' saved.", "success")
        return redirect(url_for("sample_detail", sample_id=sample.sample_id))

    @app.route("/samples/<int:sample_id>")
    @login_required
    def sample_detail(sample_id):
        facility = _ensure_default_facility()
        sample = Sample.query.options(joinedload(Sample.measurements)).filter_by(
            sample_id=sample_id, facility_id=facility.facility_id
        ).first_or_404()
        ordered_measurements = sorted(
            sample.measurements,
            key=lambda m: (
                SUPPORTED_PARAMETERS.index(m.parameter)
                if m.parameter in SUPPORTED_PARAMETERS
                else 999
            ),
        )
        return render_template(
            "sample_details.html",
            sample=sample,
            sample_time=_extract_sample_time(sample),
            measurements=ordered_measurements,
        )

    @app.route("/samples/<int:sample_id>/water-quality", methods=["GET", "POST"])
    @login_required
    def sample_water_quality(sample_id):
        facility = _ensure_default_facility()
        sample = Sample.query.options(joinedload(Sample.measurements)).filter_by(
            sample_id=sample_id, facility_id=facility.facility_id
        ).first_or_404()

        wq_params = ["pH", "COD", "BOD", "TSS", "TDS", "NH3N"]

        if request.method == "POST":
            measurements = []
            errors = []
            for param in wq_params:
                raw_val = request.form.get(f"val_{param}", "").strip()
                if raw_val == "":
                    errors.append(f"{PARAMETERS[param]['label']} is required.")
                    continue
                res = validate_measurement(param, raw_val, PARAMETERS[param]["canonical_unit"])
                if not res["ok"]:
                    errors.append(res["error"])
                else:
                    measurements.append(res)

            if errors:
                for err in errors:
                    flash(err, "danger")
                return render_template(
                    "enter_water_quality.html",
                    sample=sample,
                    existing=sample.measurement_map,
                )

            measurements, sample_warnings = validate_sample_measurements(measurements)
            has_flag = any(m["qc_status"] in ("warning", "error") for m in measurements)
            sample.status = "needs_review" if has_flag else "valid"

            SampleMeasurement.query.filter_by(sample_id=sample.sample_id).delete()
            for m in measurements:
                db.session.add(
                    SampleMeasurement(
                        sample_id=sample.sample_id,
                        parameter=m["parameter"],
                        value=m["value"],
                        unit=m["unit"],
                        original_value=m["original_value"],
                        original_unit=m["original_unit"],
                        method=m["method"],
                        qc_status=m["qc_status"],
                        qc_message=m["qc_message"],
                    )
                )
            db.session.commit()

            for w in sample_warnings:
                flash(w, "warning")
            flash(f"Water quality parameters validated & saved for '{sample.sample_code}'.", "success")
            return redirect(url_for("sample_results", sample_id=sample.sample_id))

        return render_template(
            "enter_water_quality.html",
            sample=sample,
            existing=sample.measurement_map,
        )

    @app.route("/samples/<int:sample_id>/results")
    @login_required
    def sample_results(sample_id):
        facility = _ensure_default_facility()

        sample = Sample.query.options(
            joinedload(Sample.measurements)
        ).filter_by(
            sample_id=sample_id,
            facility_id=facility.facility_id
        ).first_or_404()

        # Get saved measurements
        measurements = sample.measurement_map

        def get_value(key):
            return float(measurements[key].value) if key in measurements else None

        # Prepare data for ML prediction
        input_data = {
            "pH": get_value("pH"),
            "COD_mg_L": get_value("COD"),
            "BOD_mg_L": get_value("BOD"),
            "TSS_mg_L": get_value("TSS"),
            "TDS_mg_L": get_value("TDS"),
            "Ammonia_Nitrogen_mg_L": get_value("NH3N"),
            "Turbidity_NTU": get_value("Turbidity"),
            "Dissolved_Oxygen_mg_L": get_value("DO"),
            "Temperature_C": get_value("Temperature"),
            "Electrical_Conductivity_uS_cm": get_value("EC"),
            "Wastewater_Source": "Municipal",
            "Industry_Category": "Sewage Network",
            "Treatment_Category": "Secondary",
            "Treatment_Type": "Activated Sludge Process"
        }

        # Get ML predictions & SHAP explanations
        ml_output = predict_sample(input_data)
        xai_output = explain_sample(input_data)

        return render_template(
            "results_dashboard.html",
            sample=sample,
            input_data=input_data,
            ml_output=ml_output,
            xai_output=xai_output,
        )

    def _build_sample_ml_input(sample):
        measurements = sample.measurement_map

        def get_value(key):
            return float(measurements[key].value) if key in measurements else None

        return {
            "pH": get_value("pH"),
            "COD_mg_L": get_value("COD"),
            "BOD_mg_L": get_value("BOD"),
            "TSS_mg_L": get_value("TSS"),
            "TDS_mg_L": get_value("TDS"),
            "Ammonia_Nitrogen_mg_L": get_value("NH3N"),
            "Turbidity_NTU": get_value("Turbidity"),
            "Dissolved_Oxygen_mg_L": get_value("DO"),
            "Temperature_C": get_value("Temperature"),
            "Electrical_Conductivity_uS_cm": get_value("EC"),
            "Wastewater_Source": "Municipal",
            "Industry_Category": "Sewage Network",
            "Treatment_Category": "Secondary",
            "Treatment_Type": "Activated Sludge Process",
        }

    @app.route("/samples/<int:sample_id>/treatment-planner")
    @login_required
    def treatment_planner(sample_id):
        facility = _ensure_default_facility()
        sample = Sample.query.options(joinedload(Sample.measurements)).filter_by(
            sample_id=sample_id, facility_id=facility.facility_id
        ).first_or_404()

        base_input = _build_sample_ml_input(sample)
        scenarios = compare_scenarios(base_input)

        return render_template(
            "treatment_planner.html",
            sample=sample,
            scenarios=scenarios,
        )

    @app.route("/samples/<int:sample_id>/treatment-planner/select", methods=["POST"])
    @login_required
    def select_treatment_scenario(sample_id):
        facility = _ensure_default_facility()
        sample = Sample.query.options(joinedload(Sample.measurements)).filter_by(
            sample_id=sample_id, facility_id=facility.facility_id
        ).first_or_404()

        scenario_key = request.form.get("scenario_key", "").strip()
        base_input = _build_sample_ml_input(sample)
        scenarios = compare_scenarios(base_input)
        chosen = next((s for s in scenarios if s["key"] == scenario_key), None)

        if not chosen:
            flash("Invalid treatment scenario selected.", "danger")
            return redirect(url_for("treatment_planner", sample_id=sample.sample_id))

        scenario_row = TreatmentScenario(
            facility_id=facility.facility_id,
            scenario_name=f"{sample.sample_code} — {chosen['name']}",
            process_stages=[chosen["category"], chosen["type"]],
            assumptions_version="dataset-mean-v1",
        )
        db.session.add(scenario_row)
        db.session.flush()

        result_row = ScenarioResult(
            scenario_id=scenario_row.scenario_id,
            estimated_cost_per_m3=chosen["cost_per_m3"],
            estimated_energy_kwh_per_m3=chosen["energy_kwh_per_m3"],
            estimated_recovery_pct=chosen["recovery_pct"],
            predicted_values=chosen["predictions"],
        )
        db.session.add(result_row)
        db.session.commit()

        flash(
            f"Saved '{chosen['name']} ({chosen['type']})' to MySQL. Now enter measured post-treatment lab readings.",
            "success",
        )
        return redirect(url_for("post_treatment_entry", sample_id=sample.sample_id))

    @app.route("/samples/<int:sample_id>/post-treatment", methods=["GET", "POST"])
    @login_required
    def post_treatment_entry(sample_id):
        facility = _ensure_default_facility()
        sample = Sample.query.filter_by(
            sample_id=sample_id, facility_id=facility.facility_id
        ).first_or_404()

        post_params = ["pH", "BOD", "COD", "TSS", "TDS", "NH3N"]

        if request.method == "POST":
            measured = {}
            for p in post_params:
                raw_val = request.form.get(f"post_{p}", "").strip()
                if raw_val == "":
                    measured[p] = None
                else:
                    try:
                        measured[p] = float(raw_val)
                    except ValueError:
                        flash(f"Invalid numeric value for {p}.", "danger")
                        return render_template("post_treatment.html", sample=sample, existing={})

            assessments = evaluate_reuse(measured)

            # Save latest reuse assessment rows into MySQL
            ReuseAssessment.query.filter_by(sample_id=sample.sample_id).delete()
            for item in assessments:
                db.session.add(
                    ReuseAssessment(
                        sample_id=sample.sample_id,
                        reuse_type=item["name"],
                        criteria_version=item["criteria_version"],
                        assessment_status=item["status"],
                        details={"measured": measured, "checks": item["checks"]},
                    )
                )
            db.session.commit()

            flash("Post-treatment lab readings checked and saved to MySQL.", "success")
            return redirect(url_for("reuse_assessment_view", sample_id=sample.sample_id))

        # Pre-fill from most recent assessment if present
        existing = {}
        latest = (
            ReuseAssessment.query.filter_by(sample_id=sample.sample_id)
            .order_by(ReuseAssessment.assessed_at.desc())
            .first()
        )
        if latest and latest.details and "measured" in latest.details:
            for k, v in latest.details["measured"].items():
                if v is not None:
                    existing[k] = v

        return render_template("post_treatment.html", sample=sample, existing=existing)

    @app.route("/samples/<int:sample_id>/reuse-assessment")
    @login_required
    def reuse_assessment_view(sample_id):
        facility = _ensure_default_facility()
        sample = Sample.query.filter_by(
            sample_id=sample_id, facility_id=facility.facility_id
        ).first_or_404()

        rows = (
            ReuseAssessment.query.filter_by(sample_id=sample.sample_id)
            .order_by(ReuseAssessment.assessment_id.asc())
            .all()
        )
        if not rows:
            flash("Enter measured post-treatment lab readings first.", "info")
            return redirect(url_for("post_treatment_entry", sample_id=sample.sample_id))

        measured = rows[0].details.get("measured", {}) if rows[0].details else {}
        assessments = evaluate_reuse(measured)

        return render_template(
            "reuse_assessment.html",
            sample=sample,
            assessments=assessments,
            criteria_version=CRITERIA_VERSION,
        )

    @app.route("/samples/<int:sample_id>/report")
    @login_required
    def sustainability_report(sample_id):
        facility = _ensure_default_facility()
        sample = Sample.query.options(joinedload(Sample.measurements)).filter_by(
            sample_id=sample_id, facility_id=facility.facility_id
        ).first_or_404()

        base_input = _build_sample_ml_input(sample)
        ml_output = predict_sample(base_input)
        raw_map = {k: v.value for k, v in sample.measurement_map.items()}

        scenario = (
            TreatmentScenario.query.filter_by(facility_id=facility.facility_id)
            .order_by(TreatmentScenario.created_at.desc())
            .first()
        )
        scenario_result = None
        if scenario:
            scenario_result = (
                ScenarioResult.query.filter_by(scenario_id=scenario.scenario_id)
                .order_by(ScenarioResult.created_at.desc())
                .first()
            )

        freshwater_offset_m3 = None
        if (
            sample.flow_volume_m3 is not None
            and scenario_result
            and scenario_result.estimated_recovery_pct is not None
        ):
            freshwater_offset_m3 = round(
                float(sample.flow_volume_m3) * (float(scenario_result.estimated_recovery_pct) / 100.0),
                2,
            )

        reuse_rows = (
            ReuseAssessment.query.filter_by(sample_id=sample.sample_id)
            .order_by(ReuseAssessment.assessment_id.asc())
            .all()
        )

        # Record report in MySQL reports table (avoid duplicate spam for same sample)
        file_ref = url_for("sustainability_report", sample_id=sample.sample_id)
        report_row = (
            Report.query.filter_by(facility_id=facility.facility_id, file_reference=file_ref)
            .order_by(Report.generated_at.desc())
            .first()
        )
        if not report_row:
            report_row = Report(
                facility_id=facility.facility_id,
                report_type=f"Sustainability Summary ({sample.sample_code})",
                file_reference=file_ref,
            )
            db.session.add(report_row)
            db.session.commit()

        return render_template(
            "sustainability_report.html",
            sample=sample,
            facility=facility,
            raw_map=raw_map,
            ml_output=ml_output,
            scenario=scenario,
            scenario_result=scenario_result,
            freshwater_offset_m3=freshwater_offset_m3,
            reuse_rows=reuse_rows,
            report_row=report_row,
            generated_at=datetime.now(),
        )

    @app.route("/reports")
    @login_required
    def reports_list():
        facility = _ensure_default_facility()
        reports = (
            Report.query.filter_by(facility_id=facility.facility_id)
            .order_by(Report.generated_at.desc())
            .all()
        )
        return render_template("reports_list.html", reports=reports)

    # ------------------------------------------------------------------
    # AquaTwin AI Assistant Chatbot (All 50 Questions)
    # ------------------------------------------------------------------
    @app.route("/assistant")
    @login_required
    def assistant_page():
        facility = _ensure_default_facility()
        samples = (
            Sample.query.filter_by(facility_id=facility.facility_id)
            .order_by(Sample.sample_date.desc(), Sample.sample_id.desc())
            .all()
        )
        return render_template(
            "assistant.html",
            samples=samples,
            catalog=QUESTION_CATALOG,
        )

    @app.route("/api/chat", methods=["POST"])
    @login_required
    def api_chat():
        facility = _ensure_default_facility()
        payload = request.get_json(silent=True) or {}
        question = str(payload.get("question", "")).strip()
        raw_sample_id = payload.get("sample_id")

        if not question:
            return {"category": "AquaTwin Assistant", "answer": "Please enter a question."}, 400

        samples = (
            Sample.query.options(joinedload(Sample.measurements))
            .filter_by(facility_id=facility.facility_id)
            .order_by(Sample.sample_date.desc(), Sample.sample_id.desc())
            .all()
        )

        selected_sample = None
        prev_sample = None

        if raw_sample_id:
            try:
                sid = int(raw_sample_id)
                for idx, s in enumerate(samples):
                    if s.sample_id == sid:
                        selected_sample = s
                        if idx + 1 < len(samples):
                            prev_sample = samples[idx + 1]
                        break
            except (TypeError, ValueError):
                pass

        if selected_sample is None and samples:
            selected_sample = samples[0]
            if len(samples) > 1:
                prev_sample = samples[1]

        sample_ctx = None
        prev_ctx = None

        if selected_sample:
            raw_map = {k: float(v.value) for k, v in selected_sample.measurement_map.items()}
            post_row = (
                ReuseAssessment.query.filter_by(sample_id=selected_sample.sample_id)
                .order_by(ReuseAssessment.assessed_at.desc())
                .first()
            )
            post_map = post_row.details.get("measured", {}) if (post_row and post_row.details) else {}

            scen = (
                TreatmentScenario.query.filter_by(facility_id=facility.facility_id)
                .order_by(TreatmentScenario.created_at.desc())
                .first()
            )
            scen_info = None
            if scen:
                s_res = (
                    ScenarioResult.query.filter_by(scenario_id=scen.scenario_id)
                    .order_by(ScenarioResult.created_at.desc())
                    .first()
                )
                scen_info = {
                    "name": scen.scenario_name,
                    "cost_per_m3": s_res.estimated_cost_per_m3 if s_res else None,
                    "energy_kwh_per_m3": s_res.estimated_energy_kwh_per_m3 if s_res else None,
                    "recovery_pct": s_res.estimated_recovery_pct if s_res else None,
                    "predicted_values": s_res.predicted_values if s_res else {},
                }

            sample_ctx = {
                "sample_code": selected_sample.sample_code,
                "raw_map": raw_map,
                "post_map": post_map,
                "flow_volume_m3": selected_sample.flow_volume_m3,
                "selected_scenario": scen_info,
            }

        if prev_sample:
            prev_ctx = {
                "sample_code": prev_sample.sample_code,
                "raw_map": {k: float(v.value) for k, v in prev_sample.measurement_map.items()},
            }

        result = build_rag_ml_response(question, sample_ctx=sample_ctx, prev_sample_ctx=prev_ctx)
        return result

    # ------------------------------------------------------------------
    # Simulation Studio (ML-Based Digital Twin Prototype)
    # ------------------------------------------------------------------
    @app.route("/samples/<int:sample_id>/simulation")
    @login_required
    def simulation_studio(sample_id):
        facility = _ensure_default_facility()
        sample = Sample.query.options(joinedload(Sample.measurements)).filter_by(
            sample_id=sample_id, facility_id=facility.facility_id
        ).first_or_404()
        base_input = _build_sample_ml_input(sample)
        return render_template(
            "simulation_studio.html",
            sample=sample,
            base_input=base_input,
        )

    @app.route("/api/simulate", methods=["POST"])
    @login_required
    def api_simulate():
        facility = _ensure_default_facility()
        payload = request.get_json(silent=True) or {}
        sample_id = payload.get("sample_id")

        sample = Sample.query.options(joinedload(Sample.measurements)).filter_by(
            sample_id=sample_id, facility_id=facility.facility_id
        ).first_or_404()

        base_input = _build_sample_ml_input(sample)
        benchmarks = load_scenario_benchmarks()

        def _eval_sim(category, t_type, duration_h, chem_l, vol_m3):
            sim_in = dict(base_input)
            sim_in["Treatment_Category"] = category
            sim_in["Treatment_Type"] = t_type
            sim_in["Treatment_Duration_Hours"] = duration_h
            sim_in["Chemical_Consumption_L"] = chem_l
            sim_in["Daily_Water_Volume_m3"] = vol_m3

            ml_out = predict_sample(sim_in)
            bench = benchmarks.get(t_type, {})
            energy_per_m3 = bench.get("energy_kwh_per_m3")
            total_energy_day = (
                round(float(energy_per_m3) * float(vol_m3), 1)
                if energy_per_m3 is not None and vol_m3 is not None
                else None
            )
            return {
                "predictions": ml_out["predictions"],
                "removal_percentages": ml_out["removal_percentages"],
                "is_anomaly": ml_out["is_anomaly"],
                "cost_per_m3": bench.get("cost_per_m3"),
                "energy_kwh_per_m3": energy_per_m3,
                "recovery_pct": bench.get("recovery_pct"),
                "total_energy_day": total_energy_day,
            }

        baseline = _eval_sim(
            "Secondary", "Activated Sludge Process", 8.0, 50.0, 500.0
        )
        simulated = _eval_sim(
            str(payload.get("treatment_category", "Secondary")),
            str(payload.get("treatment_type", "Activated Sludge Process")),
            float(payload.get("treatment_duration_hours", 8.0)),
            float(payload.get("chemical_consumption_l", 50.0)),
            float(payload.get("daily_water_volume_m3", 500.0)),
        )

        return {"baseline": baseline, "simulated": simulated}

    @app.route("/samples/<int:sample_id>/delete", methods=["POST"])
    @login_required
    @facility_required
    def sample_delete(sample_id):
        facility = _get_active_facility()
        sample = Sample.query.filter_by(
            sample_id=sample_id, facility_id=facility.facility_id
        ).first_or_404()
        code = sample.sample_code
        db.session.delete(sample)
        db.session.commit()
        flash(f"Sample '{code}' deleted.", "info")
        return redirect(url_for("samples_list"))

    @app.route("/samples/upload", methods=["GET", "POST"])
    @login_required
    @facility_required
    def sample_upload():
        facility = _get_active_facility()
        report = None
        if request.method == "POST":
            uploaded = request.files.get("csv_file")
            source_label = request.form.get("source_label", "").strip() or "CSV import"
            if not uploaded or not uploaded.filename:
                flash("Please select a CSV file to upload.", "danger")
            elif not uploaded.filename.lower().endswith(".csv"):
                flash("Only .csv files are supported.", "danger")
            else:
                file_bytes = uploaded.read()
                report = parse_samples_csv(file_bytes, default_source=source_label)
                imported_count = 0
                existing_codes = {
                    row[0]
                    for row in db.session.query(Sample.sample_code)
                    .filter_by(facility_id=facility.facility_id)
                    .all()
                }
                for item in report["samples"]:
                    if item["sample_code"] in existing_codes:
                        report["warnings"].append(
                            f"Sample '{item['sample_code']}' already exists in this facility; imported as a duplicate entry for review."
                        )
                        item["status"] = "needs_review"

                    new_sample = Sample(
                        facility_id=facility.facility_id,
                        sample_code=item["sample_code"],
                        sample_date=item["sample_date"],
                        sampling_point=item["sampling_point"],
                        sample_stage=item["sample_stage"],
                        source=item["source"],
                        flow_volume_m3=item["flow_volume_m3"],
                        status=item["status"],
                        notes=item["notes"],
                    )
                    db.session.add(new_sample)
                    db.session.flush()
                    for m in item["measurements"]:
                        db.session.add(
                            SampleMeasurement(
                                sample_id=new_sample.sample_id,
                                parameter=m["parameter"],
                                value=m["value"],
                                unit=m["unit"],
                                original_value=m["original_value"],
                                original_unit=m["original_unit"],
                                method=m["method"],
                                qc_status=m["qc_status"],
                                qc_message=m["qc_message"],
                            )
                        )
                    imported_count += 1
                    existing_codes.add(item["sample_code"])

                if imported_count > 0:
                    db.session.commit()
                    flash(
                        f"Successfully imported {imported_count} sample(s) from '{uploaded.filename}'.",
                        "success",
                    )
                else:
                    db.session.rollback()
                    flash("No valid samples were imported. See validation details below.", "warning")

        return render_template("upload_csv.html", report=report)

    @app.route("/samples/template.csv")
    @login_required
    def download_template():
        template_path = os.path.join(app.root_path, "data", "sample_template.csv")
        return send_file(
            template_path,
            as_attachment=True,
            download_name="aquatwin_sample_template.csv",
            mimetype="text/csv",
        )

    # ------------------------------------------------------------------
    # Direct Sidebar Shortcuts (jump straight to latest sample's page)
    # ------------------------------------------------------------------
    def _latest_sample_for_nav():
        facility = _ensure_default_facility()
        return (
            Sample.query.filter_by(facility_id=facility.facility_id)
            .order_by(Sample.sample_date.desc(), Sample.sample_id.desc())
            .first()
        )

    @app.route("/go/<target>")
    @login_required
    def go_to_module(target):
        facility = _ensure_default_facility()
        meta_map = {
            "ml-results": {
                "endpoint": "sample_results",
                "title": "ML & SHAP Results",
                "subtitle": "Select which water sample you want to analyze with ML & SHAP.",
                "icon": "bi-cpu",
                "button": "View Results",
                "nav_key": "ml_results",
            },
            "treatment-planner": {
                "endpoint": "treatment_planner",
                "title": "Treatment Planner",
                "subtitle": "Select which water sample you want to compare treatment scenarios for.",
                "icon": "bi-layers",
                "button": "Open Planner",
                "nav_key": "treatment_planner",
            },
            "simulation": {
                "endpoint": "simulation_studio",
                "title": "Simulation Studio",
                "subtitle": "Select which water sample you want to simulate in the Digital Twin prototype.",
                "icon": "bi-sliders",
                "button": "Simulate",
                "nav_key": "simulation",
            },
            "reuse-assessment": {
                "endpoint": "reuse_assessment_view",
                "title": "Reuse Assessment",
                "subtitle": "Select which water sample you want to check for non-potable reuse suitability.",
                "icon": "bi-recycle",
                "button": "Check Reuse",
                "nav_key": "reuse_assessment",
            },
        }
        meta = meta_map.get(target)
        if not meta:
            return redirect(url_for("dashboard"))

        samples = (
            Sample.query.options(joinedload(Sample.measurements))
            .filter_by(facility_id=facility.facility_id)
            .order_by(Sample.sample_date.desc(), Sample.sample_id.desc())
            .all()
        )
        return render_template(
            "select_sample.html",
            samples=samples,
            target_endpoint=meta["endpoint"],
            page_title=meta["title"],
            page_subtitle=meta["subtitle"],
            page_icon=meta["icon"],
            button_label=meta["button"],
            nav_key=meta["nav_key"],
        )

    @app.route("/roadmap")
    @login_required
    def roadmap():
        return render_template("roadmap.html")

    return app


app = create_app()

if __name__ == "__main__":
    debug_mode = os.environ.get("FLASK_DEBUG", "false").lower() == "true"
    app.run(debug=debug_mode)
