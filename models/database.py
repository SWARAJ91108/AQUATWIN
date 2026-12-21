from datetime import datetime, timezone
from flask_login import UserMixin
from flask_sqlalchemy import SQLAlchemy
from werkzeug.security import check_password_hash, generate_password_hash

db = SQLAlchemy()


def _utcnow():
    return datetime.now(timezone.utc)


class User(UserMixin, db.Model):
    __tablename__ = "users"

    user_id = db.Column(db.Integer, primary_key=True, autoincrement=True)
    name = db.Column(db.String(120), nullable=False)
    email = db.Column(db.String(255), nullable=False, unique=True, index=True)
    phone = db.Column(db.String(30), nullable=False)
    organization_name = db.Column(db.String(180), nullable=True)
    password_hash = db.Column(db.String(255), nullable=False)
    role = db.Column(
        db.Enum(
            "operator",
            "manager",
            "sustainability",
            "student",
            "researcher",
            "admin",
            name="user_roles",
        ),
        nullable=False,
        default="operator",
    )
    created_at = db.Column(db.DateTime, nullable=False, default=_utcnow)

    facilities = db.relationship(
        "Facility",
        back_populates="owner",
        cascade="all, delete-orphan",
        lazy=True,
    )

    def get_id(self):
        return str(self.user_id)

    def set_password(self, raw_password: str) -> None:
        self.password_hash = generate_password_hash(raw_password)

    def check_password(self, raw_password: str) -> bool:
        return check_password_hash(self.password_hash, raw_password)


class Facility(db.Model):
    __tablename__ = "facilities"

    facility_id = db.Column(db.Integer, primary_key=True, autoincrement=True)
    user_id = db.Column(
        db.Integer,
        db.ForeignKey("users.user_id", ondelete="CASCADE"),
        nullable=False,
    )
    organization_name = db.Column(db.String(180), nullable=False)
    facility_name = db.Column(db.String(180), nullable=False)
    facility_type = db.Column(db.String(100), nullable=False)
    location = db.Column(db.String(180), nullable=False)
    sampling_points = db.Column(db.Text, nullable=True)
    created_at = db.Column(db.DateTime, nullable=False, default=_utcnow)

    owner = db.relationship("User", back_populates="facilities")
    samples = db.relationship(
        "Sample",
        back_populates="facility",
        cascade="all, delete-orphan",
        lazy=True,
    )
    treatment_scenarios = db.relationship(
        "TreatmentScenario",
        back_populates="facility",
        cascade="all, delete-orphan",
        lazy=True,
    )
    reports = db.relationship(
        "Report",
        back_populates="facility",
        cascade="all, delete-orphan",
        lazy=True,
    )

    @property
    def sampling_point_list(self):
        if not self.sampling_points:
            return []
        return [pt.strip() for pt in self.sampling_points.split(",") if pt.strip()]


class Sample(db.Model):
    __tablename__ = "samples"

    sample_id = db.Column(db.Integer, primary_key=True, autoincrement=True)
    facility_id = db.Column(
        db.Integer,
        db.ForeignKey("facilities.facility_id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    sample_code = db.Column(db.String(80), nullable=False)
    sample_date = db.Column(db.Date, nullable=False, index=True)
    sampling_point = db.Column(db.String(140), nullable=False)
    sample_stage = db.Column(
        db.Enum(
            "raw",
            "intermediate",
            "post_treatment",
            name="sample_stages",
        ),
        nullable=False,
        default="raw",
    )
    source = db.Column(db.String(180), nullable=False, default="Manual entry")
    flow_volume_m3 = db.Column(db.Float, nullable=True)
    status = db.Column(
        db.Enum("valid", "needs_review", "archived", name="sample_statuses"),
        nullable=False,
        default="valid",
    )
    notes = db.Column(db.Text, nullable=True)
    created_at = db.Column(db.DateTime, nullable=False, default=_utcnow)

    facility = db.relationship("Facility", back_populates="samples")
    measurements = db.relationship(
        "SampleMeasurement",
        back_populates="sample",
        cascade="all, delete-orphan",
        lazy=True,
    )
    reuse_assessments = db.relationship(
        "ReuseAssessment",
        back_populates="sample",
        cascade="all, delete-orphan",
        lazy=True,
    )

    @property
    def measurement_map(self):
        return {m.parameter: m for m in self.measurements}

    @property
    def warning_count(self):
        return sum(1 for m in self.measurements if m.qc_status in ("warning", "error"))


class SampleMeasurement(db.Model):
    __tablename__ = "sample_measurements"

    measurement_id = db.Column(db.Integer, primary_key=True, autoincrement=True)
    sample_id = db.Column(
        db.Integer,
        db.ForeignKey("samples.sample_id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    parameter = db.Column(db.String(64), nullable=False, index=True)
    value = db.Column(db.Float, nullable=False)
    unit = db.Column(db.String(32), nullable=False)
    original_value = db.Column(db.Float, nullable=True)
    original_unit = db.Column(db.String(32), nullable=True)
    method = db.Column(db.String(120), nullable=False, default="Unspecified")
    qc_status = db.Column(
        db.Enum("ok", "warning", "error", name="qc_statuses"),
        nullable=False,
        default="ok",
    )
    qc_message = db.Column(db.String(255), nullable=True)

    sample = db.relationship("Sample", back_populates="measurements")


class TreatmentScenario(db.Model):
    __tablename__ = "treatment_scenarios"

    scenario_id = db.Column(db.Integer, primary_key=True, autoincrement=True)
    facility_id = db.Column(
        db.Integer,
        db.ForeignKey("facilities.facility_id", ondelete="CASCADE"),
        nullable=False,
    )
    scenario_name = db.Column(db.String(160), nullable=False)
    process_stages = db.Column(db.JSON, nullable=False)
    assumptions_version = db.Column(
        db.String(64), nullable=False, default="v1.0-pending"
    )
    created_at = db.Column(db.DateTime, nullable=False, default=_utcnow)

    facility = db.relationship("Facility", back_populates="treatment_scenarios")
    results = db.relationship(
        "ScenarioResult",
        back_populates="scenario",
        cascade="all, delete-orphan",
        lazy=True,
    )


class ScenarioResult(db.Model):
    __tablename__ = "scenario_results"

    result_id = db.Column(db.Integer, primary_key=True, autoincrement=True)
    scenario_id = db.Column(
        db.Integer,
        db.ForeignKey("treatment_scenarios.scenario_id", ondelete="CASCADE"),
        nullable=False,
    )
    estimated_cost_per_m3 = db.Column(db.Float, nullable=True)
    estimated_energy_kwh_per_m3 = db.Column(db.Float, nullable=True)
    estimated_recovery_pct = db.Column(db.Float, nullable=True)
    predicted_values = db.Column(db.JSON, nullable=True)
    created_at = db.Column(db.DateTime, nullable=False, default=_utcnow)

    scenario = db.relationship("TreatmentScenario", back_populates="results")


class ReuseAssessment(db.Model):
    __tablename__ = "reuse_assessments"

    assessment_id = db.Column(db.Integer, primary_key=True, autoincrement=True)
    sample_id = db.Column(
        db.Integer,
        db.ForeignKey("samples.sample_id", ondelete="CASCADE"),
        nullable=False,
    )
    reuse_type = db.Column(db.String(120), nullable=False)
    criteria_version = db.Column(db.String(80), nullable=False)
    assessment_status = db.Column(
        db.Enum(
            "meets_configured_criteria",
            "fails_criteria",
            "incomplete",
            "not_assessed",
            name="assessment_statuses",
        ),
        nullable=False,
        default="not_assessed",
    )
    details = db.Column(db.JSON, nullable=True)
    assessed_at = db.Column(db.DateTime, nullable=False, default=_utcnow)

    sample = db.relationship("Sample", back_populates="reuse_assessments")


class Report(db.Model):
    __tablename__ = "reports"

    report_id = db.Column(db.Integer, primary_key=True, autoincrement=True)
    facility_id = db.Column(
        db.Integer,
        db.ForeignKey("facilities.facility_id", ondelete="CASCADE"),
        nullable=False,
    )
    report_type = db.Column(db.String(80), nullable=False)
    file_reference = db.Column(db.String(255), nullable=False)
    generated_at = db.Column(db.DateTime, nullable=False, default=_utcnow)

    facility = db.relationship("Facility", back_populates="reports")
