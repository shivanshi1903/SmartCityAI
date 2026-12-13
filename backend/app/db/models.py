from __future__ import annotations

from datetime import datetime, timezone
from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    JSON,
    String,
    Text,
)
from sqlalchemy.orm import relationship

from app.db.session import Base


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)
    email = Column(String(255), unique=True, index=True, nullable=False)
    username = Column(String(120), unique=True, index=True, nullable=False)
    full_name = Column(String(200), nullable=False)
    hashed_password = Column(String(255), nullable=False)
    role = Column(String(50), default="analyst", nullable=False)
    is_active = Column(Boolean, default=True, nullable=False)
    created_at = Column(DateTime(timezone=True), default=utc_now, nullable=False)


class Dataset(Base):
    __tablename__ = "datasets"

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(150), unique=True, index=True, nullable=False)
    domain = Column(String(80), index=True, nullable=False)
    source_type = Column(String(60), nullable=False)  # Historical | Simulated | Reference Data
    source_name = Column(String(255), nullable=False)
    file_path = Column(String(500), nullable=False)
    row_count = Column(Integer, nullable=False)
    column_count = Column(Integer, nullable=False)
    schema_json = Column(JSON, nullable=False)
    date_range_start = Column(String(64), nullable=True)
    date_range_end = Column(String(64), nullable=True)
    created_at = Column(DateTime(timezone=True), default=utc_now, nullable=False)


class Zone(Base):
    __tablename__ = "zones"

    id = Column(Integer, primary_key=True, index=True)
    zone_code = Column(String(80), unique=True, index=True, nullable=False)
    zone_name = Column(String(160), nullable=False)
    city = Column(String(120), nullable=False)
    latitude = Column(Float, nullable=True)
    longitude = Column(Float, nullable=True)
    street_type = Column(String(120), nullable=True)
    nearby_service = Column(String(120), nullable=True)
    source_dataset = Column(String(150), nullable=False)
    metadata_json = Column(JSON, nullable=True)
    created_at = Column(DateTime(timezone=True), default=utc_now, nullable=False)


class SensorReading(Base):
    __tablename__ = "sensor_readings"

    id = Column(Integer, primary_key=True, index=True)
    dataset_id = Column(Integer, ForeignKey("datasets.id", ondelete="CASCADE"), nullable=False, index=True)
    zone_id = Column(Integer, ForeignKey("zones.id", ondelete="SET NULL"), nullable=True, index=True)
    timestamp = Column(DateTime(timezone=True), index=True, nullable=False)
    sensor_type = Column(String(80), index=True, nullable=False)
    traffic_density = Column(Float, nullable=True)
    aqi = Column(Float, nullable=True)
    energy_kwh = Column(Float, nullable=True)
    temperature = Column(Float, nullable=True)
    humidity = Column(Float, nullable=True)
    noise_db = Column(Float, nullable=True)
    waste_occupancy = Column(Float, nullable=True)
    extra_json = Column(JSON, nullable=True)
    is_historical = Column(Boolean, default=True, nullable=False)


class ModelVersion(Base):
    __tablename__ = "model_versions"

    id = Column(Integer, primary_key=True, index=True)
    model_key = Column(String(64), index=True, nullable=False)  # traffic | air_quality | energy | anomaly
    display_name = Column(String(150), nullable=False)
    task_type = Column(String(64), nullable=False)  # regression_forecast | regression_classification | anomaly_detection
    algorithm = Column(String(120), nullable=False)
    version = Column(String(64), nullable=False)
    dataset_id = Column(Integer, ForeignKey("datasets.id", ondelete="SET NULL"), nullable=True)
    training_dataset_name = Column(String(200), nullable=False)
    data_provenance_label = Column(String(80), nullable=False)
    artifact_path = Column(String(500), nullable=False)
    preprocessing_path = Column(String(500), nullable=False)
    supported_horizons_json = Column(JSON, nullable=False, default=list)
    is_active = Column(Boolean, default=True, nullable=False, index=True)
    trained_at = Column(DateTime(timezone=True), default=utc_now, nullable=False)
    notes = Column(Text, nullable=True)

    metrics = relationship("ModelMetric", back_populates="model_version", cascade="all, delete-orphan")
    features = relationship("ModelFeature", back_populates="model_version", cascade="all, delete-orphan")


class ModelMetric(Base):
    __tablename__ = "model_metrics"

    id = Column(Integer, primary_key=True, index=True)
    model_version_id = Column(Integer, ForeignKey("model_versions.id", ondelete="CASCADE"), nullable=False, index=True)
    split_name = Column(String(50), nullable=False)  # train | validation | test | cv
    horizon = Column(String(32), nullable=False, default="1h")
    metric_name = Column(String(64), nullable=False)
    metric_value = Column(Float, nullable=False)
    extra_json = Column(JSON, nullable=True)

    model_version = relationship("ModelVersion", back_populates="metrics")


class ModelFeature(Base):
    __tablename__ = "model_features"

    id = Column(Integer, primary_key=True, index=True)
    model_version_id = Column(Integer, ForeignKey("model_versions.id", ondelete="CASCADE"), nullable=False, index=True)
    feature_name = Column(String(120), nullable=False)
    raw_column_name = Column(String(120), nullable=False)
    data_type = Column(String(50), nullable=False)
    required = Column(Boolean, default=True, nullable=False)
    importance_score = Column(Float, nullable=True)
    description = Column(String(300), nullable=True)
    min_val = Column(Float, nullable=True)
    max_val = Column(Float, nullable=True)
    allowed_values_json = Column(JSON, nullable=True)

    model_version = relationship("ModelVersion", back_populates="features")


class DataUpload(Base):
    __tablename__ = "data_uploads"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id", ondelete="SET NULL"), nullable=True, index=True)
    filename = Column(String(255), nullable=False)
    file_size_bytes = Column(Integer, nullable=False)
    row_count = Column(Integer, nullable=False)
    domain = Column(String(64), nullable=False)
    validation_status = Column(String(40), nullable=False)
    validation_report_json = Column(JSON, nullable=False)
    columns_json = Column(JSON, nullable=False)
    uploaded_at = Column(DateTime(timezone=True), default=utc_now, nullable=False)


class PredictionBatch(Base):
    __tablename__ = "prediction_batches"

    id = Column(String(64), primary_key=True, index=True)
    upload_id = Column(Integer, ForeignKey("data_uploads.id", ondelete="SET NULL"), nullable=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id", ondelete="SET NULL"), nullable=True, index=True)
    model_version_id = Column(Integer, ForeignKey("model_versions.id", ondelete="SET NULL"), nullable=True, index=True)
    prediction_type = Column(String(64), index=True, nullable=False)
    horizon_hours = Column(Integer, nullable=False, default=1)
    records_processed = Column(Integer, nullable=False)
    avg_confidence = Column(Float, nullable=True)
    avg_predicted_value = Column(Float, nullable=True)
    anomaly_count = Column(Integer, default=0, nullable=False)
    status = Column(String(40), default="completed", nullable=False)
    summary_json = Column(JSON, nullable=False)
    created_at = Column(DateTime(timezone=True), default=utc_now, nullable=False)


class Prediction(Base):
    __tablename__ = "predictions"

    id = Column(Integer, primary_key=True, index=True)
    batch_id = Column(String(64), ForeignKey("prediction_batches.id", ondelete="CASCADE"), nullable=False, index=True)
    row_index = Column(Integer, nullable=False)
    timestamp = Column(String(64), nullable=True)
    zone_code = Column(String(80), nullable=True, index=True)
    input_json = Column(JSON, nullable=False)
    predicted_value = Column(Float, nullable=True)
    predicted_label = Column(String(80), nullable=True)
    lower_bound = Column(Float, nullable=True)
    upper_bound = Column(Float, nullable=True)
    confidence_score = Column(Float, nullable=True)
    risk_level = Column(String(40), nullable=True)
    is_anomaly = Column(Boolean, default=False, nullable=False)
    anomaly_score = Column(Float, nullable=True)


class ForecastResult(Base):
    __tablename__ = "forecast_results"

    id = Column(Integer, primary_key=True, index=True)
    batch_id = Column(String(64), ForeignKey("prediction_batches.id", ondelete="CASCADE"), nullable=False, index=True)
    zone_code = Column(String(80), nullable=True)
    forecast_timestamp = Column(String(64), nullable=False)
    horizon_hours = Column(Integer, nullable=False)
    historical_value = Column(Float, nullable=True)
    predicted_value = Column(Float, nullable=False)
    lower_bound = Column(Float, nullable=True)
    upper_bound = Column(Float, nullable=True)
    risk_level = Column(String(40), nullable=True)


class Anomaly(Base):
    __tablename__ = "anomalies"

    id = Column(Integer, primary_key=True, index=True)
    batch_id = Column(String(64), ForeignKey("prediction_batches.id", ondelete="CASCADE"), nullable=True, index=True)
    zone_code = Column(String(80), nullable=True, index=True)
    timestamp = Column(String(64), nullable=True)
    sensor_domain = Column(String(64), nullable=False)
    anomaly_score = Column(Float, nullable=False)
    severity = Column(String(32), nullable=False)
    observed_values_json = Column(JSON, nullable=False)
    explanation = Column(Text, nullable=True)
    detected_at = Column(DateTime(timezone=True), default=utc_now, nullable=False)


class DataDriftReport(Base):
    __tablename__ = "data_drift_reports"

    id = Column(Integer, primary_key=True, index=True)
    upload_id = Column(Integer, ForeignKey("data_uploads.id", ondelete="SET NULL"), nullable=True, index=True)
    model_version_id = Column(Integer, ForeignKey("model_versions.id", ondelete="SET NULL"), nullable=True, index=True)
    drift_status = Column(String(32), nullable=False)  # Low | Moderate | High
    overall_drift_score = Column(Float, nullable=False)
    feature_drifts_json = Column(JSON, nullable=False)
    missing_rate_delta = Column(Float, nullable=False)
    categorical_shifts_json = Column(JSON, nullable=False)
    time_frequency_report_json = Column(JSON, nullable=False)
    warnings_json = Column(JSON, nullable=False)
    created_at = Column(DateTime(timezone=True), default=utc_now, nullable=False)


class AuditLog(Base):
    __tablename__ = "audit_logs"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id", ondelete="SET NULL"), nullable=True, index=True)
    action = Column(String(120), nullable=False, index=True)
    resource_type = Column(String(80), nullable=False)
    resource_id = Column(String(120), nullable=True)
    details_json = Column(JSON, nullable=True)
    created_at = Column(DateTime(timezone=True), default=utc_now, nullable=False)
