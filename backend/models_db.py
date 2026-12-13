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

from backend.database import Base


def utcnow():
    return datetime.now(timezone.utc)


class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)
    email = Column(String(255), unique=True, nullable=False, index=True)
    full_name = Column(String(255), nullable=False)
    role = Column(String(64), default="urban_analyst", nullable=False)
    hashed_password = Column(String(255), nullable=False)
    auth_provider = Column(String(64), default="local", nullable=False)
    is_active = Column(Boolean, default=True, nullable=False)
    created_at = Column(DateTime(timezone=True), default=utcnow, nullable=False)


class Dataset(Base):
    __tablename__ = "datasets"

    id = Column(Integer, primary_key=True, index=True)
    slug = Column(String(128), unique=True, nullable=False, index=True)
    name = Column(String(255), nullable=False)
    domain = Column(String(64), nullable=False)
    data_classification = Column(String(64), nullable=False)  # Historical | Simulated | Reference Data
    source_name = Column(String(255), nullable=False)
    file_path = Column(String(512), nullable=False)
    row_count = Column(Integer, default=0, nullable=False)
    column_count = Column(Integer, default=0, nullable=False)
    columns_json = Column(JSON, default=list, nullable=False)
    date_start = Column(String(64), nullable=True)
    date_end = Column(String(64), nullable=True)
    summary_stats_json = Column(JSON, default=dict, nullable=False)
    created_at = Column(DateTime(timezone=True), default=utcnow, nullable=False)


class DataUpload(Base):
    __tablename__ = "data_uploads"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=True)
    filename = Column(String(255), nullable=False)
    model_id = Column(String(64), nullable=False, index=True)
    file_size_bytes = Column(Integer, nullable=False)
    row_count = Column(Integer, nullable=False)
    validation_status = Column(String(64), nullable=False)  # valid | invalid
    validation_errors_json = Column(JSON, default=list, nullable=False)
    columns_json = Column(JSON, default=list, nullable=False)
    s3_uri = Column(String(512), nullable=True)
    created_at = Column(DateTime(timezone=True), default=utcnow, nullable=False)


class Zone(Base):
    __tablename__ = "zones"

    id = Column(Integer, primary_key=True, index=True)
    zone_code = Column(String(128), unique=True, nullable=False, index=True)
    zone_name = Column(String(255), nullable=False)
    city = Column(String(128), nullable=False)
    street_type = Column(String(128), nullable=True)
    latitude = Column(Float, nullable=True)
    longitude = Column(Float, nullable=True)
    sensor_types_json = Column(JSON, default=list, nullable=False)
    latest_traffic = Column(Float, nullable=True)
    latest_aqi = Column(Float, nullable=True)
    latest_energy_kwh = Column(Float, nullable=True)
    anomaly_count = Column(Integer, default=0, nullable=False)
    predicted_condition = Column(String(128), nullable=True)
    data_label = Column(String(64), default="Reference Data", nullable=False)
    updated_at = Column(DateTime(timezone=True), default=utcnow, onupdate=utcnow, nullable=False)


class SensorReading(Base):
    __tablename__ = "sensor_readings"

    id = Column(Integer, primary_key=True, index=True)
    dataset_slug = Column(String(128), nullable=False, index=True)
    zone_code = Column(String(128), nullable=False, index=True)
    timestamp = Column(DateTime(timezone=True), nullable=False, index=True)
    domain = Column(String(64), nullable=False, index=True)
    traffic_value = Column(Float, nullable=True)
    aqi_value = Column(Float, nullable=True)
    energy_kwh = Column(Float, nullable=True)
    temperature_c = Column(Float, nullable=True)
    humidity_pct = Column(Float, nullable=True)
    noise_db = Column(Float, nullable=True)
    metadata_json = Column(JSON, default=dict, nullable=False)
    is_historical = Column(Boolean, default=True, nullable=False)


class ModelVersion(Base):
    __tablename__ = "model_versions"

    id = Column(Integer, primary_key=True, index=True)
    model_id = Column(String(64), nullable=False, index=True)  # traffic | air_quality | energy | anomaly
    version = Column(String(64), nullable=False)
    algorithm = Column(String(128), nullable=False)
    task_type = Column(String(64), nullable=False)  # regression | classification | anomaly_detection
    training_dataset = Column(String(255), nullable=False)
    dataset_classification = Column(String(64), nullable=False)
    artifact_path = Column(String(512), nullable=False)
    preprocessing_path = Column(String(512), nullable=True)
    supported_horizons_json = Column(JSON, default=list, nullable=False)
    training_rows = Column(Integer, default=0, nullable=False)
    validation_rows = Column(Integer, default=0, nullable=False)
    test_rows = Column(Integer, default=0, nullable=False)
    is_active = Column(Boolean, default=True, nullable=False)
    trained_at = Column(DateTime(timezone=True), default=utcnow, nullable=False)

    metrics = relationship("ModelMetric", back_populates="model_version", cascade="all, delete-orphan")
    features = relationship("ModelFeature", back_populates="model_version", cascade="all, delete-orphan")


class ModelMetric(Base):
    __tablename__ = "model_metrics"

    id = Column(Integer, primary_key=True, index=True)
    model_version_id = Column(Integer, ForeignKey("model_versions.id"), nullable=False, index=True)
    candidate_algorithm = Column(String(128), nullable=False)
    split_name = Column(String(64), default="test", nullable=False)
    horizon_hours = Column(Integer, default=1, nullable=False)
    metric_name = Column(String(64), nullable=False)
    metric_value = Column(Float, nullable=False)
    is_selected = Column(Boolean, default=False, nullable=False)

    model_version = relationship("ModelVersion", back_populates="metrics")


class ModelFeature(Base):
    __tablename__ = "model_features"

    id = Column(Integer, primary_key=True, index=True)
    model_version_id = Column(Integer, ForeignKey("model_versions.id"), nullable=False, index=True)
    feature_name = Column(String(128), nullable=False)
    feature_role = Column(String(64), nullable=False)  # raw_input | engineered
    data_type = Column(String(64), nullable=False)
    required = Column(Boolean, default=True, nullable=False)
    importance = Column(Float, default=0.0, nullable=False)
    min_value = Column(Float, nullable=True)
    max_value = Column(Float, nullable=True)
    mean_value = Column(Float, nullable=True)

    model_version = relationship("ModelVersion", back_populates="features")


class PredictionBatch(Base):
    __tablename__ = "prediction_batches"

    id = Column(String(64), primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=True)
    upload_id = Column(Integer, ForeignKey("data_uploads.id"), nullable=True)
    model_id = Column(String(64), nullable=False, index=True)
    model_version = Column(String(64), nullable=False)
    source_type = Column(String(64), nullable=False)  # csv_upload | manual_single | sample_evaluation
    records_processed = Column(Integer, nullable=False)
    horizon_hours = Column(Integer, default=1, nullable=False)
    anomalies_detected = Column(Integer, default=0, nullable=False)
    avg_confidence_width = Column(Float, nullable=True)
    avg_error_metric = Column(Float, nullable=True)
    drift_status = Column(String(64), default="Low", nullable=False)
    summary_json = Column(JSON, default=dict, nullable=False)
    created_at = Column(DateTime(timezone=True), default=utcnow, nullable=False)

    predictions = relationship("Prediction", back_populates="batch", cascade="all, delete-orphan")
    forecasts = relationship("ForecastResult", back_populates="batch", cascade="all, delete-orphan")


class Prediction(Base):
    __tablename__ = "predictions"

    id = Column(Integer, primary_key=True, index=True)
    batch_id = Column(String(64), ForeignKey("prediction_batches.id"), nullable=False, index=True)
    row_index = Column(Integer, nullable=False)
    timestamp = Column(String(64), nullable=True)
    zone_code = Column(String(128), nullable=True)
    actual_value = Column(Float, nullable=True)
    predicted_value = Column(Float, nullable=False)
    lower_bound = Column(Float, nullable=True)
    upper_bound = Column(Float, nullable=True)
    predicted_label = Column(String(128), nullable=True)
    risk_status = Column(String(64), nullable=True)
    payload_json = Column(JSON, default=dict, nullable=False)

    batch = relationship("PredictionBatch", back_populates="predictions")


class ForecastResult(Base):
    __tablename__ = "forecast_results"

    id = Column(Integer, primary_key=True, index=True)
    batch_id = Column(String(64), ForeignKey("prediction_batches.id"), nullable=False, index=True)
    domain = Column(String(64), nullable=False)
    horizon_hours = Column(Integer, nullable=False)
    forecast_timestamp = Column(String(64), nullable=True)
    zone_code = Column(String(128), nullable=True)
    predicted_value = Column(Float, nullable=False)
    lower_bound = Column(Float, nullable=True)
    upper_bound = Column(Float, nullable=True)
    condition_label = Column(String(128), nullable=True)

    batch = relationship("PredictionBatch", back_populates="forecasts")


class Anomaly(Base):
    __tablename__ = "anomalies"

    id = Column(Integer, primary_key=True, index=True)
    batch_id = Column(String(64), ForeignKey("prediction_batches.id"), nullable=True, index=True)
    source = Column(String(64), nullable=False)  # inference_batch | historical_scan
    zone_code = Column(String(128), nullable=True)
    timestamp = Column(String(64), nullable=True)
    sensor_id = Column(String(128), nullable=True)
    anomaly_score = Column(Float, nullable=False)
    severity = Column(String(64), nullable=False)
    is_anomaly = Column(Boolean, default=True, nullable=False)
    features_json = Column(JSON, default=dict, nullable=False)
    explanation = Column(Text, nullable=True)
    created_at = Column(DateTime(timezone=True), default=utcnow, nullable=False)


class DataDriftReport(Base):
    __tablename__ = "data_drift_reports"

    id = Column(Integer, primary_key=True, index=True)
    batch_id = Column(String(64), ForeignKey("prediction_batches.id"), nullable=True, index=True)
    model_id = Column(String(64), nullable=False, index=True)
    overall_status = Column(String(64), nullable=False)  # Low | Moderate | High
    drift_score = Column(Float, nullable=False)
    feature_drifts_json = Column(JSON, default=list, nullable=False)
    warnings_json = Column(JSON, default=list, nullable=False)
    created_at = Column(DateTime(timezone=True), default=utcnow, nullable=False)


class AuditLog(Base):
    __tablename__ = "audit_logs"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=True)
    action = Column(String(128), nullable=False)
    resource_type = Column(String(64), nullable=False)
    resource_id = Column(String(128), nullable=True)
    details_json = Column(JSON, default=dict, nullable=False)
    created_at = Column(DateTime(timezone=True), default=utcnow, nullable=False)
