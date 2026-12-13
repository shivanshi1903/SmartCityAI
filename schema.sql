-- SmartCity AI PostgreSQL 16 Schema (AWS RDS / Docker PostgreSQL)

CREATE TABLE IF NOT EXISTS users (
    id SERIAL PRIMARY KEY,
    email VARCHAR(255) UNIQUE NOT NULL,
    full_name VARCHAR(255) NOT NULL,
    role VARCHAR(64) NOT NULL DEFAULT 'urban_analyst',
    hashed_password VARCHAR(255) NOT NULL,
    auth_provider VARCHAR(64) NOT NULL DEFAULT 'local',
    is_active BOOLEAN NOT NULL DEFAULT TRUE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS datasets (
    id SERIAL PRIMARY KEY,
    slug VARCHAR(128) UNIQUE NOT NULL,
    name VARCHAR(255) NOT NULL,
    domain VARCHAR(64) NOT NULL,
    data_classification VARCHAR(64) NOT NULL,
    source_name VARCHAR(255) NOT NULL,
    file_path VARCHAR(512) NOT NULL,
    row_count INTEGER NOT NULL DEFAULT 0,
    column_count INTEGER NOT NULL DEFAULT 0,
    columns_json JSONB NOT NULL DEFAULT '[]'::jsonb,
    date_start VARCHAR(64),
    date_end VARCHAR(64),
    summary_stats_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS data_uploads (
    id SERIAL PRIMARY KEY,
    user_id INTEGER REFERENCES users(id),
    filename VARCHAR(255) NOT NULL,
    model_id VARCHAR(64) NOT NULL,
    file_size_bytes INTEGER NOT NULL,
    row_count INTEGER NOT NULL,
    validation_status VARCHAR(64) NOT NULL,
    validation_errors_json JSONB NOT NULL DEFAULT '[]'::jsonb,
    columns_json JSONB NOT NULL DEFAULT '[]'::jsonb,
    s3_uri VARCHAR(512),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS zones (
    id SERIAL PRIMARY KEY,
    zone_code VARCHAR(128) UNIQUE NOT NULL,
    zone_name VARCHAR(255) NOT NULL,
    city VARCHAR(128) NOT NULL,
    street_type VARCHAR(128),
    latitude DOUBLE PRECISION,
    longitude DOUBLE PRECISION,
    sensor_types_json JSONB NOT NULL DEFAULT '[]'::jsonb,
    latest_traffic DOUBLE PRECISION,
    latest_aqi DOUBLE PRECISION,
    latest_energy_kwh DOUBLE PRECISION,
    anomaly_count INTEGER NOT NULL DEFAULT 0,
    predicted_condition VARCHAR(128),
    data_label VARCHAR(64) NOT NULL DEFAULT 'Reference Data',
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS sensor_readings (
    id SERIAL PRIMARY KEY,
    dataset_slug VARCHAR(128) NOT NULL,
    zone_code VARCHAR(128) NOT NULL,
    timestamp TIMESTAMPTZ NOT NULL,
    domain VARCHAR(64) NOT NULL,
    traffic_value DOUBLE PRECISION,
    aqi_value DOUBLE PRECISION,
    energy_kwh DOUBLE PRECISION,
    temperature_c DOUBLE PRECISION,
    humidity_pct DOUBLE PRECISION,
    noise_db DOUBLE PRECISION,
    metadata_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    is_historical BOOLEAN NOT NULL DEFAULT TRUE
);

CREATE TABLE IF NOT EXISTS model_versions (
    id SERIAL PRIMARY KEY,
    model_id VARCHAR(64) NOT NULL,
    version VARCHAR(64) NOT NULL,
    algorithm VARCHAR(128) NOT NULL,
    task_type VARCHAR(64) NOT NULL,
    training_dataset VARCHAR(255) NOT NULL,
    dataset_classification VARCHAR(64) NOT NULL,
    artifact_path VARCHAR(512) NOT NULL,
    preprocessing_path VARCHAR(512),
    supported_horizons_json JSONB NOT NULL DEFAULT '[]'::jsonb,
    training_rows INTEGER NOT NULL DEFAULT 0,
    validation_rows INTEGER NOT NULL DEFAULT 0,
    test_rows INTEGER NOT NULL DEFAULT 0,
    is_active BOOLEAN NOT NULL DEFAULT TRUE,
    trained_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS model_metrics (
    id SERIAL PRIMARY KEY,
    model_version_id INTEGER NOT NULL REFERENCES model_versions(id) ON DELETE CASCADE,
    candidate_algorithm VARCHAR(128) NOT NULL,
    split_name VARCHAR(64) NOT NULL DEFAULT 'test',
    horizon_hours INTEGER NOT NULL DEFAULT 1,
    metric_name VARCHAR(64) NOT NULL,
    metric_value DOUBLE PRECISION NOT NULL,
    is_selected BOOLEAN NOT NULL DEFAULT FALSE
);

CREATE TABLE IF NOT EXISTS model_features (
    id SERIAL PRIMARY KEY,
    model_version_id INTEGER NOT NULL REFERENCES model_versions(id) ON DELETE CASCADE,
    feature_name VARCHAR(128) NOT NULL,
    feature_role VARCHAR(64) NOT NULL,
    data_type VARCHAR(64) NOT NULL,
    required BOOLEAN NOT NULL DEFAULT TRUE,
    importance DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    min_value DOUBLE PRECISION,
    max_value DOUBLE PRECISION,
    mean_value DOUBLE PRECISION
);

CREATE TABLE IF NOT EXISTS prediction_batches (
    id VARCHAR(64) PRIMARY KEY,
    user_id INTEGER REFERENCES users(id),
    upload_id INTEGER REFERENCES data_uploads(id),
    model_id VARCHAR(64) NOT NULL,
    model_version VARCHAR(64) NOT NULL,
    source_type VARCHAR(64) NOT NULL,
    records_processed INTEGER NOT NULL,
    horizon_hours INTEGER NOT NULL DEFAULT 1,
    anomalies_detected INTEGER NOT NULL DEFAULT 0,
    avg_confidence_width DOUBLE PRECISION,
    avg_error_metric DOUBLE PRECISION,
    drift_status VARCHAR(64) NOT NULL DEFAULT 'Low',
    summary_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS predictions (
    id SERIAL PRIMARY KEY,
    batch_id VARCHAR(64) NOT NULL REFERENCES prediction_batches(id) ON DELETE CASCADE,
    row_index INTEGER NOT NULL,
    timestamp VARCHAR(64),
    zone_code VARCHAR(128),
    actual_value DOUBLE PRECISION,
    predicted_value DOUBLE PRECISION NOT NULL,
    lower_bound DOUBLE PRECISION,
    upper_bound DOUBLE PRECISION,
    predicted_label VARCHAR(128),
    risk_status VARCHAR(64),
    payload_json JSONB NOT NULL DEFAULT '{}'::jsonb
);

CREATE TABLE IF NOT EXISTS forecast_results (
    id SERIAL PRIMARY KEY,
    batch_id VARCHAR(64) NOT NULL REFERENCES prediction_batches(id) ON DELETE CASCADE,
    domain VARCHAR(64) NOT NULL,
    horizon_hours INTEGER NOT NULL,
    forecast_timestamp VARCHAR(64),
    zone_code VARCHAR(128),
    predicted_value DOUBLE PRECISION NOT NULL,
    lower_bound DOUBLE PRECISION,
    upper_bound DOUBLE PRECISION,
    condition_label VARCHAR(128)
);

CREATE TABLE IF NOT EXISTS anomalies (
    id SERIAL PRIMARY KEY,
    batch_id VARCHAR(64) REFERENCES prediction_batches(id) ON DELETE CASCADE,
    source VARCHAR(64) NOT NULL,
    zone_code VARCHAR(128),
    timestamp VARCHAR(64),
    sensor_id VARCHAR(128),
    anomaly_score DOUBLE PRECISION NOT NULL,
    severity VARCHAR(64) NOT NULL,
    is_anomaly BOOLEAN NOT NULL DEFAULT TRUE,
    features_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    explanation TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS data_drift_reports (
    id SERIAL PRIMARY KEY,
    batch_id VARCHAR(64) REFERENCES prediction_batches(id) ON DELETE CASCADE,
    model_id VARCHAR(64) NOT NULL,
    overall_status VARCHAR(64) NOT NULL,
    drift_score DOUBLE PRECISION NOT NULL,
    feature_drifts_json JSONB NOT NULL DEFAULT '[]'::jsonb,
    warnings_json JSONB NOT NULL DEFAULT '[]'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS audit_logs (
    id SERIAL PRIMARY KEY,
    user_id INTEGER REFERENCES users(id),
    action VARCHAR(128) NOT NULL,
    resource_type VARCHAR(64) NOT NULL,
    resource_id VARCHAR(128),
    details_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
