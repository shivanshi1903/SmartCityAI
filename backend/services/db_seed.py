from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any, Dict

import bcrypt
import pandas as pd
from sqlalchemy.orm import Session

from backend.config import MODELS_DIR, RAW_DATA_DIR, SAMPLES_DATA_DIR
from backend.ml.data_prep import (
    DATASET_REGISTRY,
    compute_aqi_from_pollutants,
    extract_dataset_zones,
    load_air_quality_raw,
    load_energy_raw,
    load_traffic_raw,
)
from backend.ml.inference_service import inference_service
from backend.models_db import (
    Anomaly,
    Dataset,
    ModelFeature,
    ModelMetric,
    ModelVersion,
    SensorReading,
    User,
    Zone,
)


def hash_password(password: str) -> str:
    return bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")


def verify_password(plain: str, hashed: str) -> bool:
    try:
        return bcrypt.checkpw(plain.encode("utf-8"), hashed.encode("utf-8"))
    except Exception:
        return False


def ensure_default_user(db: Session) -> User:
    user = db.query(User).filter(User.email == "analyst@smartcity.ai").first()
    if not user:
        user = User(
            email="analyst@smartcity.ai",
            full_name="Lead Urban Analyst",
            role="admin",
            hashed_password=hash_password("SmartCity2026!"),
            auth_provider="local",
            is_active=True,
        )
        db.add(user)
        db.commit()
        db.refresh(user)
    return user


def sync_datasets_and_zones(db: Session) -> None:
    """Register real Kaggle/Benchmark datasets and extracted zones into PostgreSQL/SQLite."""
    if db.query(Dataset).count() >= len(DATASET_REGISTRY) and db.query(Zone).count() > 0 and db.query(SensorReading).count() > 0:
        return
    loaders = {
        "metro_traffic": load_traffic_raw,
        "citypulse_air": load_air_quality_raw,
        "aissc_sensors": load_energy_raw,
    }
    loaded_cache: Dict[str, pd.DataFrame] = {}

    for slug, meta in DATASET_REGISTRY.items():
        path = RAW_DATA_DIR / meta["file_name"]
        if not path.exists():
            continue
        existing = db.query(Dataset).filter(Dataset.slug == slug).first()
        if existing:
            continue

        df = loaders[slug]()
        loaded_cache[slug] = df
        if slug == "citypulse_air":
            df = df.copy()
            df["aqi"] = compute_aqi_from_pollutants(
                df["particullate_matter"], df["ozone"], df["nitrogen_dioxide"], df["sulfure_dioxide"]
            )
            loaded_cache[slug] = df
        num_cols = df.select_dtypes(include="number").columns.tolist()
        stats = {
            c: {
                "mean": round(float(df[c].mean()), 3),
                "min": round(float(df[c].min()), 3),
                "max": round(float(df[c].max()), 3),
            }
            for c in num_cols[:8]
        }
        ds = Dataset(
            slug=slug,
            name=meta["name"],
            domain=meta["domain"],
            data_classification=meta["data_classification"],
            source_name=meta["source_name"],
            file_path=str(path),
            row_count=int(len(df)),
            column_count=int(len(df.columns)),
            columns_json=[c for c in df.columns if c != "dt"],
            date_start=str(df["date_time"].iloc[0]) if len(df) else None,
            date_end=str(df["date_time"].iloc[-1]) if len(df) else None,
            summary_stats_json=stats,
        )
        db.add(ds)

    db.commit()

    # Seed Zones directly from dataset coordinates & sensor IDs
    if db.query(Zone).count() == 0:
        for z in extract_dataset_zones():
            cond = "Reference Baseline"
            if z.get("latest_aqi") is not None:
                cond = f"AQI {z['latest_aqi']}"
            elif z.get("latest_traffic") is not None:
                cond = f"Avg {z['latest_traffic']:.0f} veh/h"
            elif z.get("latest_energy_kwh") is not None:
                cond = f"Avg {z['latest_energy_kwh']:.1f} kWh"

            db.add(
                Zone(
                    zone_code=z["zone_code"],
                    zone_name=z["zone_name"],
                    city=z["city"],
                    street_type=z.get("street_type"),
                    latitude=z.get("latitude"),
                    longitude=z.get("longitude"),
                    sensor_types_json=z.get("sensor_types", []),
                    latest_traffic=z.get("latest_traffic"),
                    latest_aqi=z.get("latest_aqi"),
                    latest_energy_kwh=z.get("latest_energy_kwh"),
                    anomaly_count=0,
                    predicted_condition=cond,
                    data_label=z.get("data_label", "Reference Data"),
                )
            )
        db.commit()

    # Seed recent sensor_readings snapshot (last 120 rows per domain) for Data Explorer & charts
    if db.query(SensorReading).count() == 0:
        _seed_sensor_readings_snapshot(db, loaded_cache)


def _seed_sensor_readings_snapshot(db: Session, loaded_cache: Dict[str, pd.DataFrame]) -> None:
    # Traffic tail
    if "metro_traffic" in loaded_cache or (RAW_DATA_DIR / DATASET_REGISTRY["metro_traffic"]["file_name"]).exists():
        tdf = (loaded_cache.get("metro_traffic") if "metro_traffic" in loaded_cache else load_traffic_raw()).tail(120)
        for _, r in tdf.iterrows():
            db.add(
                SensorReading(
                    dataset_slug="metro_traffic",
                    zone_code=str(r["zone"]),
                    timestamp=pd.to_datetime(r["date_time"]).to_pydatetime().replace(tzinfo=timezone.utc),
                    domain="traffic",
                    traffic_value=float(r["traffic_volume"]),
                    temperature_c=float(r["temp_c"]),
                    metadata_json={"weather": str(r["weather_main"]), "clouds": float(r["clouds_all"])},
                    is_historical=True,
                )
            )
    # Air Quality tail
    if "citypulse_air" in loaded_cache or (RAW_DATA_DIR / DATASET_REGISTRY["citypulse_air"]["file_name"]).exists():
        adf = (loaded_cache.get("citypulse_air") if "citypulse_air" in loaded_cache else load_air_quality_raw()).tail(120).copy()
        if "aqi" not in adf.columns:
            adf["aqi"] = compute_aqi_from_pollutants(
                adf["particullate_matter"], adf["ozone"], adf["nitrogen_dioxide"], adf["sulfure_dioxide"]
            )
        for _, r in adf.iterrows():
            db.add(
                SensorReading(
                    dataset_slug="citypulse_air",
                    zone_code=str(r["zone"]),
                    timestamp=pd.to_datetime(r["date_time"]).to_pydatetime().replace(tzinfo=timezone.utc),
                    domain="air_quality",
                    aqi_value=float(r["aqi"]),
                    metadata_json={"pm": float(r["particullate_matter"]), "o3": float(r["ozone"]), "no2": float(r["nitrogen_dioxide"])},
                    is_historical=True,
                )
            )
    # Energy tail
    if "aissc_sensors" in loaded_cache or (RAW_DATA_DIR / DATASET_REGISTRY["aissc_sensors"]["file_name"]).exists():
        edf_src = loaded_cache.get("aissc_sensors") if "aissc_sensors" in loaded_cache else load_energy_raw()
        edf = edf_src.groupby("zone").tail(80)
        for _, r in edf.iterrows():
            db.add(
                SensorReading(
                    dataset_slug="aissc_sensors",
                    zone_code=str(r["zone"]),
                    timestamp=pd.to_datetime(r["date_time"]).to_pydatetime().replace(tzinfo=timezone.utc),
                    domain="energy",
                    energy_kwh=float(r["energy_kwh"]),
                    metadata_json={"city": str(r["city"]), "street_type": str(r["street_type"])},
                    is_historical=True,
                )
            )
    db.commit()


def sync_models_to_db(db: Session) -> None:
    """Persist trained model metadata, metrics, features, and initial anomaly scan from model_metadata.json."""
    meta_path = MODELS_DIR / "model_metadata.json"
    if not meta_path.exists():
        return
    all_meta: Dict[str, Any] = json.loads(meta_path.read_text(encoding="utf-8"))

    for mid, meta in all_meta.items():
        # Deactivate older versions if version changed
        existing = (
            db.query(ModelVersion)
            .filter(ModelVersion.model_id == mid, ModelVersion.version == meta["version"])
            .first()
        )
        if existing:
            continue

        db.query(ModelVersion).filter(ModelVersion.model_id == mid).update({"is_active": False})
        mv = ModelVersion(
            model_id=mid,
            version=meta["version"],
            algorithm=meta["algorithm"],
            task_type=meta["task_type"],
            training_dataset=meta["training_dataset"],
            dataset_classification=meta["dataset_classification"],
            artifact_path=meta["artifact_path"],
            preprocessing_path=meta.get("preprocessing_path"),
            supported_horizons_json=meta.get("supported_horizons", []),
            training_rows=meta.get("training_rows", 0),
            validation_rows=meta.get("validation_rows", 0),
            test_rows=meta.get("test_rows", 0),
            is_active=True,
            trained_at=datetime.fromisoformat(meta["trained_at"]),
        )
        db.add(mv)
        db.flush()

        for cand in meta.get("candidate_comparison", []):
            for split_key, split_name in [("validation_metrics", "validation"), ("test_metrics", "test")]:
                for m_name, m_val in cand.get(split_key, {}).items():
                    db.add(
                        ModelMetric(
                            model_version_id=mv.id,
                            candidate_algorithm=cand["algorithm"],
                            split_name=split_name,
                            horizon_hours=1,
                            metric_name=m_name,
                            metric_value=float(m_val),
                            is_selected=bool(cand.get("selected", False)),
                        )
                    )

        for h_str, h_metrics in meta.get("horizon_metrics", {}).items():
            h_int = int(h_str.replace("h", ""))
            for m_name, m_val in h_metrics.items():
                db.add(
                    ModelMetric(
                        model_version_id=mv.id,
                        candidate_algorithm=meta["algorithm"],
                        split_name="test_horizon",
                        horizon_hours=h_int,
                        metric_name=m_name,
                        metric_value=float(m_val),
                        is_selected=True,
                    )
                )

        imp_map = {f["feature"]: float(f["importance"]) for f in meta.get("feature_importances", [])}
        for spec in meta.get("raw_schema", []):
            db.add(
                ModelFeature(
                    model_version_id=mv.id,
                    feature_name=spec["name"],
                    feature_role="raw_input",
                    data_type=spec.get("type", "float"),
                    required=bool(spec.get("required", True)),
                    importance=imp_map.get(spec["name"], 0.0),
                    min_value=spec.get("min"),
                    max_value=spec.get("max"),
                )
            )
        for feat in meta.get("engineered_features", []):
            if not any(s["name"] == feat for s in meta.get("raw_schema", [])):
                db.add(
                    ModelFeature(
                        model_version_id=mv.id,
                        feature_name=feat,
                        feature_role="engineered",
                        data_type="float",
                        required=False,
                        importance=imp_map.get(feat, 0.0),
                    )
                )

    db.commit()

    # Populate initial historical anomaly scan on unseen test sample using the saved anomaly model
    anom_sample = SAMPLES_DATA_DIR / "anomaly_unseen_test_sample.csv"
    if db.query(Anomaly).count() == 0 and inference_service.is_ready("anomaly") and anom_sample.exists():
        df_s = pd.read_csv(anom_sample)
        res = inference_service.predict_batch("anomaly", df_s, file_name="anomaly_unseen_test_sample.csv")
        zone_counts: Dict[str, int] = {}
        for a in res.get("anomalies", []):
            db.add(
                Anomaly(
                    batch_id=None,
                    source="historical_scan",
                    zone_code=a["zone_code"],
                    timestamp=a["timestamp"],
                    sensor_id=a["zone_code"],
                    anomaly_score=a["anomaly_score"],
                    severity=a["severity"],
                    is_anomaly=True,
                    features_json=a["features"],
                    explanation=a["explanation"],
                )
            )
            zone_counts[a["zone_code"]] = zone_counts.get(a["zone_code"], 0) + 1
        # Update zone anomaly_count cleanly where city matches zone
        for z_row in db.query(Zone).all():
            if z_row.city in zone_counts:
                z_row.anomaly_count = zone_counts[z_row.city]
        db.commit()
