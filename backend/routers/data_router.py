from __future__ import annotations

import io
from typing import Optional

import pandas as pd
from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Response, UploadFile
from sqlalchemy import desc
from sqlalchemy.orm import Session

from backend.config import SAMPLES_DATA_DIR, settings
from backend.database import get_db
from backend.ml.inference_service import inference_service
from backend.models_db import (
    Anomaly,
    DataDriftReport,
    DataUpload,
    Dataset,
    PredictionBatch,
    SensorReading,
    Zone,
)


router = APIRouter(tags=["Data & Intelligence"])


def _read_upload_csv(file: UploadFile, content: bytes) -> pd.DataFrame:
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Invalid file type. Only .csv files are supported.")
    if len(content) > settings.max_upload_mb * 1024 * 1024:
        raise HTTPException(status_code=400, detail=f"File exceeds {settings.max_upload_mb} MB limit.")
    try:
        return pd.read_csv(io.BytesIO(content))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to parse CSV: {exc}")


@router.post("/api/data/validate")
async def validate_data(
    model_id: str = Form(...),
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
):
    content = await file.read()
    df = _read_upload_csv(file, content)
    known_zones = [z.zone_code for z in db.query(Zone).all()] + [z.city for z in db.query(Zone).all()]
    res = inference_service.validate_upload(
        model_id=model_id,
        df=df,
        known_zones=list(set(known_zones)),
        file_name=file.filename or "upload.csv",
        file_size_bytes=len(content),
    )
    upload_rec = DataUpload(
        filename=file.filename or "upload.csv",
        model_id=model_id,
        file_size_bytes=len(content),
        row_count=res["row_count"],
        validation_status="valid" if res["is_valid"] else "invalid",
        validation_errors_json=res["errors"],
        columns_json=res["columns"],
    )
    db.add(upload_rec)
    db.commit()
    db.refresh(upload_rec)

    preview = df.head(10).fillna("").to_dict(orient="records")
    return {
        "upload_id": upload_rec.id,
        "validation": res,
        "preview_rows": preview,
    }


@router.post("/api/data/drift-check")
async def drift_check(
    model_id: str = Form(...),
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
):
    content = await file.read()
    df = _read_upload_csv(file, content)
    report = inference_service.check_drift(model_id=model_id, df=df)
    rec = DataDriftReport(
        batch_id=None,
        model_id=model_id,
        overall_status=report["overall_status"],
        drift_score=report["drift_score"],
        feature_drifts_json=report["feature_drifts"],
        warnings_json=report["warnings"],
    )
    db.add(rec)
    db.commit()
    return report


@router.get("/api/datasets")
def list_datasets(db: Session = Depends(get_db)):
    rows = db.query(Dataset).all()
    return {
        "datasets": [
            {
                "id": d.id,
                "slug": d.slug,
                "name": d.name,
                "domain": d.domain,
                "data_classification": d.data_classification,
                "source_name": d.source_name,
                "row_count": d.row_count,
                "column_count": d.column_count,
                "columns": d.columns_json,
                "date_start": d.date_start,
                "date_end": d.date_end,
                "summary_stats": d.summary_stats_json,
            }
            for d in rows
        ]
    }


@router.get("/api/zones")
def list_zones(db: Session = Depends(get_db)):
    zones = db.query(Zone).all()
    return {
        "zones": [
            {
                "id": z.id,
                "zone_code": z.zone_code,
                "zone_name": z.zone_name,
                "city": z.city,
                "street_type": z.street_type,
                "latitude": z.latitude,
                "longitude": z.longitude,
                "sensor_types": z.sensor_types_json,
                "latest_traffic": z.latest_traffic,
                "latest_aqi": z.latest_aqi,
                "latest_energy_kwh": z.latest_energy_kwh,
                "anomaly_count": z.anomaly_count,
                "predicted_condition": z.predicted_condition,
                "data_label": z.data_label,
                "updated_at": z.updated_at.isoformat() if z.updated_at else None,
            }
            for z in zones
        ]
    }


@router.get("/api/explorer")
def explore_sensor_readings(
    domain: Optional[str] = Query(default=None),
    zone_code: Optional[str] = Query(default=None),
    limit: int = Query(default=120, le=500),
    db: Session = Depends(get_db),
):
    q = db.query(SensorReading)
    if domain:
        q = q.filter(SensorReading.domain == domain)
    if zone_code:
        q = q.filter(SensorReading.zone_code == zone_code)
    rows = q.order_by(SensorReading.timestamp.asc()).limit(limit).all()
    return {
        "count": len(rows),
        "data_label": "Historical / Simulated Reference Data",
        "readings": [
            {
                "id": r.id,
                "dataset_slug": r.dataset_slug,
                "zone_code": r.zone_code,
                "timestamp": r.timestamp.isoformat(),
                "domain": r.domain,
                "traffic_value": r.traffic_value,
                "aqi_value": r.aqi_value,
                "energy_kwh": r.energy_kwh,
                "temperature_c": r.temperature_c,
                "metadata": r.metadata_json,
                "is_historical": r.is_historical,
            }
            for r in rows
        ],
    }


@router.get("/api/anomalies")
def list_anomalies(limit: int = Query(default=100, le=500), db: Session = Depends(get_db)):
    rows = db.query(Anomaly).order_by(desc(Anomaly.id)).limit(limit).all()
    return {
        "count": len(rows),
        "anomalies": [
            {
                "id": a.id,
                "batch_id": a.batch_id,
                "source": a.source,
                "zone_code": a.zone_code,
                "timestamp": a.timestamp,
                "sensor_id": a.sensor_id,
                "anomaly_score": a.anomaly_score,
                "severity": a.severity,
                "is_anomaly": a.is_anomaly,
                "features": a.features_json,
                "explanation": a.explanation,
                "created_at": a.created_at.isoformat() if a.created_at else None,
            }
            for a in rows
        ],
    }


@router.get("/api/samples/{model_id}")
def download_unseen_sample(model_id: str):
    path = SAMPLES_DATA_DIR / f"{model_id}_unseen_test_sample.csv"
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"Sample unseen CSV for '{model_id}' not found. Train models first.")
    return Response(
        content=path.read_text(encoding="utf-8"),
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="{model_id}_unseen_test_sample.csv"'},
    )


@router.get("/api/dashboard/summary")
def dashboard_summary(db: Session = Depends(get_db)):
    models_meta = inference_service.get_all_models_metadata()
    latest_batches = db.query(PredictionBatch).order_by(desc(PredictionBatch.created_at)).limit(8).all()
    zones = db.query(Zone).all()
    total_anomalies = db.query(Anomaly).count()
    datasets = db.query(Dataset).all()

    # Pull latest real prediction per domain if available, else real historical reference tail
    latest_by_model = {}
    for b in latest_batches:
        if b.model_id not in latest_by_model:
            latest_by_model[b.model_id] = {
                "batch_id": b.id,
                "model_version": b.model_version,
                "records_processed": b.records_processed,
                "drift_status": b.drift_status,
                "anomalies_detected": b.anomalies_detected,
                "summary": b.summary_json,
                "created_at": b.created_at.isoformat() if b.created_at else None,
                "source_label": "Prediction",
            }

    # Historical reference tails directly from sensor_readings
    def _latest_sensor_avg(domain_name: str, col: str):
        recs = (
            db.query(SensorReading)
            .filter(SensorReading.domain == domain_name)
            .order_by(desc(SensorReading.timestamp))
            .limit(24)
            .all()
        )
        vals = [getattr(r, col) for r in recs if getattr(r, col) is not None]
        if not vals:
            return None
        return round(sum(vals) / len(vals), 2)

    return {
        "data_provenance_notice": "Reference telemetry originates from Historical & Simulated Benchmark Datasets; predictions originate from trained ML models. Not connected to live municipal telemetry.",
        "models_loaded": sum(1 for m in models_meta if m.get("loaded")),
        "models_total": 4,
        "models": models_meta,
        "datasets": [
            {
                "slug": d.slug,
                "name": d.name,
                "classification": d.data_classification,
                "row_count": d.row_count,
            }
            for d in datasets
        ],
        "zones_count": len(zones),
        "active_anomalies_count": total_anomalies,
        "status_cards": {
            "traffic": {
                "historical_avg_vehicles": _latest_sensor_avg("traffic", "traffic_value"),
                "latest_prediction": latest_by_model.get("traffic"),
                "label": "Prediction" if "traffic" in latest_by_model else "Historical Reference",
            },
            "air_quality": {
                "historical_avg_aqi": _latest_sensor_avg("air_quality", "aqi_value"),
                "latest_prediction": latest_by_model.get("air_quality"),
                "label": "Prediction" if "air_quality" in latest_by_model else "Historical Reference",
            },
            "energy": {
                "historical_avg_kwh": _latest_sensor_avg("energy", "energy_kwh"),
                "latest_prediction": latest_by_model.get("energy"),
                "label": "Prediction" if "energy" in latest_by_model else "Historical Reference",
            },
            "anomaly": {
                "total_detected": total_anomalies,
                "latest_prediction": latest_by_model.get("anomaly"),
                "label": "ML Anomaly Scan",
            },
        },
        "recent_batches": [
            {
                "batch_id": b.id,
                "model_id": b.model_id,
                "model_version": b.model_version,
                "source_type": b.source_type,
                "records_processed": b.records_processed,
                "anomalies_detected": b.anomalies_detected,
                "drift_status": b.drift_status,
                "created_at": b.created_at.isoformat() if b.created_at else None,
            }
            for b in latest_batches
        ],
    }
