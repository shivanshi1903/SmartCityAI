from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends
from pydantic import BaseModel
from sqlalchemy import desc
from sqlalchemy.orm import Session

from backend.config import settings
from backend.database import get_db
from backend.ml.inference_service import inference_service
from backend.models_db import AuditLog, DataDriftReport, PredictionBatch, Zone
from backend.services.ai_analyst import generate_grounded_explanation
from backend.services.aws_adapter import aws_adapter


router = APIRouter(tags=["Analyst, Reports & Settings"])


class AnalystRequest(BaseModel):
    question: str = "Explain the latest urban predictions, key drivers, and risk conditions."
    model_id: Optional[str] = None
    batch_id: Optional[str] = None


@router.post("/api/analyst/explain")
def explain_outputs(body: AnalystRequest, db: Session = Depends(get_db)):
    model_meta = None
    if body.model_id:
        model_meta = inference_service.get_model_metadata(body.model_id)

    batch_summary = None
    if body.batch_id:
        batch = db.query(PredictionBatch).filter(PredictionBatch.id == body.batch_id).first()
        if batch:
            s = batch.summary_json or {}
            batch_summary = {
                "batch_id": batch.id,
                "model_id": batch.model_id,
                "model_version": batch.model_version,
                "algorithm": s.get("algorithm"),
                "records_processed": batch.records_processed,
                "drift_status": batch.drift_status,
                "anomalies_detected": batch.anomalies_detected,
                "avg_prediction_error": batch.avg_error_metric,
                "target_unit": s.get("target_unit", ""),
                "forecast_points": s.get("forecast_points", []),
            }
            if not model_meta:
                model_meta = inference_service.get_model_metadata(batch.model_id)
    else:
        latest = db.query(PredictionBatch).order_by(desc(PredictionBatch.created_at)).first()
        if latest:
            s = latest.summary_json or {}
            batch_summary = {
                "batch_id": latest.id,
                "model_id": latest.model_id,
                "model_version": latest.model_version,
                "algorithm": s.get("algorithm"),
                "records_processed": latest.records_processed,
                "drift_status": latest.drift_status,
                "anomalies_detected": latest.anomalies_detected,
                "avg_prediction_error": latest.avg_error_metric,
                "target_unit": s.get("target_unit", ""),
                "forecast_points": s.get("forecast_points", []),
            }
            if not model_meta:
                model_meta = inference_service.get_model_metadata(latest.model_id)

    zones = [
        {
            "zone_code": z.zone_code,
            "city": z.city,
            "latest_traffic": z.latest_traffic,
            "latest_aqi": z.latest_aqi,
            "latest_energy_kwh": z.latest_energy_kwh,
            "anomaly_count": z.anomaly_count,
        }
        for z in db.query(Zone).limit(8).all()
    ]

    result = generate_grounded_explanation(
        question=body.question,
        model_metadata=model_meta,
        batch_summary=batch_summary,
        zones=zones,
    )
    return {
        "question": body.question,
        "batch_id": batch_summary.get("batch_id") if batch_summary else None,
        "model_id": model_meta.get("model_id") if model_meta else None,
        **result,
    }


@router.get("/api/reports")
def list_reports(db: Session = Depends(get_db)):
    batches = db.query(PredictionBatch).order_by(desc(PredictionBatch.created_at)).limit(30).all()
    drifts = db.query(DataDriftReport).order_by(desc(DataDriftReport.created_at)).limit(20).all()
    return {
        "prediction_reports": [
            {
                "batch_id": b.id,
                "model_id": b.model_id,
                "model_version": b.model_version,
                "source_type": b.source_type,
                "records_processed": b.records_processed,
                "horizon_hours": b.horizon_hours,
                "anomalies_detected": b.anomalies_detected,
                "avg_error_metric": b.avg_error_metric,
                "drift_status": b.drift_status,
                "created_at": b.created_at.isoformat() if b.created_at else None,
            }
            for b in batches
        ],
        "drift_reports": [
            {
                "id": d.id,
                "batch_id": d.batch_id,
                "model_id": d.model_id,
                "overall_status": d.overall_status,
                "drift_score": d.drift_score,
                "warnings": d.warnings_json,
                "created_at": d.created_at.isoformat() if d.created_at else None,
            }
            for d in drifts
        ],
    }


@router.get("/api/settings/status")
def system_settings_status(db: Session = Depends(get_db)):
    audit = db.query(AuditLog).order_by(desc(AuditLog.created_at)).limit(15).all()
    return {
        "app_name": settings.app_name,
        "app_version": settings.app_version,
        "environment": settings.environment,
        "database": {
            "engine": "PostgreSQL" if settings.is_postgres else "SQLite (Local Fallback — Configure DATABASE_URL for AWS RDS PostgreSQL)",
            "is_postgres": settings.is_postgres,
        },
        "models_loaded": {mid: inference_service.is_ready(mid) for mid in ["traffic", "air_quality", "energy", "anomaly"]},
        "aws": aws_adapter.status(),
        "recent_audit_logs": [
            {
                "id": a.id,
                "action": a.action,
                "resource_type": a.resource_type,
                "resource_id": a.resource_id,
                "details": a.details_json,
                "created_at": a.created_at.isoformat() if a.created_at else None,
            }
            for a in audit
        ],
    }
