from __future__ import annotations

import io
from typing import Any, Dict, List, Optional

import pandas as pd
from fastapi import APIRouter, Body, Depends, File, Form, HTTPException, Request, Response, UploadFile
from pydantic import BaseModel
from sqlalchemy import desc
from sqlalchemy.orm import Session

from backend.config import settings
from backend.database import get_db
from backend.ml.inference_service import inference_service
from backend.models_db import (
    Anomaly,
    AuditLog,
    DataDriftReport,
    DataUpload,
    ForecastResult,
    Prediction,
    PredictionBatch,
    Zone,
)
from backend.services.aws_adapter import aws_adapter


router = APIRouter(tags=["Predictions"])


class SinglePredictionRequest(BaseModel):
    model_id: str
    horizon_hours: int = 1
    features: Dict[str, Any]


def _persist_batch_results(
    db: Session,
    res: Dict[str, Any],
    source_type: str,
    upload_id: Optional[int] = None,
) -> None:
    drift = res.get("drift_report", {})
    forecasts = res.get("forecast_points", [])
    preds = res.get("predictions", [])

    first_forecast = forecasts[0] if forecasts else {}
    summary_payload = {
        "algorithm": res["algorithm"],
        "target_unit": res.get("target_unit", ""),
        "first_forecast": first_forecast,
        "forecast_count": len(forecasts),
        "avg_prediction_error": res.get("avg_prediction_error"),
        "avg_interval_width": res.get("avg_interval_width"),
        "historical_series": res.get("historical_series", []),
        "forecast_points": forecasts,
        "feature_importances": res.get("feature_importances", []),
        "drift_report": drift,
    }

    batch = PredictionBatch(
        id=res["batch_id"],
        upload_id=upload_id,
        model_id=res["model_id"],
        model_version=res["model_version"],
        source_type=source_type,
        records_processed=res["records_processed"],
        horizon_hours=res.get("horizon_hours", 1),
        anomalies_detected=res.get("anomalies_detected", 0),
        avg_confidence_width=res.get("avg_interval_width"),
        avg_error_metric=res.get("avg_prediction_error"),
        drift_status=drift.get("overall_status", "Low"),
        summary_json=summary_payload,
    )
    db.add(batch)
    db.flush()

    for r in preds:
        db.add(
            Prediction(
                batch_id=res["batch_id"],
                row_index=r["row_index"],
                timestamp=r.get("timestamp", ""),
                zone_code=r.get("zone_code", ""),
                actual_value=r.get("actual_value"),
                predicted_value=r["predicted_value"],
                lower_bound=r.get("lower_bound"),
                upper_bound=r.get("upper_bound"),
                predicted_label=r.get("predicted_label"),
                risk_status=r.get("risk_status"),
                payload_json=r.get("extra", {}),
            )
        )

    for f in forecasts:
        db.add(
            ForecastResult(
                batch_id=res["batch_id"],
                domain=res["model_id"],
                horizon_hours=f["horizon_hours"],
                forecast_timestamp=f.get("forecast_timestamp"),
                zone_code=f.get("zone_code"),
                predicted_value=f["predicted_value"],
                lower_bound=f.get("lower_bound"),
                upper_bound=f.get("upper_bound"),
                condition_label=f.get("condition_label"),
            )
        )

    for a in res.get("anomalies", []):
        db.add(
            Anomaly(
                batch_id=res["batch_id"],
                source="inference_batch",
                zone_code=a.get("zone_code"),
                timestamp=a.get("timestamp"),
                sensor_id=a.get("zone_code"),
                anomaly_score=a["anomaly_score"],
                severity=a["severity"],
                is_anomaly=True,
                features_json=a.get("features", {}),
                explanation=a.get("explanation"),
            )
        )

    if drift:
        db.add(
            DataDriftReport(
                batch_id=res["batch_id"],
                model_id=res["model_id"],
                overall_status=drift.get("overall_status", "Low"),
                drift_score=float(drift.get("drift_score", 0.0)),
                feature_drifts_json=drift.get("feature_drifts", []),
                warnings_json=drift.get("warnings", []),
            )
        )

    # Update matching zone snapshot if applicable
    if forecasts:
        z_code = forecasts[0].get("zone_code")
        z_row = db.query(Zone).filter((Zone.zone_code == z_code) | (Zone.city == z_code)).first()
        if z_row:
            if res["model_id"] == "traffic":
                z_row.latest_traffic = forecasts[0]["predicted_value"]
            elif res["model_id"] == "air_quality":
                z_row.latest_aqi = forecasts[0]["predicted_value"]
            elif res["model_id"] == "energy":
                z_row.latest_energy_kwh = forecasts[0]["predicted_value"]
            z_row.predicted_condition = f"Predicted: {forecasts[0].get('condition_label', '')}"

    db.add(
        AuditLog(
            action="PREDICTION_EXECUTED",
            resource_type="prediction_batch",
            resource_id=res["batch_id"],
            details_json={"model_id": res["model_id"], "records": res["records_processed"]},
        )
    )
    db.commit()
    aws_adapter.publish_cloudwatch_metric("PredictionsProcessed", float(res["records_processed"]))


async def _run_csv_upload_prediction(
    model_id: str,
    horizon_hours: int,
    file: UploadFile,
    db: Session,
) -> Dict[str, Any]:
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Unsupported file type. Only .csv files are accepted.")
    content = await file.read()
    if len(content) > settings.max_upload_mb * 1024 * 1024:
        raise HTTPException(status_code=400, detail=f"File exceeds {settings.max_upload_mb} MB limit.")
    try:
        df = pd.read_csv(io.BytesIO(content))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid CSV file: {exc}")

    known_zones = list({z.zone_code for z in db.query(Zone).all()} | {z.city for z in db.query(Zone).all()})

    try:
        res = inference_service.predict_batch(
            model_id=model_id,
            df=df,
            horizon_hours=horizon_hours,
            known_zones=known_zones,
            file_name=file.filename or "upload.csv",
            file_size_bytes=len(content),
        )
    except ValueError as exc:
        upload_rec = DataUpload(
            filename=file.filename or "upload.csv",
            model_id=model_id,
            file_size_bytes=len(content),
            row_count=len(df),
            validation_status="invalid",
            validation_errors_json=[str(exc)],
            columns_json=list(df.columns),
        )
        db.add(upload_rec)
        db.commit()
        raise HTTPException(status_code=422, detail=str(exc))
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc))

    upload_rec = DataUpload(
        filename=file.filename or "upload.csv",
        model_id=model_id,
        file_size_bytes=len(content),
        row_count=len(df),
        validation_status="valid",
        validation_errors_json=[],
        columns_json=list(df.columns),
    )
    db.add(upload_rec)
    db.flush()
    _persist_batch_results(db, res, source_type="csv_upload", upload_id=upload_rec.id)
    return res


@router.post("/api/predictions/upload")
async def upload_and_predict(
    model_id: str = Form(...),
    horizon_hours: int = Form(1),
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
):
    return await _run_csv_upload_prediction(model_id, horizon_hours, file, db)


@router.post("/api/predictions/single")
def predict_single(body: SinglePredictionRequest, db: Session = Depends(get_db)):
    try:
        res = inference_service.predict_batch(
            model_id=body.model_id,
            df=pd.DataFrame([body.features]),
            horizon_hours=body.horizon_hours,
            file_name="manual_input.csv",
            file_size_bytes=256,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc))

    _persist_batch_results(db, res, source_type="manual_single")
    first = res["predictions"][0]
    return {
        "batch_id": res["batch_id"],
        "model_id": body.model_id,
        "algorithm": res["algorithm"],
        "model_version": res["model_version"],
        "horizon_hours": res["horizon_hours"],
        "target_unit": res["target_unit"],
        "prediction": first["predicted_value"],
        "lower_bound": first["lower_bound"],
        "upper_bound": first["upper_bound"],
        "predicted_label": first["predicted_label"],
        "risk_status": first["risk_status"],
        "forecast_points": res["forecast_points"],
        "feature_importances": res["feature_importances"],
        "extra": first.get("extra", {}),
        "prediction_generated_at": res["prediction_generated_at"],
    }


async def _domain_endpoint(
    model_id: str,
    request: Request,
    db: Session,
):
    content_type = request.headers.get("content-type", "")
    if "multipart/form-data" in content_type:
        form = await request.form()
        file = form.get("file")
        horizon_hours = int(form.get("horizon_hours", 1))
        if file is None:
            raise HTTPException(status_code=400, detail="Multipart request must include 'file'.")
        return await _run_csv_upload_prediction(model_id, horizon_hours, file, db)  # type: ignore

    payload = await request.json()
    horizon_hours = int(payload.get("horizon_hours", 1))
    rows = payload.get("rows")
    if rows is None:
        rows = [payload.get("features", payload)]
    try:
        res = inference_service.predict_batch(
            model_id=model_id,
            df=pd.DataFrame(rows),
            horizon_hours=horizon_hours,
            file_name="api_payload.csv",
            file_size_bytes=512,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    _persist_batch_results(db, res, source_type="api_json")
    return res


@router.post("/api/traffic/forecast")
async def traffic_forecast(request: Request, db: Session = Depends(get_db)):
    return await _domain_endpoint("traffic", request, db)


@router.post("/api/air-quality/predict")
async def air_quality_predict(request: Request, db: Session = Depends(get_db)):
    return await _domain_endpoint("air_quality", request, db)


@router.post("/api/energy/forecast")
async def energy_forecast(request: Request, db: Session = Depends(get_db)):
    return await _domain_endpoint("energy", request, db)


@router.post("/api/anomalies/detect")
async def anomalies_detect(request: Request, db: Session = Depends(get_db)):
    return await _domain_endpoint("anomaly", request, db)


@router.get("/api/predictions/history")
def prediction_history(limit: int = 25, db: Session = Depends(get_db)):
    rows = db.query(PredictionBatch).order_by(desc(PredictionBatch.created_at)).limit(limit).all()
    return {
        "batches": [
            {
                "batch_id": b.id,
                "model_id": b.model_id,
                "model_version": b.model_version,
                "source_type": b.source_type,
                "records_processed": b.records_processed,
                "horizon_hours": b.horizon_hours,
                "anomalies_detected": b.anomalies_detected,
                "avg_confidence_width": b.avg_confidence_width,
                "avg_error_metric": b.avg_error_metric,
                "drift_status": b.drift_status,
                "created_at": b.created_at.isoformat() if b.created_at else None,
            }
            for b in rows
        ]
    }


@router.get("/api/predictions/{batch_id}")
def get_prediction_batch(batch_id: str, db: Session = Depends(get_db)):
    batch = db.query(PredictionBatch).filter(PredictionBatch.id == batch_id).first()
    if not batch:
        raise HTTPException(status_code=404, detail=f"Prediction batch '{batch_id}' not found.")
    preds = db.query(Prediction).filter(Prediction.batch_id == batch_id).order_by(Prediction.row_index.asc()).all()
    forecasts = db.query(ForecastResult).filter(ForecastResult.batch_id == batch_id).order_by(ForecastResult.horizon_hours.asc()).all()
    anomalies = db.query(Anomaly).filter(Anomaly.batch_id == batch_id).all()
    summary = batch.summary_json or {}

    return {
        "batch_id": batch.id,
        "model_id": batch.model_id,
        "algorithm": summary.get("algorithm"),
        "model_version": batch.model_version,
        "source_type": batch.source_type,
        "prediction_generated_at": batch.created_at.isoformat() if batch.created_at else None,
        "records_processed": batch.records_processed,
        "horizon_hours": batch.horizon_hours,
        "target_unit": summary.get("target_unit", ""),
        "avg_prediction_error": batch.avg_error_metric,
        "avg_interval_width": batch.avg_confidence_width,
        "anomalies_detected": batch.anomalies_detected,
        "drift_status": batch.drift_status,
        "drift_report": summary.get("drift_report", {}),
        "historical_series": summary.get("historical_series", []),
        "feature_importances": summary.get("feature_importances", []),
        "forecast_points": [
            {
                "horizon_hours": f.horizon_hours,
                "forecast_timestamp": f.forecast_timestamp,
                "zone_code": f.zone_code,
                "predicted_value": f.predicted_value,
                "lower_bound": f.lower_bound,
                "upper_bound": f.upper_bound,
                "condition_label": f.condition_label,
            }
            for f in forecasts
        ],
        "predictions": [
            {
                "row_index": p.row_index,
                "timestamp": p.timestamp,
                "zone_code": p.zone_code,
                "actual_value": p.actual_value,
                "predicted_value": p.predicted_value,
                "lower_bound": p.lower_bound,
                "upper_bound": p.upper_bound,
                "predicted_label": p.predicted_label,
                "risk_status": p.risk_status,
                "extra": p.payload_json,
            }
            for p in preds
        ],
        "anomalies": [
            {
                "timestamp": a.timestamp,
                "zone_code": a.zone_code,
                "anomaly_score": a.anomaly_score,
                "severity": a.severity,
                "explanation": a.explanation,
                "features": a.features_json,
            }
            for a in anomalies
        ],
    }


@router.get("/api/predictions/{batch_id}/summary")
def get_prediction_batch_summary(batch_id: str, db: Session = Depends(get_db)):
    batch = db.query(PredictionBatch).filter(PredictionBatch.id == batch_id).first()
    if not batch:
        raise HTTPException(status_code=404, detail=f"Prediction batch '{batch_id}' not found.")
    summary = batch.summary_json or {}
    return {
        "batch_id": batch.id,
        "model_id": batch.model_id,
        "model_version": batch.model_version,
        "algorithm": summary.get("algorithm"),
        "records_processed": batch.records_processed,
        "horizon_hours": batch.horizon_hours,
        "anomalies_detected": batch.anomalies_detected,
        "avg_prediction_error": batch.avg_error_metric,
        "avg_interval_width": batch.avg_confidence_width,
        "drift_status": batch.drift_status,
        "first_forecast": summary.get("first_forecast"),
        "created_at": batch.created_at.isoformat() if batch.created_at else None,
    }


@router.get("/api/predictions/{batch_id}/download")
def download_prediction_batch(batch_id: str, db: Session = Depends(get_db)):
    batch = db.query(PredictionBatch).filter(PredictionBatch.id == batch_id).first()
    if not batch:
        raise HTTPException(status_code=404, detail=f"Prediction batch '{batch_id}' not found.")
    preds = db.query(Prediction).filter(Prediction.batch_id == batch_id).order_by(Prediction.row_index.asc()).all()
    rows = [
        {
            "row_index": p.row_index,
            "timestamp": p.timestamp,
            "zone_code": p.zone_code,
            "actual_value": p.actual_value,
            "predicted_value": p.predicted_value,
            "lower_bound": p.lower_bound,
            "upper_bound": p.upper_bound,
            "predicted_label": p.predicted_label,
            "risk_status": p.risk_status,
        }
        for p in preds
    ]
    csv_text = pd.DataFrame(rows).to_csv(index=False)
    return Response(
        content=csv_text,
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="{batch_id}_results.csv"'},
    )
