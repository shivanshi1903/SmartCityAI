from __future__ import annotations

from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException, Response
from pydantic import BaseModel
from sqlalchemy.orm import Session

from backend.database import get_db
from backend.ml.inference_service import inference_service
from backend.models_db import AuditLog, ModelMetric, ModelVersion
from backend.services.aws_adapter import aws_adapter
from backend.services.db_seed import sync_models_to_db


router = APIRouter(tags=["Models"])


class TrainRequest(BaseModel):
    models: Optional[List[str]] = None


@router.post("/api/model/train")
def train_models(body: Optional[TrainRequest] = None, db: Session = Depends(get_db)):
    from backend.ml.train_pipeline import run_full_training

    selected = body.models if body and body.models else ["traffic", "air_quality", "energy", "anomaly"]
    result = run_full_training(selected_models=selected)
    inference_service.load_artifacts(force_reload=True)
    sync_models_to_db(db)

    db.add(
        AuditLog(
            action="MODEL_TRAINING_RUN",
            resource_type="model_version",
            resource_id=",".join(result["trained_models"]),
            details_json={"trained_models": result["trained_models"]},
        )
    )
    db.commit()
    aws_adapter.publish_cloudwatch_metric("ModelTrainingCompleted", float(len(result["trained_models"])))
    return {
        "status": "completed",
        "trained_models": result["trained_models"],
        "models": inference_service.get_all_models_metadata(),
    }


@router.get("/api/models")
def list_models(db: Session = Depends(get_db)):
    meta_list = inference_service.get_all_models_metadata()
    db_versions = {mv.model_id: mv for mv in db.query(ModelVersion).filter(ModelVersion.is_active == True).all()}
    for item in meta_list:
        mv = db_versions.get(item["model_id"])
        if mv:
            item["db_version_id"] = mv.id
    return {"models": meta_list}


@router.get("/api/model/schema")
def get_all_model_schemas(model_id: Optional[str] = None):
    try:
        return inference_service.get_schema(model_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@router.get("/api/models/{model_id}")
def get_model_detail(model_id: str):
    meta = inference_service.get_model_metadata(model_id)
    if not meta:
        raise HTTPException(status_code=404, detail=f"Model '{model_id}' not found or not yet trained.")
    return meta


@router.get("/api/models/{model_id}/schema")
def get_single_model_schema(model_id: str):
    try:
        return inference_service.get_schema(model_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@router.get("/api/models/{model_id}/metrics")
def get_model_metrics(model_id: str, db: Session = Depends(get_db)):
    meta = inference_service.get_model_metadata(model_id)
    if not meta:
        raise HTTPException(status_code=404, detail=f"Model '{model_id}' not found.")
    mv = (
        db.query(ModelVersion)
        .filter(ModelVersion.model_id == model_id, ModelVersion.is_active == True)
        .first()
    )
    db_metrics = []
    if mv:
        rows = db.query(ModelMetric).filter(ModelMetric.model_version_id == mv.id).all()
        db_metrics = [
            {
                "candidate_algorithm": r.candidate_algorithm,
                "split_name": r.split_name,
                "horizon_hours": r.horizon_hours,
                "metric_name": r.metric_name,
                "metric_value": r.metric_value,
                "is_selected": r.is_selected,
            }
            for r in rows
        ]
    return {
        "model_id": model_id,
        "version": meta["version"],
        "algorithm": meta["algorithm"],
        "primary_metrics": meta.get("primary_metrics", {}),
        "horizon_metrics": meta.get("horizon_metrics", {}),
        "candidate_comparison": meta.get("candidate_comparison", []),
        "classification_metrics": meta.get("classification_metrics", {}),
        "classification_comparison": meta.get("classification_comparison", []),
        "db_metrics": db_metrics,
    }


@router.get("/api/models/{model_id}/template")
def download_model_template(model_id: str):
    try:
        csv_text = inference_service.generate_template_csv(model_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    return Response(
        content=csv_text,
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="{model_id}_input_template.csv"'},
    )
