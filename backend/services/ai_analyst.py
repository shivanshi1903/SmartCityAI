from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from backend.services.aws_adapter import aws_adapter


SYSTEM_PROMPT = (
    "You are SmartCity AI Urban Analyst. Explain ONLY the exact ML model outputs, "
    "evaluation metrics, feature importances, drift diagnostics, and sensor statistics provided in the JSON context. "
    "NEVER invent traffic, AQI, energy, or anomaly numbers that are not present in the context."
)


def generate_grounded_explanation(
    question: str,
    model_metadata: Optional[Dict[str, Any]] = None,
    batch_summary: Optional[Dict[str, Any]] = None,
    zones: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    context = {
        "question": question,
        "model_metadata": model_metadata or {},
        "batch_summary": batch_summary or {},
        "zones_snapshot": (zones or [])[:8],
    }

    # Try AWS Bedrock if configured & reachable
    bedrock_text = aws_adapter.invoke_bedrock(
        system_prompt=SYSTEM_PROMPT,
        user_prompt=f"Analyze these verified SmartCity AI outputs and answer: {question}\n\nContext:\n{json.dumps(context, default=str)[:6000]}",
    )
    if bedrock_text:
        return {
            "provider": "aws_bedrock",
            "narrative": bedrock_text,
            "grounded_facts": _extract_grounded_bullets(model_metadata, batch_summary),
        }

    # Deterministic data-grounded synthesis using ONLY real model outputs
    bullets = _extract_grounded_bullets(model_metadata, batch_summary)
    paragraphs: List[str] = []

    if batch_summary:
        mid = batch_summary.get("model_id", "selected")
        algo = batch_summary.get("algorithm", "ML Model")
        ver = batch_summary.get("model_version", "")
        recs = batch_summary.get("records_processed", 0)
        drift = batch_summary.get("drift_status", "Low")
        unit = batch_summary.get("target_unit", "")
        preds = batch_summary.get("predictions", [])
        forecasts = batch_summary.get("forecast_points", [])

        paragraphs.append(
            f"Model '{mid}' ({algo}, {ver}) processed {recs} validated records with overall data drift status '{drift}'."
        )

        if forecasts:
            first_f = forecasts[0]
            last_f = forecasts[-1]
            paragraphs.append(
                f"Multi-horizon forecast projects {first_f['predicted_value']} {unit} at +{first_f['horizon_hours']}h "
                f"(80% interval: [{first_f['lower_bound']}, {first_f['upper_bound']}], condition: {first_f['condition_label']}) "
                f"and {last_f['predicted_value']} {unit} at +{last_f['horizon_hours']}h ({last_f['condition_label']})."
            )
        elif preds:
            anom_cnt = batch_summary.get("anomalies_detected", 0)
            paragraphs.append(
                f"Anomaly scan identified {anom_cnt} anomalous records out of {recs} telemetry observations based on trained decision boundaries."
            )

        avg_err = batch_summary.get("avg_prediction_error")
        if avg_err is not None:
            paragraphs.append(
                f"Aligned backtest comparison on uploaded ground-truth observations measured an average absolute error of {avg_err} {unit}."
            )

        if drift in ("Moderate", "High"):
            paragraphs.append(
                "Warning: Distribution shift relative to the training baseline was detected; interpret outer-horizon intervals cautiously."
            )

    if model_metadata:
        feats = model_metadata.get("feature_importances", [])[:4]
        if feats:
            feat_str = ", ".join(f"{f['feature']} ({f['importance']*100:.1f}%)" for f in feats)
            paragraphs.append(f"Top driving features in {model_metadata.get('algorithm')} training: {feat_str}.")
        pm = model_metadata.get("primary_metrics", {})
        if pm:
            m_str = ", ".join(f"{k}={v}" for k, v in list(pm.items())[:5])
            paragraphs.append(f"Held-out test evaluation metrics: {m_str}.")

    if not paragraphs:
        paragraphs.append(
            "Run a prediction batch or select a trained model to inspect feature drivers, forecast trajectories, and drift diagnostics."
        )

    return {
        "provider": "deterministic_grounded_analyst",
        "narrative": " ".join(paragraphs),
        "grounded_facts": bullets,
    }


def _extract_grounded_bullets(
    model_metadata: Optional[Dict[str, Any]],
    batch_summary: Optional[Dict[str, Any]],
) -> List[str]:
    bullets: List[str] = []
    if model_metadata:
        bullets.append(
            f"Model: {model_metadata.get('model_id')} | Algorithm: {model_metadata.get('algorithm')} | Version: {model_metadata.get('version')}"
        )
        bullets.append(
            f"Training Source: {model_metadata.get('training_dataset')} ({model_metadata.get('dataset_classification')})"
        )
    if batch_summary:
        bullets.append(
            f"Batch: {batch_summary.get('batch_id')} | Records: {batch_summary.get('records_processed')} | Drift: {batch_summary.get('drift_status')}"
        )
    return bullets
