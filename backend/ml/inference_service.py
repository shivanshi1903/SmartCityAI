from __future__ import annotations

import json
import threading
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from backend.config import MODELS_DIR, SAMPLES_DATA_DIR
from backend.ml.data_prep import (
    AIR_QUALITY_RAW_SCHEMA,
    ANOMALY_RAW_SCHEMA,
    ENERGY_RAW_SCHEMA,
    TRAFFIC_RAW_SCHEMA,
    classify_aqi_category,
    classify_traffic_congestion,
    engineer_air_quality_features,
    engineer_anomaly_features,
    engineer_energy_features,
    engineer_traffic_features,
    parse_datetime_column,
)
from backend.ml.validation_drift import (
    compute_data_drift,
    normalize_uploaded_dataframe,
    validate_dataframe_against_schema,
)


RAW_SCHEMAS: Dict[str, List[Dict[str, Any]]] = {
    "traffic": TRAFFIC_RAW_SCHEMA,
    "air_quality": AIR_QUALITY_RAW_SCHEMA,
    "energy": ENERGY_RAW_SCHEMA,
    "anomaly": ANOMALY_RAW_SCHEMA,
}

ENGINEER_FNS = {
    "traffic": lambda df: engineer_traffic_features(df, is_training=False),
    "air_quality": lambda df: engineer_air_quality_features(df, is_training=False),
    "energy": lambda df: engineer_energy_features(df, is_training=False),
    "anomaly": lambda df: engineer_anomaly_features(df),
}


class InferenceService:
    """Loads saved .pkl model artifacts and executes strict schema-validated inference (no retraining)."""

    def __init__(self) -> None:
        self.bundles: Dict[str, Dict[str, Any]] = {}
        self.preprocessors: Dict[str, Any] = {}
        self.metadata: Dict[str, Any] = {}
        self.schemas: Dict[str, Any] = {}
        self.baselines: Dict[str, Any] = {}
        self._lock = threading.Lock()
        self.load_metadata()

    def load_metadata(self) -> None:
        meta_path = MODELS_DIR / "model_metadata.json"
        schema_path = MODELS_DIR / "feature_schema.json"
        baseline_path = MODELS_DIR / "baseline_stats.json"
        self.metadata = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        self.schemas = json.loads(schema_path.read_text(encoding="utf-8")) if schema_path.exists() else {}
        self.baselines = json.loads(baseline_path.read_text(encoding="utf-8")) if baseline_path.exists() else {}

    def ensure_model_loaded(self, model_id: str) -> bool:
        if model_id in self.bundles and model_id in self.preprocessors:
            return True
        m_path = MODELS_DIR / f"{model_id}_model.pkl"
        p_path = MODELS_DIR / f"{model_id}_preprocessing.pkl"
        if not (m_path.exists() and p_path.exists()):
            return False
        with self._lock:
            if model_id in self.bundles and model_id in self.preprocessors:
                return True
            import joblib

            bundle = joblib.load(m_path)
            for hm in (bundle.get("horizon_models") or {}).values():
                if hasattr(hm, "n_jobs"):
                    hm.n_jobs = 1
            for qmap in (bundle.get("quantile_models") or {}).values():
                for qm in qmap.values():
                    if hasattr(qm, "n_jobs"):
                        qm.n_jobs = 1
            for k in ("model", "high_pollution_classifier"):
                if bundle.get(k) is not None and hasattr(bundle[k], "n_jobs"):
                    bundle[k].n_jobs = 1
            self.bundles[model_id] = bundle
            self.preprocessors[model_id] = joblib.load(p_path)
            return True

    def load_artifacts(self, force_reload: bool = False) -> Dict[str, bool]:
        self.load_metadata()
        if force_reload:
            with self._lock:
                self.bundles.clear()
                self.preprocessors.clear()
        return {mid: self.ensure_model_loaded(mid) for mid in ["traffic", "air_quality", "energy", "anomaly"]}

    def is_ready(self, model_id: str) -> bool:
        if model_id in self.bundles and model_id in self.preprocessors:
            return True
        return (MODELS_DIR / f"{model_id}_model.pkl").exists() and (MODELS_DIR / f"{model_id}_preprocessing.pkl").exists()

    def get_all_models_metadata(self) -> List[Dict[str, Any]]:
        out = []
        for mid in ["traffic", "air_quality", "energy", "anomaly"]:
            if mid in self.metadata:
                item = dict(self.metadata[mid])
                item["loaded"] = self.is_ready(mid)
                out.append(item)
        return out

    def get_model_metadata(self, model_id: str) -> Optional[Dict[str, Any]]:
        if model_id not in self.metadata:
            return None
        item = dict(self.metadata[model_id])
        item["loaded"] = self.is_ready(model_id)
        return item

    def get_schema(self, model_id: Optional[str] = None) -> Dict[str, Any]:
        if model_id:
            if model_id in self.schemas:
                return self.schemas[model_id]
            if model_id in RAW_SCHEMAS:
                return {
                    "model_id": model_id,
                    "raw_input_schema": RAW_SCHEMAS[model_id],
                    "supported_horizons": [1, 3, 6, 24] if model_id != "anomaly" else [],
                }
            raise KeyError(f"Unknown model_id '{model_id}'")
        return self.schemas

    def generate_template_csv(self, model_id: str) -> str:
        schema = self.get_schema(model_id)
        cols = [c["name"] for c in schema.get("raw_input_schema", RAW_SCHEMAS.get(model_id, []))]
        sample_file = SAMPLES_DATA_DIR / f"{model_id}_unseen_test_sample.csv"
        if sample_file.exists():
            sdf = pd.read_csv(sample_file).head(5)
            available = [c for c in cols if c in sdf.columns]
            if len(available) == len(cols):
                return sdf[cols].to_csv(index=False)
        # Fallback header-only template dynamically derived from schema
        return pd.DataFrame(columns=cols).to_csv(index=False)

    def validate_upload(
        self,
        model_id: str,
        df: pd.DataFrame,
        known_zones: Optional[List[str]] = None,
        file_name: str = "upload.csv",
        file_size_bytes: int = 0,
    ) -> Dict[str, Any]:
        if model_id not in RAW_SCHEMAS:
            raise ValueError(f"Unsupported prediction model '{model_id}'.")
        schema = self.schemas.get(model_id, {}).get("raw_input_schema", RAW_SCHEMAS[model_id])
        return validate_dataframe_against_schema(
            df=df,
            raw_schema=schema,
            known_zones=known_zones,
            file_name=file_name,
            file_size_bytes=file_size_bytes,
        )

    def check_drift(self, model_id: str, df: pd.DataFrame) -> Dict[str, Any]:
        if model_id not in self.baselines:
            return {
                "model_id": model_id,
                "overall_status": "Low",
                "drift_score": 0.0,
                "feature_drifts": [],
                "warnings": ["Training baseline statistics not yet available."],
            }
        return compute_data_drift(df=df, model_id=model_id, baseline_stats=self.baselines[model_id])

    def _check_horizon_supported(self, bundle: Dict[str, Any], horizon_hours: int) -> None:
        supported = bundle.get("horizons", [])
        if supported and horizon_hours not in supported:
            raise ValueError(
                f"Horizon {horizon_hours}h is not supported by model '{bundle['model_id']}'. Supported horizons: {supported}"
            )

    def predict_batch(
        self,
        model_id: str,
        df: pd.DataFrame,
        horizon_hours: int = 1,
        known_zones: Optional[List[str]] = None,
        file_name: str = "upload.csv",
        file_size_bytes: int = 0,
    ) -> Dict[str, Any]:
        if not self.ensure_model_loaded(model_id):
            raise RuntimeError(f"Model '{model_id}' is not loaded. Train models first.")

        validation = self.validate_upload(model_id, df, known_zones, file_name, file_size_bytes)
        if not validation["is_valid"]:
            raise ValueError("; ".join(validation["errors"]))

        norm_df = normalize_uploaded_dataframe(df)
        drift_report = self.check_drift(model_id, norm_df)

        bundle = self.bundles[model_id]
        preprocessor = self.preprocessors[model_id]
        feat_df = ENGINEER_FNS[model_id](norm_df)
        feature_cols = bundle["feature_cols"]
        X = preprocessor.transform(feat_df[feature_cols])

        batch_id = f"batch_{model_id}_{uuid.uuid4().hex[:10]}"
        now_iso = datetime.now(timezone.utc).isoformat()

        if model_id == "anomaly":
            return self._infer_anomaly_batch(batch_id, now_iso, bundle, feat_df, X, drift_report, validation)

        self._check_horizon_supported(bundle, horizon_hours)
        reg_model = bundle["horizon_models"][horizon_hours]
        q_models = bundle["quantile_models"].get(horizon_hours, {})

        preds = np.asarray(reg_model.predict(X), dtype=float)
        # Ensure non-negative physical quantities
        preds = np.clip(preds, 0.0, None)
        if q_models:
            q10 = np.clip(np.asarray(q_models["q10"].predict(X), dtype=float), 0.0, None)
            q90 = np.clip(np.asarray(q_models["q90"].predict(X), dtype=float), 0.0, None)
            lower_bounds = np.minimum(q10, preds)
            upper_bounds = np.maximum(q90, preds)
        else:
            lower_bounds = preds * 0.9
            upper_bounds = preds * 1.1

        # Build aligned historical comparison & forward horizon forecast
        extra = bundle.get("extra_config", {})
        meta_test_rmse = float(
            self.metadata.get(model_id, {}).get("primary_metrics", {}).get("RMSE", 0.0)
        )

        # Determine actual observed anchor column
        actual_col_map = {
            "traffic": "traffic_volume",
            "air_quality": "current_aqi",
            "energy": "energy_kwh",
        }
        actual_col = actual_col_map[model_id]
        actual_series = feat_df[actual_col].to_numpy(dtype=float)

        # Backtest alignment: row i predicts t_i + horizon_hours, so align prediction at i with actual at i + horizon_hours when available
        aligned_errors = []
        row_results: List[Dict[str, Any]] = []
        energy_anomalies = 0
        high_pollution_probs: Optional[np.ndarray] = None
        if model_id == "air_quality" and bundle.get("high_pollution_classifier") is not None:
            cls_mdl = bundle["high_pollution_classifier"]
            if hasattr(cls_mdl, "predict_proba"):
                high_pollution_probs = cls_mdl.predict_proba(X)[:, 1]
            else:
                high_pollution_probs = cls_mdl.predict(X).astype(float)

        for i in range(len(feat_df)):
            dt_val = feat_df["dt"].iloc[i]
            target_dt = dt_val + timedelta(hours=horizon_hours) if pd.notna(dt_val) else None
            zone_val = str(feat_df["zone"].iloc[i]) if "zone" in feat_df.columns else "default"
            pred_v = round(float(preds[i]), 2)
            lo_v = round(float(lower_bounds[i]), 2)
            hi_v = round(float(upper_bounds[i]), 2)
            act_current = round(float(actual_series[i]), 2) if not np.isnan(actual_series[i]) else None

            # Aligned future ground truth if i + horizon_hours is inside uploaded window
            aligned_actual = None
            if i + horizon_hours < len(actual_series) and not np.isnan(actual_series[i + horizon_hours]):
                aligned_actual = round(float(actual_series[i + horizon_hours]), 2)
                aligned_errors.append(abs(aligned_actual - pred_v))

            label = ""
            risk = "Normal"
            extra_row: Dict[str, Any] = {"origin_timestamp": dt_val.strftime("%Y-%m-%d %H:%M:%S") if pd.notna(dt_val) else ""}

            if model_id == "traffic":
                label = classify_traffic_congestion(pred_v, extra.get("congestion_quantiles", {}))
                risk = "High" if label in ("Heavy", "Severe") else ("Moderate" if label == "Moderate" else "Low")
            elif model_id == "air_quality":
                label = classify_aqi_category(pred_v)
                hp_prob = float(high_pollution_probs[i]) if high_pollution_probs is not None else (1.0 if pred_v >= 200 else 0.0)
                extra_row["high_pollution_probability"] = round(hp_prob, 4)
                extra_row["high_pollution_period"] = hp_prob >= 0.5 or pred_v >= extra.get("high_pollution_aqi_threshold", 200.0)
                risk = "Critical" if pred_v >= 201 else ("Elevated" if pred_v >= 151 else ("Moderate" if pred_v >= 101 else "Low"))
            elif model_id == "energy":
                peak_thr = float(extra.get("peak_demand_kwh_threshold", 150.0))
                is_peak = pred_v >= peak_thr
                is_anom = False
                if aligned_actual is not None and meta_test_rmse > 0:
                    is_anom = abs(aligned_actual - pred_v) > max(2.5 * meta_test_rmse, 1.0)
                elif pred_v > hi_v * 1.15:
                    is_anom = True
                if is_anom:
                    energy_anomalies += 1
                label = "Peak Demand" if is_peak else "Standard Load"
                risk = "Anomaly" if is_anom else ("Peak" if is_peak else "Normal")
                extra_row["is_peak_demand"] = is_peak
                extra_row["is_energy_anomaly"] = is_anom

            row_results.append(
                {
                    "row_index": i,
                    "timestamp": target_dt.strftime("%Y-%m-%d %H:%M:%S") if target_dt is not None else "",
                    "origin_timestamp": extra_row["origin_timestamp"],
                    "zone_code": zone_val,
                    "observed_at_origin": act_current,
                    "actual_value": aligned_actual,
                    "predicted_value": pred_v,
                    "lower_bound": lo_v,
                    "upper_bound": hi_v,
                    "predicted_label": label,
                    "risk_status": risk,
                    "extra": extra_row,
                }
            )

        # Generate Multi-Horizon Forecast from the latest observation anchor (last row per zone or global tail)
        forecast_points: List[Dict[str, Any]] = []
        last_idx = len(feat_df) - 1
        last_dt = feat_df["dt"].iloc[last_idx]
        last_zone = str(feat_df["zone"].iloc[last_idx]) if "zone" in feat_df.columns else "default"
        X_last = X[last_idx : last_idx + 1]

        for h in bundle["horizons"]:
            hm = bundle["horizon_models"][h]
            qh = bundle["quantile_models"].get(h, {})
            f_val = max(0.0, float(hm.predict(X_last)[0]))
            f_lo = max(0.0, float(qh["q10"].predict(X_last)[0])) if qh else f_val * 0.9
            f_hi = max(0.0, float(qh["q90"].predict(X_last)[0])) if qh else f_val * 1.1
            f_lo, f_hi = min(f_lo, f_val), max(f_hi, f_val)
            f_dt = (last_dt + timedelta(hours=h)).strftime("%Y-%m-%d %H:%M:%S") if pd.notna(last_dt) else f"+{h}h"

            cond = ""
            if model_id == "traffic":
                cond = classify_traffic_congestion(f_val, extra.get("congestion_quantiles", {}))
            elif model_id == "air_quality":
                cond = classify_aqi_category(f_val)
            elif model_id == "energy":
                cond = "Peak Demand" if f_val >= extra.get("peak_demand_kwh_threshold", 150.0) else "Normal Load"

            forecast_points.append(
                {
                    "horizon_hours": h,
                    "forecast_timestamp": f_dt,
                    "zone_code": last_zone,
                    "predicted_value": round(f_val, 2),
                    "lower_bound": round(f_lo, 2),
                    "upper_bound": round(f_hi, 2),
                    "condition_label": cond,
                }
            )

        # Historical tail series cleanly separated from forecast series
        historical_series = [
            {
                "timestamp": feat_df["dt"].iloc[i].strftime("%Y-%m-%d %H:%M:%S") if pd.notna(feat_df["dt"].iloc[i]) else str(i),
                "zone_code": str(feat_df["zone"].iloc[i]) if "zone" in feat_df.columns else "default",
                "actual_value": round(float(actual_series[i]), 2) if not np.isnan(actual_series[i]) else None,
            }
            for i in range(max(0, len(feat_df) - 72), len(feat_df))
        ]

        avg_err = round(float(np.mean(aligned_errors)), 3) if aligned_errors else None
        avg_width = round(float(np.mean(upper_bounds - lower_bounds)), 2)

        return {
            "batch_id": batch_id,
            "model_id": model_id,
            "algorithm": bundle["best_algorithm"],
            "model_version": bundle["version"],
            "prediction_generated_at": now_iso,
            "records_processed": len(feat_df),
            "horizon_hours": horizon_hours,
            "supported_horizons": bundle["horizons"],
            "target_unit": extra.get("target_unit", ""),
            "avg_prediction_error": avg_err,
            "avg_interval_width": avg_width,
            "anomalies_detected": energy_anomalies,
            "drift_report": drift_report,
            "validation": validation,
            "historical_series": historical_series,
            "forecast_points": forecast_points,
            "predictions": row_results,
            "anomalies": [],
            "feature_importances": self.metadata.get(model_id, {}).get("feature_importances", [])[:8],
        }

    def _infer_anomaly_batch(
        self,
        batch_id: str,
        now_iso: str,
        bundle: Dict[str, Any],
        feat_df: pd.DataFrame,
        X: np.ndarray,
        drift_report: Dict[str, Any],
        validation: Dict[str, Any],
    ) -> Dict[str, Any]:
        mdl = bundle["model"]
        raw_preds = mdl.predict(X)
        scores = -mdl.decision_function(X)
        quants = bundle.get("score_quantiles", {})
        meds = bundle.get("train_medians", {})
        mads = bundle.get("train_mads", {})

        row_results: List[Dict[str, Any]] = []
        anomaly_items: List[Dict[str, Any]] = []

        for i in range(len(feat_df)):
            is_anom = bool(raw_preds[i] == -1)
            sc = round(float(scores[i]), 4)
            dt_str = feat_df["dt"].iloc[i].strftime("%Y-%m-%d %H:%M:%S") if pd.notna(feat_df["dt"].iloc[i]) else ""
            zone_val = str(feat_df["zone"].iloc[i]) if "zone" in feat_df.columns else "default"

            if sc >= quants.get("critical_p99", 0.15):
                severity = "Critical"
            elif is_anom or sc >= quants.get("high_p97", 0.05):
                severity = "High"
            elif sc >= quants.get("elevated_p90", 0.0):
                severity = "Elevated"
            else:
                severity = "Normal"

            # Identify top deviating sensor channel using training medians & MADs
            drivers = []
            for ch in ["traffic_count", "energy_kwh", "noise_db"]:
                if ch in feat_df.columns and ch in meds:
                    val = float(feat_df[ch].iloc[i])
                    mad = max(float(mads.get(ch, 1.0)), 1e-3)
                    z = 0.6745 * abs(val - float(meds[ch])) / mad
                    drivers.append((ch, val, float(meds[ch]), z))
            drivers.sort(key=lambda x: x[3], reverse=True)
            top_ch, top_val, top_med, top_z = drivers[0] if drivers else ("sensor", 0.0, 0.0, 0.0)
            explanation = (
                f"{top_ch}={top_val:.1f} vs train median {top_med:.1f} (mod-Z={top_z:.2f})"
                if is_anom
                else "Within normal multi-sensor operating envelope"
            )

            label = "Anomaly" if is_anom else "Normal"
            row_results.append(
                {
                    "row_index": i,
                    "timestamp": dt_str,
                    "zone_code": zone_val,
                    "actual_value": None,
                    "predicted_value": sc,
                    "lower_bound": None,
                    "upper_bound": None,
                    "predicted_label": label,
                    "risk_status": severity,
                    "extra": {
                        "traffic_count": round(float(feat_df["traffic_count"].iloc[i]), 2),
                        "energy_kwh": round(float(feat_df["energy_kwh"].iloc[i]), 2),
                        "noise_db": round(float(feat_df["noise_db"].iloc[i]), 2),
                        "explanation": explanation,
                    },
                }
            )
            if is_anom:
                anomaly_items.append(
                    {
                        "timestamp": dt_str,
                        "zone_code": zone_val,
                        "anomaly_score": sc,
                        "severity": severity,
                        "explanation": explanation,
                        "features": row_results[-1]["extra"],
                    }
                )

        return {
            "batch_id": batch_id,
            "model_id": "anomaly",
            "algorithm": bundle["best_algorithm"],
            "model_version": bundle["version"],
            "prediction_generated_at": now_iso,
            "records_processed": len(feat_df),
            "horizon_hours": 0,
            "supported_horizons": [],
            "target_unit": "anomaly_score",
            "avg_prediction_error": None,
            "avg_interval_width": None,
            "anomalies_detected": len(anomaly_items),
            "drift_report": drift_report,
            "validation": validation,
            "historical_series": [],
            "forecast_points": [],
            "predictions": row_results,
            "anomalies": anomaly_items,
            "feature_importances": self.metadata.get("anomaly", {}).get("feature_importances", [])[:8],
        }

    def predict_single(
        self,
        model_id: str,
        payload: Dict[str, Any],
        horizon_hours: int = 1,
    ) -> Dict[str, Any]:
        """Manual single-record inference with strict schema validation (no fabricated inputs)."""
        if model_id not in RAW_SCHEMAS:
            raise ValueError(f"Unsupported model_id '{model_id}'")
        df = pd.DataFrame([payload])
        res = self.predict_batch(
            model_id=model_id,
            df=df,
            horizon_hours=horizon_hours,
            file_name="manual_input.csv",
            file_size_bytes=256,
        )
        first = res["predictions"][0]
        return {
            "batch_id": res["batch_id"],
            "model_id": model_id,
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


inference_service = InferenceService()
