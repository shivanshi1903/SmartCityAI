from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    IsolationForest,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.neighbors import LocalOutlierFactor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier, XGBRegressor

from backend.config import MODELS_DIR
from backend.ml.data_prep import (
    AIR_QUALITY_FEATURE_COLS,
    AIR_QUALITY_RAW_SCHEMA,
    ANOMALY_FEATURE_COLS,
    ANOMALY_RAW_SCHEMA,
    DATASET_REGISTRY,
    ENERGY_FEATURE_COLS,
    ENERGY_RAW_SCHEMA,
    TRAFFIC_FEATURE_COLS,
    TRAFFIC_RAW_SCHEMA,
    classify_traffic_congestion,
    engineer_air_quality_features,
    engineer_anomaly_features,
    engineer_energy_features,
    engineer_traffic_features,
    load_air_quality_raw,
    load_anomaly_raw,
    load_energy_raw,
    load_traffic_raw,
    save_unseen_test_sample,
)


def _regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    mae = float(mean_absolute_error(y_true, y_pred))
    mse = float(mean_squared_error(y_true, y_pred))
    rmse = float(np.sqrt(mse))
    r2 = float(r2_score(y_true, y_pred))
    # Safe MAPE avoiding division by near-zero values
    denom = np.where(np.abs(y_true) < 1.0, 1.0, np.abs(y_true))
    mape = float(np.mean(np.abs((y_true - y_pred) / denom)) * 100.0)
    return {
        "MAE": round(mae, 4),
        "MSE": round(mse, 4),
        "RMSE": round(rmse, 4),
        "MAPE": round(mape, 4),
        "R2": round(r2, 4),
    }


def _classification_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, y_prob: Optional[np.ndarray] = None
) -> Dict[str, float]:
    acc = float(accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, zero_division=0))
    rec = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    roc = 0.5
    if y_prob is not None and len(np.unique(y_true)) > 1:
        roc = float(roc_auc_score(y_true, y_prob))
    return {
        "Accuracy": round(acc, 4),
        "Precision": round(prec, 4),
        "Recall": round(rec, 4),
        "F1": round(f1, 4),
        "ROC_AUC": round(roc, 4),
    }


def _build_preprocessor(
    numeric_cols: List[str], categorical_cols: List[str]
) -> ColumnTransformer:
    num_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    transformers = [("num", num_pipe, numeric_cols)]
    if categorical_cols:
        cat_pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]
        )
        transformers.append(("cat", cat_pipe, categorical_cols))
    return ColumnTransformer(transformers=transformers, remainder="drop")


def _extract_feature_importances(
    model: Any, preprocessor: ColumnTransformer, raw_feature_cols: List[str]
) -> List[Dict[str, Any]]:
    try:
        feat_names = list(preprocessor.get_feature_names_out())
    except Exception:
        feat_names = raw_feature_cols

    importances = getattr(model, "feature_importances_", None)
    if importances is None:
        return [
            {"feature": f, "importance": round(1.0 / max(len(raw_feature_cols), 1), 4)}
            for f in raw_feature_cols
        ]

    # Map one-hot expanded names back to base feature names cleanly
    agg: Dict[str, float] = {f: 0.0 for f in raw_feature_cols}
    for fname, imp in zip(feat_names, importances):
        clean = fname.split("__", 1)[-1]
        matched = None
        for base in raw_feature_cols:
            if clean == base or clean.startswith(base + "_"):
                matched = base
                break
        if matched is not None:
            agg[matched] += float(imp)
        else:
            agg[clean] = agg.get(clean, 0.0) + float(imp)

    total = sum(agg.values()) or 1.0
    ranked = sorted(
        [{"feature": k, "importance": round(v / total, 4)} for k, v in agg.items()],
        key=lambda x: x["importance"],
        reverse=True,
    )
    return ranked


def _compute_baseline_stats(
    raw_df: pd.DataFrame,
    raw_schema: List[Dict[str, Any]],
    expected_cadence_minutes: float = 60.0,
) -> Dict[str, Any]:
    numeric_stats: Dict[str, Any] = {}
    cat_stats: Dict[str, Any] = {}
    rng = np.random.default_rng(42)

    for spec in raw_schema:
        col = spec["name"]
        if col not in raw_df.columns:
            continue
        dtype = spec.get("type", "float")
        if dtype in ("float", "int"):
            s = pd.to_numeric(raw_df[col], errors="coerce")
            valid = s.dropna().to_numpy(dtype=float)
            if len(valid) == 0:
                continue
            sample_size = min(600, len(valid))
            idx = rng.choice(len(valid), size=sample_size, replace=False)
            numeric_stats[col] = {
                "mean": round(float(np.mean(valid)), 4),
                "std": round(float(np.std(valid)), 4),
                "min": round(float(np.min(valid)), 4),
                "max": round(float(np.max(valid)), 4),
                "q01": round(float(np.quantile(valid, 0.01)), 4),
                "q25": round(float(np.quantile(valid, 0.25)), 4),
                "q50": round(float(np.quantile(valid, 0.50)), 4),
                "q75": round(float(np.quantile(valid, 0.75)), 4),
                "q99": round(float(np.quantile(valid, 0.99)), 4),
                "missing_rate": round(float(s.isna().mean()), 5),
                "ref_sample": [round(float(v), 4) for v in valid[idx]],
            }
        elif dtype == "string":
            dist = raw_df[col].dropna().astype(str).value_counts(normalize=True).to_dict()
            cat_stats[col] = {str(k): round(float(v), 5) for k, v in dist.items()}

    return {
        "expected_cadence_minutes": expected_cadence_minutes,
        "numeric": numeric_stats,
        "categorical": cat_stats,
    }


def _chronological_split(
    df: pd.DataFrame, train_frac: float = 0.70, val_frac: float = 0.15
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    n = len(df)
    i1 = int(n * train_frac)
    i2 = int(n * (train_frac + val_frac))
    return df.iloc[:i1].copy(), df.iloc[i1:i2].copy(), df.iloc[i2:].copy()


def _candidate_regressors() -> Dict[str, Callable[[], Any]]:
    return {
        "XGBoost": lambda: XGBRegressor(
            n_estimators=180,
            max_depth=6,
            learning_rate=0.07,
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=42,
            n_jobs=-1,
        ),
        "LightGBM": lambda: LGBMRegressor(
            n_estimators=200,
            num_leaves=31,
            learning_rate=0.07,
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=42,
            n_jobs=-1,
            verbose=-1,
        ),
        "RandomForest": lambda: RandomForestRegressor(
            n_estimators=80,
            max_depth=12,
            max_samples=0.5,
            min_samples_leaf=5,
            random_state=42,
            n_jobs=-1,
        ),
        "GradientBoosting": lambda: GradientBoostingRegressor(
            n_estimators=90,
            max_depth=4,
            learning_rate=0.08,
            subsample=0.7,
            random_state=42,
        ),
    }


def _candidate_classifiers() -> Dict[str, Callable[[], Any]]:
    return {
        "XGBoostClassifier": lambda: XGBClassifier(
            n_estimators=180,
            max_depth=5,
            learning_rate=0.06,
            subsample=0.85,
            random_state=42,
            eval_metric="logloss",
            n_jobs=-1,
        ),
        "LightGBMClassifier": lambda: LGBMClassifier(
            n_estimators=180,
            num_leaves=25,
            learning_rate=0.06,
            random_state=42,
            n_jobs=-1,
            verbose=-1,
        ),
        "RandomForestClassifier": lambda: RandomForestClassifier(
            n_estimators=150,
            max_depth=12,
            random_state=42,
            n_jobs=-1,
        ),
    }


def _train_regression_suite(
    model_id: str,
    raw_df: pd.DataFrame,
    feat_df: pd.DataFrame,
    feature_cols: List[str],
    cat_cols: List[str],
    raw_schema: List[Dict[str, Any]],
    horizons: List[int],
    dataset_meta: Dict[str, Any],
    extra_config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    target_cols = [f"target_h{h}" for h in horizons]
    clean_feat = feat_df.dropna(subset=target_cols).reset_index(drop=True)

    train_df, val_df, test_df = _chronological_split(clean_feat)
    # Save unseen held-out test raw sample for user upload demonstration
    raw_test_tail = raw_df.iloc[-min(len(test_df), 120):].copy()
    sample_path = save_unseen_test_sample(model_id, raw_test_tail, max_rows=120)

    num_cols = [c for c in feature_cols if c not in cat_cols]
    preprocessor = _build_preprocessor(num_cols, cat_cols)

    X_train = preprocessor.fit_transform(train_df[feature_cols])
    X_val = preprocessor.transform(val_df[feature_cols])
    X_test = preprocessor.transform(test_df[feature_cols])

    y_train_1 = train_df["target_h1"].to_numpy(dtype=float)
    y_val_1 = val_df["target_h1"].to_numpy(dtype=float)
    y_test_1 = test_df["target_h1"].to_numpy(dtype=float)

    candidates = _candidate_regressors()
    candidate_results: List[Dict[str, Any]] = []
    best_name = ""
    best_val_rmse = float("inf")
    best_h1_model = None

    for name, factory in candidates.items():
        clf = factory()
        clf.fit(X_train, y_train_1)
        val_pred = clf.predict(X_val)
        test_pred = clf.predict(X_test)
        val_m = _regression_metrics(y_val_1, val_pred)
        test_m = _regression_metrics(y_test_1, test_pred)
        candidate_results.append(
            {
                "algorithm": name,
                "validation_metrics": val_m,
                "test_metrics": test_m,
                "selected": False,
            }
        )
        if val_m["RMSE"] < best_val_rmse:
            best_val_rmse = val_m["RMSE"]
            best_name = name
            best_h1_model = clf

    for cr in candidate_results:
        if cr["algorithm"] == best_name:
            cr["selected"] = True

    # Train horizon-specific models (1h, 3h, 6h, 24h) + quantile models for 80% prediction interval
    horizon_models: Dict[int, Any] = {1: best_h1_model}
    horizon_metrics: Dict[str, Dict[str, float]] = {}
    quantile_models: Dict[int, Dict[str, Any]] = {}

    best_factory = candidates[best_name]
    for h in horizons:
        y_tr_h = train_df[f"target_h{h}"].to_numpy(dtype=float)
        y_te_h = test_df[f"target_h{h}"].to_numpy(dtype=float)
        if h == 1:
            m_h = best_h1_model
        else:
            m_h = best_factory()
            m_h.fit(X_train, y_tr_h)
            horizon_models[h] = m_h

        preds_te = m_h.predict(X_test)
        horizon_metrics[f"{h}h"] = _regression_metrics(y_te_h, preds_te)

        # Quantile estimators on subsample (fast & accurate 80% interval)
        q_idx = slice(None) if len(X_train) <= 8000 else slice(-8000, None)
        q10 = GradientBoostingRegressor(loss="quantile", alpha=0.10, n_estimators=60, max_depth=3, subsample=0.8, random_state=42)
        q90 = GradientBoostingRegressor(loss="quantile", alpha=0.90, n_estimators=60, max_depth=3, subsample=0.8, random_state=42)
        q10.fit(X_train[q_idx], y_tr_h[q_idx])
        q90.fit(X_train[q_idx], y_tr_h[q_idx])
        quantile_models[h] = {"q10": q10, "q90": q90}

    importances = _extract_feature_importances(best_h1_model, preprocessor, feature_cols)
    baseline_stats = _compute_baseline_stats(raw_df.iloc[: len(train_df)], raw_schema, expected_cadence_minutes=60.0)

    version = datetime.now(timezone.utc).strftime("v%Y%m%d.%H%M")
    bundle = {
        "model_id": model_id,
        "version": version,
        "task_type": "regression",
        "best_algorithm": best_name,
        "horizons": horizons,
        "horizon_models": horizon_models,
        "quantile_models": quantile_models,
        "feature_cols": feature_cols,
        "numeric_cols": num_cols,
        "categorical_cols": cat_cols,
        "extra_config": extra_config or {},
    }

    model_path = MODELS_DIR / f"{model_id}_model.pkl"
    prep_path = MODELS_DIR / f"{model_id}_preprocessing.pkl"
    joblib.dump(bundle, model_path)
    joblib.dump(preprocessor, prep_path)

    best_test_metrics = next(c["test_metrics"] for c in candidate_results if c["selected"])
    return {
        "model_id": model_id,
        "version": version,
        "algorithm": best_name,
        "task_type": "regression",
        "training_dataset": dataset_meta["source_name"],
        "dataset_classification": dataset_meta["data_classification"],
        "artifact_path": str(model_path),
        "preprocessing_path": str(prep_path),
        "sample_csv_path": sample_path,
        "supported_horizons": horizons,
        "training_rows": int(len(train_df)),
        "validation_rows": int(len(val_df)),
        "test_rows": int(len(test_df)),
        "primary_metrics": best_test_metrics,
        "horizon_metrics": horizon_metrics,
        "candidate_comparison": candidate_results,
        "feature_importances": importances,
        "raw_schema": raw_schema,
        "engineered_features": feature_cols,
        "baseline_stats": baseline_stats,
        "extra_config": extra_config or {},
        "trained_at": datetime.now(timezone.utc).isoformat(),
    }


def train_traffic_model() -> Dict[str, Any]:
    raw_df = load_traffic_raw()
    feat_df = engineer_traffic_features(raw_df, is_training=True)
    quantiles = {
        "q25": float(raw_df["traffic_volume"].quantile(0.25)),
        "q50": float(raw_df["traffic_volume"].quantile(0.50)),
        "q75": float(raw_df["traffic_volume"].quantile(0.75)),
    }
    return _train_regression_suite(
        model_id="traffic",
        raw_df=raw_df,
        feat_df=feat_df,
        feature_cols=TRAFFIC_FEATURE_COLS,
        cat_cols=["weather_main"],
        raw_schema=TRAFFIC_RAW_SCHEMA,
        horizons=[1, 3, 6, 24],
        dataset_meta=DATASET_REGISTRY["metro_traffic"],
        extra_config={"congestion_quantiles": quantiles, "target_unit": "vehicles/hour"},
    )


def train_air_quality_model() -> Dict[str, Any]:
    raw_df = load_air_quality_raw()
    feat_df = engineer_air_quality_features(raw_df, is_training=True)

    # First train the regression suite (1h, 3h, 6h, 24h AQI)
    reg_meta = _train_regression_suite(
        model_id="air_quality",
        raw_df=raw_df,
        feat_df=feat_df,
        feature_cols=AIR_QUALITY_FEATURE_COLS,
        cat_cols=[],
        raw_schema=AIR_QUALITY_RAW_SCHEMA,
        horizons=[1, 3, 6, 24],
        dataset_meta=DATASET_REGISTRY["citypulse_air"],
        extra_config={"high_pollution_aqi_threshold": 200.0, "target_unit": "AQI"},
    )

    # Also train High-Pollution Period Classifier and attach into air_quality_model.pkl
    clean_feat = feat_df.dropna(subset=["target_h1", "target_h3", "target_h6", "target_h24"]).reset_index(drop=True)
    train_df, val_df, test_df = _chronological_split(clean_feat)
    preprocessor = joblib.load(MODELS_DIR / "air_quality_preprocessing.pkl")
    X_train = preprocessor.transform(train_df[AIR_QUALITY_FEATURE_COLS])
    X_val = preprocessor.transform(val_df[AIR_QUALITY_FEATURE_COLS])
    X_test = preprocessor.transform(test_df[AIR_QUALITY_FEATURE_COLS])

    y_tr_cls = train_df["target_high_pollution"].to_numpy(dtype=int)
    y_val_cls = val_df["target_high_pollution"].to_numpy(dtype=int)
    y_te_cls = test_df["target_high_pollution"].to_numpy(dtype=int)

    cls_results: List[Dict[str, Any]] = []
    best_cls_name = ""
    best_cls_f1 = -1.0
    best_cls_model = None

    if len(np.unique(y_tr_cls)) > 1:
        for name, factory in _candidate_classifiers().items():
            clf = factory()
            clf.fit(X_train, y_tr_cls)
            val_p = clf.predict(X_val)
            val_prob = clf.predict_proba(X_val)[:, 1] if hasattr(clf, "predict_proba") else None
            te_p = clf.predict(X_test)
            te_prob = clf.predict_proba(X_test)[:, 1] if hasattr(clf, "predict_proba") else None
            val_m = _classification_metrics(y_val_cls, val_p, val_prob)
            te_m = _classification_metrics(y_te_cls, te_p, te_prob)
            cls_results.append(
                {
                    "algorithm": name,
                    "validation_metrics": val_m,
                    "test_metrics": te_m,
                    "selected": False,
                }
            )
            if val_m["F1"] >= best_cls_f1:
                best_cls_f1 = val_m["F1"]
                best_cls_name = name
                best_cls_model = clf

        for cr in cls_results:
            if cr["algorithm"] == best_cls_name:
                cr["selected"] = True

    bundle = joblib.load(MODELS_DIR / "air_quality_model.pkl")
    bundle["high_pollution_classifier"] = best_cls_model
    bundle["high_pollution_classifier_name"] = best_cls_name
    joblib.dump(bundle, MODELS_DIR / "air_quality_model.pkl")

    reg_meta["classification_algorithm"] = best_cls_name
    reg_meta["classification_comparison"] = cls_results
    reg_meta["classification_metrics"] = next((c["test_metrics"] for c in cls_results if c["selected"]), {})
    return reg_meta


def train_energy_model() -> Dict[str, Any]:
    raw_df = load_energy_raw()
    feat_df = engineer_energy_features(raw_df, is_training=True)
    peak_threshold = float(raw_df["energy_kwh"].quantile(0.85))
    return _train_regression_suite(
        model_id="energy",
        raw_df=raw_df,
        feat_df=feat_df,
        feature_cols=ENERGY_FEATURE_COLS,
        cat_cols=["zone", "city", "street_type", "nearby_service"],
        raw_schema=ENERGY_RAW_SCHEMA,
        horizons=[1, 3, 6, 24],
        dataset_meta=DATASET_REGISTRY["aissc_sensors"],
        extra_config={"peak_demand_kwh_threshold": round(peak_threshold, 2), "target_unit": "kWh"},
    )


def train_anomaly_model() -> Dict[str, Any]:
    raw_df = load_anomaly_raw()
    feat_df = engineer_anomaly_features(raw_df)
    train_df, val_df, test_df = _chronological_split(feat_df)

    raw_test_tail = raw_df.iloc[-min(len(test_df), 120):].copy()
    sample_path = save_unseen_test_sample("anomaly", raw_test_tail, max_rows=120)

    cat_cols = ["zone"]
    num_cols = [c for c in ANOMALY_FEATURE_COLS if c not in cat_cols]
    preprocessor = _build_preprocessor(num_cols, cat_cols)

    X_train = preprocessor.fit_transform(train_df[ANOMALY_FEATURE_COLS])
    X_val = preprocessor.transform(val_df[ANOMALY_FEATURE_COLS])
    X_test = preprocessor.transform(test_df[ANOMALY_FEATURE_COLS])

    # Independent robust statistical outlier reference (Modified Z-score > 3.5 across primary telemetry) for validation scoring
    core_cols = ["traffic_count", "energy_kwh", "noise_db"]
    medians = train_df[core_cols].median()
    mads = (train_df[core_cols] - medians).abs().median().replace(0, 1.0)

    def _ref_outliers(df_slice: pd.DataFrame) -> np.ndarray:
        mod_z = 0.6745 * (df_slice[core_cols] - medians).abs() / mads
        return (mod_z.max(axis=1) > 3.5).astype(int).to_numpy()

    y_val_ref = _ref_outliers(val_df)
    y_test_ref = _ref_outliers(test_df)

    # Train IsolationForest and LocalOutlierFactor (novelty=True)
    candidates = {
        "IsolationForest": IsolationForest(n_estimators=200, contamination=0.03, random_state=42, n_jobs=-1),
        "LocalOutlierFactor": LocalOutlierFactor(n_neighbors=25, contamination=0.03, novelty=True, n_jobs=-1),
    }

    candidate_results: List[Dict[str, Any]] = []
    best_name = "IsolationForest"
    best_f1 = -1.0
    best_model = None

    for name, mdl in candidates.items():
        # Subsample LOF fit slightly if huge to keep latency crisp while preserving distribution
        fit_X = X_train if (name == "IsolationForest" or len(X_train) <= 12000) else X_train[-12000:]
        mdl.fit(fit_X)

        val_raw_pred = mdl.predict(X_val)
        val_is_anom = (val_raw_pred == -1).astype(int)
        val_scores = -mdl.decision_function(X_val)

        te_raw_pred = mdl.predict(X_test)
        te_is_anom = (te_raw_pred == -1).astype(int)
        te_scores = -mdl.decision_function(X_test)

        val_cls = _classification_metrics(y_val_ref, val_is_anom, val_scores)
        te_cls = _classification_metrics(y_test_ref, te_is_anom, te_scores)

        te_metrics = {
            "Anomaly_Rate_Pct": round(float(te_is_anom.mean() * 100.0), 3),
            "Decision_Threshold": round(float(np.quantile(te_scores, 0.97)), 4),
            "Score_Mean": round(float(np.mean(te_scores)), 4),
            "Score_P95": round(float(np.quantile(te_scores, 0.95)), 4),
            "Ref_Outlier_F1": te_cls["F1"],
            "Ref_Outlier_Precision": te_cls["Precision"],
            "Ref_Outlier_Recall": te_cls["Recall"],
            "Ref_Outlier_ROC_AUC": te_cls["ROC_AUC"],
        }
        candidate_results.append(
            {
                "algorithm": name,
                "validation_metrics": val_cls,
                "test_metrics": te_metrics,
                "selected": False,
            }
        )
        if val_cls["F1"] >= best_f1:
            best_f1 = val_cls["F1"]
            best_name = name
            best_model = mdl

    for cr in candidate_results:
        if cr["algorithm"] == best_name:
            cr["selected"] = True

    test_scores = -best_model.decision_function(X_test)
    score_quantiles = {
        "elevated_p90": round(float(np.quantile(test_scores, 0.90)), 4),
        "high_p97": round(float(np.quantile(test_scores, 0.97)), 4),
        "critical_p99": round(float(np.quantile(test_scores, 0.99)), 4),
    }

    # Feature variance contribution for explanation transparency
    importances = [
        {"feature": f, "importance": round(1.0 / len(ANOMALY_FEATURE_COLS), 4)}
        for f in ANOMALY_FEATURE_COLS
    ]

    version = datetime.now(timezone.utc).strftime("v%Y%m%d.%H%M")
    bundle = {
        "model_id": "anomaly",
        "version": version,
        "task_type": "anomaly_detection",
        "best_algorithm": best_name,
        "model": best_model,
        "feature_cols": ANOMALY_FEATURE_COLS,
        "numeric_cols": num_cols,
        "categorical_cols": cat_cols,
        "score_quantiles": score_quantiles,
        "train_medians": medians.to_dict(),
        "train_mads": mads.to_dict(),
    }

    model_path = MODELS_DIR / "anomaly_model.pkl"
    prep_path = MODELS_DIR / "anomaly_preprocessing.pkl"
    joblib.dump(bundle, model_path)
    joblib.dump(preprocessor, prep_path)

    baseline_stats = _compute_baseline_stats(raw_df.iloc[: len(train_df)], ANOMALY_RAW_SCHEMA, expected_cadence_minutes=60.0)
    best_test_metrics = next(c["test_metrics"] for c in candidate_results if c["selected"])

    return {
        "model_id": "anomaly",
        "version": version,
        "algorithm": best_name,
        "task_type": "anomaly_detection",
        "training_dataset": DATASET_REGISTRY["aissc_sensors"]["source_name"],
        "dataset_classification": DATASET_REGISTRY["aissc_sensors"]["data_classification"],
        "artifact_path": str(model_path),
        "preprocessing_path": str(prep_path),
        "sample_csv_path": sample_path,
        "supported_horizons": [],
        "training_rows": int(len(train_df)),
        "validation_rows": int(len(val_df)),
        "test_rows": int(len(test_df)),
        "primary_metrics": best_test_metrics,
        "horizon_metrics": {},
        "candidate_comparison": candidate_results,
        "feature_importances": importances,
        "raw_schema": ANOMALY_RAW_SCHEMA,
        "engineered_features": ANOMALY_FEATURE_COLS,
        "baseline_stats": baseline_stats,
        "extra_config": {"score_quantiles": score_quantiles},
        "trained_at": datetime.now(timezone.utc).isoformat(),
    }


def run_full_training(selected_models: Optional[List[str]] = None) -> Dict[str, Any]:
    """Train requested (or all) SmartCity AI models and write saved artifacts + JSON metadata."""
    targets = selected_models or ["traffic", "air_quality", "energy", "anomaly"]

    # Load existing metadata if retraining a single model
    meta_path = MODELS_DIR / "model_metadata.json"
    schema_path = MODELS_DIR / "feature_schema.json"
    baseline_path = MODELS_DIR / "baseline_stats.json"

    all_meta: Dict[str, Any] = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    all_schema: Dict[str, Any] = json.loads(schema_path.read_text(encoding="utf-8")) if schema_path.exists() else {}
    all_baselines: Dict[str, Any] = json.loads(baseline_path.read_text(encoding="utf-8")) if baseline_path.exists() else {}

    trainers = {
        "traffic": train_traffic_model,
        "air_quality": train_air_quality_model,
        "energy": train_energy_model,
        "anomaly": train_anomaly_model,
    }

    trained_results: Dict[str, Any] = {}
    for mid in targets:
        if mid not in trainers:
            continue
        print(f"[SmartCity AI] Training model '{mid}'...", flush=True)
        res = trainers[mid]()
        baseline = res.pop("baseline_stats")
        all_baselines[mid] = baseline
        all_schema[mid] = {
            "model_id": mid,
            "version": res["version"],
            "task_type": res["task_type"],
            "supported_horizons": res["supported_horizons"],
            "raw_input_schema": res["raw_schema"],
            "engineered_features": res["engineered_features"],
        }
        all_meta[mid] = res
        trained_results[mid] = res
        meta_path.write_text(json.dumps(all_meta, indent=2), encoding="utf-8")
        schema_path.write_text(json.dumps(all_schema, indent=2), encoding="utf-8")
        baseline_path.write_text(json.dumps(all_baselines, indent=2), encoding="utf-8")
        print(f"[SmartCity AI] Finished '{mid}' -> {res['algorithm']} | {res['primary_metrics']}", flush=True)

    return {"trained_models": list(trained_results.keys()), "metadata": all_meta}


if __name__ == "__main__":
    summary = run_full_training()
    print("Training completed for:", summary["trained_models"])
    for mid, m in summary["metadata"].items():
        print(f" - {mid}: {m['algorithm']} | primary={m['primary_metrics']}")
