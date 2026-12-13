from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from backend.ml.data_prep import parse_datetime_column


def _fast_ks_stat(sample1: np.ndarray, sample2: np.ndarray) -> float:
    """Fast exact two-sample Kolmogorov-Smirnov D-statistic using NumPy."""
    n1, n2 = len(sample1), len(sample2)
    if n1 == 0 or n2 == 0:
        return 0.0
    all_vals = np.concatenate([sample1, sample2])
    s1 = np.sort(sample1)
    s2 = np.sort(sample2)
    cdf1 = np.searchsorted(s1, all_vals, side="right") / n1
    cdf2 = np.searchsorted(s2, all_vals, side="right") / n2
    return float(np.max(np.abs(cdf1 - cdf2)))


def normalize_uploaded_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Standardize common date/time column aliases without fabricating missing values."""
    out = df.copy()
    out.columns = [str(c).strip() for c in out.columns]
    # Combine Date + Time into date_time if date_time is absent
    if "date_time" not in out.columns:
        if "timestamp" in out.columns:
            out["date_time"] = out["timestamp"]
        elif "Date" in out.columns and "Time" in out.columns:
            out["date_time"] = out["Date"].astype(str).str.strip() + " " + out["Time"].astype(str).str.strip()
        elif "date" in out.columns and "time" in out.columns:
            out["date_time"] = out["date"].astype(str).str.strip() + " " + out["time"].astype(str).str.strip()
    return out


def validate_dataframe_against_schema(
    df: pd.DataFrame,
    raw_schema: List[Dict[str, Any]],
    known_zones: Optional[List[str]] = None,
    file_name: str = "upload.csv",
    file_size_bytes: int = 0,
    max_mb: int = 25,
) -> Dict[str, Any]:
    errors: List[str] = []
    warnings: List[str] = []
    missing_fields: List[str] = []

    if file_name and not file_name.lower().endswith(".csv"):
        errors.append(f"Unsupported file type '{file_name}'. Only .csv files are accepted.")

    if file_size_bytes > max_mb * 1024 * 1024:
        errors.append(f"File size ({file_size_bytes / (1024 * 1024):.2f} MB) exceeds {max_mb} MB limit.")

    if df.empty:
        errors.append("Uploaded CSV contains 0 rows.")
        return {
            "is_valid": False,
            "errors": errors,
            "warnings": warnings,
            "missing_required_fields": missing_fields,
            "row_count": 0,
            "column_count": len(df.columns),
            "columns": list(df.columns),
            "null_counts": {},
            "unknown_zones": [],
        }

    norm_df = normalize_uploaded_dataframe(df)
    null_counts: Dict[str, int] = {}

    for col_spec in raw_schema:
        col = col_spec["name"]
        req = col_spec.get("required", True)
        dtype = col_spec.get("type", "float")

        if col not in norm_df.columns:
            if req:
                missing_fields.append(col)
            continue

        series = norm_df[col]
        n_null = int(series.isna().sum())
        null_counts[col] = n_null

        if req and n_null == len(norm_df):
            missing_fields.append(col)
            continue

        if req and n_null > 0:
            null_pct = (n_null / len(norm_df)) * 100.0
            if null_pct > 25.0:
                errors.append(f"Column '{col}' has {null_pct:.1f}% missing values (exceeds 25% maximum).")
            else:
                warnings.append(f"Column '{col}' has {n_null} missing values ({null_pct:.1f}%) — handled by saved training imputer.")

        if dtype == "datetime":
            parsed = parse_datetime_column(norm_df)
            bad_dt = int(parsed.isna().sum())
            if bad_dt == len(norm_df):
                errors.append(f"Column '{col}' contains no valid date/time values (expected YYYY-MM-DD HH:MM:SS).")
            elif bad_dt > 0:
                errors.append(f"Column '{col}' has {bad_dt} unparseable date/time entries.")
        elif dtype in ("float", "int"):
            numeric = pd.to_numeric(series.dropna(), errors="coerce")
            bad_num = int(numeric.isna().sum())
            if bad_num > 0:
                errors.append(f"Column '{col}' has {bad_num} non-numeric entries.")
            else:
                vmin = col_spec.get("min")
                vmax = col_spec.get("max")
                if vmin is not None and len(numeric) > 0 and float(numeric.min()) < float(vmin):
                    warnings.append(
                        f"Column '{col}' contains values below documented minimum ({float(numeric.min()):.2f} < {vmin})."
                    )
                if vmax is not None and len(numeric) > 0 and float(numeric.max()) > float(vmax):
                    warnings.append(
                        f"Column '{col}' contains values above documented maximum ({float(numeric.max()):.2f} > {vmax})."
                    )

    if missing_fields:
        errors.insert(
            0,
            "Prediction unavailable. Missing required fields: " + ", ".join(missing_fields),
        )

    unknown_zones: List[str] = []
    if known_zones and "zone" in norm_df.columns:
        uploaded_zones = set(norm_df["zone"].dropna().astype(str).unique())
        unknown_zones = sorted(list(uploaded_zones - set(known_zones)))
        if unknown_zones:
            warnings.append(
                f"Unseen zone identifier(s) detected: {', '.join(unknown_zones[:5])}. Categorical encoder will map unknown levels safely."
            )

    return {
        "is_valid": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "missing_required_fields": missing_fields,
        "row_count": int(len(norm_df)),
        "column_count": int(len(norm_df.columns)),
        "columns": list(norm_df.columns),
        "null_counts": null_counts,
        "unknown_zones": unknown_zones,
    }


def compute_data_drift(
    df: pd.DataFrame,
    model_id: str,
    baseline_stats: Dict[str, Any],
) -> Dict[str, Any]:
    """Compare uploaded data against training baseline stats for distribution, range, missing, category, and cadence drift."""
    norm_df = normalize_uploaded_dataframe(df)
    feature_reports: List[Dict[str, Any]] = []
    warnings: List[str] = []
    drift_scores: List[float] = []

    num_baselines = baseline_stats.get("numeric", {})
    for col, stats in num_baselines.items():
        if col not in norm_df.columns:
            continue
        series = pd.to_numeric(norm_df[col], errors="coerce")
        valid = series.dropna().to_numpy(dtype=float)
        miss_rate = float(series.isna().mean())
        train_miss = float(stats.get("missing_rate", 0.0))
        miss_delta = abs(miss_rate - train_miss)

        if len(valid) == 0:
            feature_reports.append(
                {
                    "feature": col,
                    "type": "numeric",
                    "drift_score": 1.0,
                    "status": "High",
                    "mean_shift_z": None,
                    "out_of_range_pct": 100.0,
                    "missing_rate_delta": round(miss_delta, 4),
                    "ks_statistic": None,
                }
            )
            drift_scores.append(1.0)
            continue

        train_mean = float(stats["mean"])
        train_std = max(float(stats["std"]), 1e-6)
        cur_mean = float(np.mean(valid))
        z_shift = abs(cur_mean - train_mean) / train_std

        q01 = float(stats["q01"])
        q99 = float(stats["q99"])
        out_of_range = float(np.mean((valid < q01) | (valid > q99)) * 100.0)

        # KS statistic against reference subsample stored in baseline_stats
        ref_sample = np.array(stats.get("ref_sample", []), dtype=float)
        ks_stat = 0.0
        if len(ref_sample) >= 10 and len(valid) >= 5:
            ks_stat = _fast_ks_stat(ref_sample, valid)

        # Combine KS, Z-shift, out-of-range, missing-rate delta into normalized [0, 1] feature drift score
        f_score = min(
            1.0,
            0.45 * ks_stat
            + 0.25 * min(z_shift / 3.0, 1.0)
            + 0.20 * min(out_of_range / 25.0, 1.0)
            + 0.10 * min(miss_delta / 0.2, 1.0),
        )
        f_status = "High" if f_score >= 0.55 else ("Moderate" if f_score >= 0.28 else "Low")
        if f_status != "Low":
            warnings.append(
                f"Feature '{col}' shows {f_status.lower()} drift (mean={cur_mean:.2f} vs train={train_mean:.2f}, KS={ks_stat:.2f}, out-of-range={out_of_range:.1f}%)."
            )

        feature_reports.append(
            {
                "feature": col,
                "type": "numeric",
                "drift_score": round(f_score, 4),
                "status": f_status,
                "train_mean": round(train_mean, 3),
                "current_mean": round(cur_mean, 3),
                "mean_shift_z": round(z_shift, 3),
                "out_of_range_pct": round(out_of_range, 2),
                "missing_rate_delta": round(miss_delta, 4),
                "ks_statistic": round(ks_stat, 4),
            }
        )
        drift_scores.append(f_score)

    # Categorical distribution & unseen categories
    cat_baselines = baseline_stats.get("categorical", {})
    for col, allowed_freq in cat_baselines.items():
        if col not in norm_df.columns:
            continue
        cur_vals = norm_df[col].dropna().astype(str)
        if len(cur_vals) == 0:
            continue
        known_cats = set(allowed_freq.keys())
        unseen = sorted(list(set(cur_vals.unique()) - known_cats))
        unseen_pct = float(cur_vals.isin(unseen).mean() * 100.0) if unseen else 0.0
        # Total variation distance on known categories
        cur_dist = cur_vals.value_counts(normalize=True).to_dict()
        all_keys = set(known_cats) | set(cur_dist.keys())
        tvd = 0.5 * sum(abs(float(allowed_freq.get(k, 0.0)) - float(cur_dist.get(k, 0.0))) for k in all_keys)
        c_score = min(1.0, 0.6 * tvd + 0.4 * (unseen_pct / 50.0))
        c_status = "High" if c_score >= 0.55 else ("Moderate" if c_score >= 0.28 else "Low")
        if unseen:
            warnings.append(f"Categorical feature '{col}' contains unseen category value(s): {', '.join(unseen[:5])}.")
        feature_reports.append(
            {
                "feature": col,
                "type": "categorical",
                "drift_score": round(c_score, 4),
                "status": c_status,
                "unseen_categories": unseen,
                "unseen_pct": round(unseen_pct, 2),
                "tv_distance": round(tvd, 4),
            }
        )
        drift_scores.append(c_score)

    # Time-frequency / cadence check
    expected_minutes = float(baseline_stats.get("expected_cadence_minutes", 60.0))
    dt = parse_datetime_column(norm_df).dropna().sort_values()
    cadence_minutes = None
    if len(dt) >= 3:
        diffs = dt.diff().dropna().dt.total_seconds() / 60.0
        diffs = diffs[diffs > 0]
        if len(diffs) > 0:
            cadence_minutes = float(diffs.median())
            cadence_ratio = abs(cadence_minutes - expected_minutes) / max(expected_minutes, 1.0)
            if cadence_ratio > 0.5:
                warnings.append(
                    f"Sampling cadence differs from training baseline (uploaded median={cadence_minutes:.1f} min vs training={expected_minutes:.1f} min)."
                )
                drift_scores.append(min(1.0, cadence_ratio * 0.4))

    overall_score = float(np.mean(drift_scores)) if drift_scores else 0.0
    if overall_score >= 0.50 or any(r["status"] == "High" for r in feature_reports):
        overall_status = "High"
        warnings.insert(0, "Significant data drift detected. Prediction reliability may be reduced.")
    elif overall_score >= 0.25 or any(r["status"] == "Moderate" for r in feature_reports):
        overall_status = "Moderate"
        warnings.insert(0, "Moderate distribution shift detected relative to training baseline.")
    else:
        overall_status = "Low"

    return {
        "model_id": model_id,
        "overall_status": overall_status,
        "drift_score": round(overall_score, 4),
        "expected_cadence_minutes": expected_minutes,
        "detected_cadence_minutes": round(cadence_minutes, 2) if cadence_minutes is not None else None,
        "feature_drifts": feature_reports,
        "warnings": warnings,
    }
