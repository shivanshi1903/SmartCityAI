from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from backend.config import RAW_DATA_DIR, SAMPLES_DATA_DIR


# ---------------------------------------------------------------------------
# Dataset Provenance Registry (Truthful, Never Claimed as Live Municipal Data)
# ---------------------------------------------------------------------------
DATASET_REGISTRY: Dict[str, Dict[str, Any]] = {
    "metro_traffic": {
        "slug": "metro_traffic",
        "name": "Metro Interstate Traffic & Weather Volume",
        "domain": "traffic",
        "data_classification": "Historical Reference Data",
        "source_name": "UCI / Kaggle Metro Interstate Traffic Volume (I-94)",
        "file_name": "Metro_Interstate_Traffic_Volume.csv",
        "default_zone": "I-94-Metro-Corridor",
        "city": "Minneapolis-St. Paul",
        "lat": 44.9537,
        "lon": -93.0900,
    },
    "citypulse_air": {
        "slug": "citypulse_air",
        "name": "CityPulse Urban Air Quality Sensor Stream",
        "domain": "air_quality",
        "data_classification": "Historical Reference Data",
        "source_name": "CityPulse / Kaggle Aarhus Pollution Sensor Benchmark",
        "file_name": "pollutionData1.csv",
        "default_zone": "Aarhus-Pollution-01",
        "city": "Aarhus",
        "lat": 56.1324,
        "lon": 10.2128,
    },
    "aissc_sensors": {
        "slug": "aissc_sensors",
        "name": "AISSC Hybrid Multi-Zone Smart City Sensors",
        "domain": "energy_and_anomaly",
        "data_classification": "Simulated Benchmark Data",
        "source_name": "AISSC Hybrid Smart City Sensor Benchmark (Istanbul & Ankara)",
        "file_name": "AISSC-Hybrid Dataset for SC_Sensors.csv",
        "default_zone": "IST-ENER-002",
        "city": "Istanbul / Ankara",
        "lat": 41.0082,
        "lon": 28.9784,
    },
}


# ---------------------------------------------------------------------------
# Deterministic EPA-Style AQI Calculation from Pollutant Readings
# ---------------------------------------------------------------------------
def _piecewise_aqi(val: float, breakpoints: List[Tuple[float, float, int, int]]) -> float:
    if pd.isna(val):
        return np.nan
    v = max(0.0, float(val))
    for c_lo, c_hi, i_lo, i_hi in breakpoints:
        if c_lo <= v <= c_hi:
            return ((i_hi - i_lo) / (c_hi - c_lo)) * (v - c_lo) + i_lo
    return 500.0


PM25_BP = [
    (0.0, 12.0, 0, 50),
    (12.0, 35.4, 51, 100),
    (35.4, 55.4, 101, 150),
    (55.4, 150.4, 151, 200),
    (150.4, 250.4, 201, 300),
    (250.4, 500.4, 301, 500),
]

O3_BP = [
    (0.0, 54.0, 0, 50),
    (54.0, 70.0, 51, 100),
    (70.0, 85.0, 101, 150),
    (85.0, 105.0, 151, 200),
    (105.0, 200.0, 201, 300),
    (200.0, 500.0, 301, 500),
]

NO2_BP = [
    (0.0, 53.0, 0, 50),
    (53.0, 100.0, 51, 100),
    (100.0, 360.0, 101, 150),
    (360.0, 649.0, 151, 200),
    (649.0, 1249.0, 201, 300),
    (1249.0, 2049.0, 301, 500),
]

SO2_BP = [
    (0.0, 35.0, 0, 50),
    (35.0, 75.0, 51, 100),
    (75.0, 185.0, 101, 150),
    (185.0, 304.0, 151, 200),
    (304.0, 604.0, 201, 300),
    (604.0, 1004.0, 301, 500),
]


def compute_aqi_from_pollutants(
    pm: pd.Series, o3: pd.Series, no2: pd.Series, so2: pd.Series
) -> pd.Series:
    """Compute composite AQI deterministically from pollutant sub-indices."""
    sub_pm = pm.apply(lambda v: _piecewise_aqi(v, PM25_BP))
    sub_o3 = o3.apply(lambda v: _piecewise_aqi(v, O3_BP))
    sub_no2 = no2.apply(lambda v: _piecewise_aqi(v, NO2_BP))
    sub_so2 = so2.apply(lambda v: _piecewise_aqi(v, SO2_BP))
    stacked = pd.concat([sub_pm, sub_o3, sub_no2, sub_so2], axis=1)
    return stacked.max(axis=1).round(2)


def classify_aqi_category(aqi_val: float) -> str:
    if aqi_val <= 50:
        return "Good"
    if aqi_val <= 100:
        return "Moderate"
    if aqi_val <= 150:
        return "Unhealthy for Sensitive"
    if aqi_val <= 200:
        return "Unhealthy"
    if aqi_val <= 300:
        return "Very Unhealthy"
    return "Hazardous"


def classify_traffic_congestion(volume: float, quantiles: Dict[str, float]) -> str:
    if volume <= quantiles.get("q25", 1200):
        return "Low"
    if volume <= quantiles.get("q50", 3300):
        return "Moderate"
    if volume <= quantiles.get("q75", 4900):
        return "Heavy"
    return "Severe"


# ---------------------------------------------------------------------------
# Timestamp Parsing Helper
# ---------------------------------------------------------------------------
def parse_datetime_column(df: pd.DataFrame) -> pd.Series:
    if "date_time" in df.columns:
        dt = pd.to_datetime(df["date_time"], errors="coerce", dayfirst=False)
        if dt.isna().mean() > 0.3:
            dt2 = pd.to_datetime(df["date_time"], format="%d-%m-%Y %H:%M", errors="coerce")
            dt = dt.fillna(dt2)
        return dt
    if "timestamp" in df.columns:
        return pd.to_datetime(df["timestamp"], errors="coerce")
    if "Date" in df.columns and "Time" in df.columns:
        return pd.to_datetime(df["Date"].astype(str) + " " + df["Time"].astype(str), errors="coerce")
    if "date" in df.columns and "time" in df.columns:
        return pd.to_datetime(df["date"].astype(str) + " " + df["time"].astype(str), errors="coerce")
    if "Date" in df.columns:
        return pd.to_datetime(df["Date"], errors="coerce")
    return pd.Series([pd.NaT] * len(df), index=df.index)


def _add_calendar_features(df: pd.DataFrame, dt_col: str = "dt") -> pd.DataFrame:
    out = df.copy()
    dt = pd.to_datetime(out[dt_col])
    out["hour"] = dt.dt.hour.astype(float)
    out["dayofweek"] = dt.dt.dayofweek.astype(float)
    out["month"] = dt.dt.month.astype(float)
    out["is_weekend"] = (dt.dt.dayofweek >= 5).astype(float)
    out["hour_sin"] = np.sin(2 * np.pi * out["hour"] / 24.0)
    out["hour_cos"] = np.cos(2 * np.pi * out["hour"] / 24.0)
    out["dow_sin"] = np.sin(2 * np.pi * out["dayofweek"] / 7.0)
    out["dow_cos"] = np.cos(2 * np.pi * out["dayofweek"] / 7.0)
    return out


# ---------------------------------------------------------------------------
# 1. TRAFFIC DATASET & FEATURE ENGINEERING
# ---------------------------------------------------------------------------
TRAFFIC_RAW_SCHEMA = [
    {"name": "date_time", "type": "datetime", "required": True, "description": "Observation timestamp (YYYY-MM-DD HH:MM:SS)"},
    {"name": "zone", "type": "string", "required": False, "description": "Traffic corridor or zone identifier"},
    {"name": "temp_c", "type": "float", "required": True, "min": -45.0, "max": 55.0, "description": "Ambient temperature in Celsius"},
    {"name": "rain_1h", "type": "float", "required": True, "min": 0.0, "max": 250.0, "description": "Rainfall in last 1h (mm)"},
    {"name": "snow_1h", "type": "float", "required": True, "min": 0.0, "max": 100.0, "description": "Snowfall in last 1h (mm)"},
    {"name": "clouds_all", "type": "float", "required": True, "min": 0.0, "max": 100.0, "description": "Cloud cover percentage (0-100)"},
    {"name": "weather_main", "type": "string", "required": True, "description": "Primary weather condition (Clear, Clouds, Rain, Snow, Mist, Haze, Drizzle, Fog)"},
    {"name": "is_holiday", "type": "int", "required": True, "min": 0, "max": 1, "description": "Public holiday indicator (0 or 1)"},
    {"name": "traffic_volume", "type": "float", "required": True, "min": 0.0, "max": 20000.0, "description": "Observed hourly vehicle count (historical anchor for lag/rolling features)"},
]

TRAFFIC_FEATURE_COLS = [
    "temp_c",
    "rain_1h",
    "snow_1h",
    "clouds_all",
    "is_holiday",
    "hour",
    "dayofweek",
    "month",
    "is_weekend",
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
    "lag_1h",
    "lag_2h",
    "lag_3h",
    "lag_24h",
    "rolling_mean_3h",
    "rolling_mean_24h",
    "rolling_std_24h",
    "weather_main",
]


def load_traffic_raw() -> pd.DataFrame:
    path = RAW_DATA_DIR / DATASET_REGISTRY["metro_traffic"]["file_name"]
    df = pd.read_csv(path)
    df["dt"] = pd.to_datetime(df["date_time"], format="%d-%m-%Y %H:%M", errors="coerce")
    df = df.dropna(subset=["dt"]).sort_values("dt")
    # Deduplicate hourly timestamps (multiple weather rows per hour in UCI dataset)
    df = df.groupby("dt", as_index=False).agg(
        {
            "traffic_volume": "mean",
            "holiday": "first",
            "temp": "mean",
            "rain_1h": "mean",
            "snow_1h": "mean",
            "clouds_all": "mean",
            "weather_main": "first",
        }
    )
    df["date_time"] = df["dt"].dt.strftime("%Y-%m-%d %H:%M:%S")
    df["zone"] = DATASET_REGISTRY["metro_traffic"]["default_zone"]
    # Clean sensor glitches in temp (Kelvin 0K entries) & extreme rain spike (>200mm/h)
    df["temp_c"] = (df["temp"] - 273.15).clip(lower=-40.0, upper=50.0)
    df["rain_1h"] = df["rain_1h"].clip(lower=0.0, upper=150.0)
    df["snow_1h"] = df["snow_1h"].clip(lower=0.0, upper=50.0)
    df["clouds_all"] = df["clouds_all"].clip(lower=0.0, upper=100.0)
    df["is_holiday"] = (df["holiday"].notna() & (df["holiday"].astype(str) != "None")).astype(int)
    df["weather_main"] = df["weather_main"].fillna("Clear").astype(str)
    return df[["date_time", "dt", "zone", "temp_c", "rain_1h", "snow_1h", "clouds_all", "weather_main", "is_holiday", "traffic_volume"]].reset_index(drop=True)


def engineer_traffic_features(df: pd.DataFrame, is_training: bool = True) -> pd.DataFrame:
    out = df.copy()
    if "dt" not in out.columns:
        out["dt"] = parse_datetime_column(out)
    out = out.sort_values("dt").reset_index(drop=True)
    out = _add_calendar_features(out, "dt")
    if "zone" not in out.columns:
        out["zone"] = DATASET_REGISTRY["metro_traffic"]["default_zone"]
    if "weather_main" not in out.columns:
        out["weather_main"] = "Clear"
    out["weather_main"] = out["weather_main"].fillna("Clear").astype(str)
    out["is_holiday"] = pd.to_numeric(out["is_holiday"], errors="coerce").fillna(0).astype(float)

    # Lag & rolling features computed strictly from past observations (shifted >=1 during training? Wait:
    # For horizon h>=1 forecasting at time t, current & past traffic_volume(t, t-1, t-2, t-23) are known at forecast origin t!
    # For single-step evaluation on historical rows t, we align target y_h = traffic_volume(t + h), so at row t we use lag_1h = traffic_volume(t), lag_2h = traffic_volume(t-1), etc.!
    vol = pd.to_numeric(out["traffic_volume"], errors="coerce")
    out["lag_1h"] = vol
    out["lag_2h"] = vol.shift(1)
    out["lag_3h"] = vol.shift(2)
    out["lag_24h"] = vol.shift(23)
    out["rolling_mean_3h"] = vol.rolling(3, min_periods=1).mean()
    out["rolling_mean_24h"] = vol.rolling(24, min_periods=1).mean()
    out["rolling_std_24h"] = vol.rolling(24, min_periods=2).std().fillna(0.0)

    if is_training:
        for h in [1, 3, 6, 24]:
            out[f"target_h{h}"] = vol.shift(-h)
    return out


# ---------------------------------------------------------------------------
# 2. AIR QUALITY DATASET & FEATURE ENGINEERING
# ---------------------------------------------------------------------------
AIR_QUALITY_RAW_SCHEMA = [
    {"name": "date_time", "type": "datetime", "required": True, "description": "Observation timestamp (YYYY-MM-DD HH:MM:SS)"},
    {"name": "zone", "type": "string", "required": False, "description": "Monitoring station / zone identifier"},
    {"name": "ozone", "type": "float", "required": True, "min": 0.0, "max": 600.0, "description": "Ozone (O3) concentration (ppb / ug/m3)"},
    {"name": "particullate_matter", "type": "float", "required": True, "min": 0.0, "max": 1000.0, "description": "Particulate Matter concentration (ug/m3)"},
    {"name": "carbon_monoxide", "type": "float", "required": True, "min": 0.0, "max": 1000.0, "description": "Carbon Monoxide (CO) sensor reading"},
    {"name": "sulfure_dioxide", "type": "float", "required": True, "min": 0.0, "max": 1000.0, "description": "Sulfur Dioxide (SO2) sensor reading"},
    {"name": "nitrogen_dioxide", "type": "float", "required": True, "min": 0.0, "max": 1500.0, "description": "Nitrogen Dioxide (NO2) sensor reading"},
]

AIR_QUALITY_FEATURE_COLS = [
    "ozone",
    "particullate_matter",
    "carbon_monoxide",
    "sulfure_dioxide",
    "nitrogen_dioxide",
    "current_aqi",
    "hour",
    "dayofweek",
    "month",
    "is_weekend",
    "hour_sin",
    "hour_cos",
    "aqi_lag_1h",
    "aqi_lag_3h",
    "aqi_lag_24h",
    "aqi_rolling_mean_6h",
    "aqi_rolling_std_6h",
    "pm_rolling_mean_6h",
]


def load_air_quality_raw() -> pd.DataFrame:
    path = RAW_DATA_DIR / DATASET_REGISTRY["citypulse_air"]["file_name"]
    df = pd.read_csv(path)
    df["dt"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df = df.dropna(subset=["dt"]).sort_values("dt")
    # Resample 5-minute CityPulse stream to clean hourly readings for 1h/3h/6h/24h forecasting
    df = df.set_index("dt")[["ozone", "particullate_matter", "carbon_monoxide", "sulfure_dioxide", "nitrogen_dioxide"]].resample("1h").mean().dropna().reset_index()
    df["date_time"] = df["dt"].dt.strftime("%Y-%m-%d %H:%M:%S")
    df["zone"] = DATASET_REGISTRY["citypulse_air"]["default_zone"]
    return df[["date_time", "dt", "zone", "ozone", "particullate_matter", "carbon_monoxide", "sulfure_dioxide", "nitrogen_dioxide"]].reset_index(drop=True)


def engineer_air_quality_features(df: pd.DataFrame, is_training: bool = True) -> pd.DataFrame:
    out = df.copy()
    if "dt" not in out.columns:
        out["dt"] = parse_datetime_column(out)
    out = out.sort_values("dt").reset_index(drop=True)
    out = _add_calendar_features(out, "dt")
    if "zone" not in out.columns:
        out["zone"] = DATASET_REGISTRY["citypulse_air"]["default_zone"]

    for col in ["ozone", "particullate_matter", "carbon_monoxide", "sulfure_dioxide", "nitrogen_dioxide"]:
        out[col] = pd.to_numeric(out[col], errors="coerce")

    out["current_aqi"] = compute_aqi_from_pollutants(
        out["particullate_matter"],
        out["ozone"],
        out["nitrogen_dioxide"],
        out["sulfure_dioxide"],
    )
    out["aqi_lag_1h"] = out["current_aqi"]
    out["aqi_lag_3h"] = out["current_aqi"].shift(2)
    out["aqi_lag_24h"] = out["current_aqi"].shift(23)
    out["aqi_rolling_mean_6h"] = out["current_aqi"].rolling(6, min_periods=1).mean()
    out["aqi_rolling_std_6h"] = out["current_aqi"].rolling(6, min_periods=2).std().fillna(0.0)
    out["pm_rolling_mean_6h"] = out["particullate_matter"].rolling(6, min_periods=1).mean()

    if is_training:
        for h in [1, 3, 6, 24]:
            out[f"target_h{h}"] = out["current_aqi"].shift(-h)
        # Classification target: High-Pollution Period in next hour (AQI >= 200 Unhealthy or top quartile)
        out["target_high_pollution"] = (out["target_h1"] >= 200.0).astype(int)
    return out


# ---------------------------------------------------------------------------
# 3. ENERGY DATASET & FEATURE ENGINEERING
# ---------------------------------------------------------------------------
ENERGY_RAW_SCHEMA = [
    {"name": "date_time", "type": "datetime", "required": True, "description": "Observation timestamp (YYYY-MM-DD HH:MM:SS)"},
    {"name": "zone", "type": "string", "required": True, "description": "Energy grid zone / meter ID (e.g., IST-ENER-002, ANK-ENER-002)"},
    {"name": "city", "type": "string", "required": True, "description": "City identifier (e.g., Istanbul, Ankara)"},
    {"name": "street_type", "type": "string", "required": True, "description": "Street classification (e.g., Ana Cadde, Ticari Alan, Yerleşim Alanı, Park Alanı)"},
    {"name": "nearby_service", "type": "string", "required": True, "description": "Nearby urban facility (e.g., AVM, Ofis Binası, Hastane, Okul)"},
    {"name": "energy_kwh", "type": "float", "required": True, "min": 0.0, "max": 2000.0, "description": "Observed hourly energy consumption (kWh)"},
]

ENERGY_FEATURE_COLS = [
    "hour",
    "dayofweek",
    "month",
    "is_weekend",
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
    "lag_1h",
    "lag_2h",
    "lag_3h",
    "lag_24h",
    "rolling_mean_6h",
    "rolling_mean_24h",
    "rolling_std_24h",
    "zone",
    "city",
    "street_type",
    "nearby_service",
]


def load_energy_raw() -> pd.DataFrame:
    path = RAW_DATA_DIR / DATASET_REGISTRY["aissc_sensors"]["file_name"]
    raw = pd.read_csv(path)
    # Column order in AISSC-Hybrid:
    # 0: City, 1: Sensor ID, 2: Lat, 3: Lon, 4: Date/Time, 5: Sensor Type, 6: Street Type, 7: Nearby Services, 8: Traffic, 9: kWh, 10: Occupancy, 11: Noise
    c_city, c_sensor, _, _, c_dt, c_type, c_street, c_srv, _, c_kwh, _, _ = raw.columns[:12]
    ener = raw[raw[c_type] == "Enerji Metre"].copy()
    ener["dt"] = pd.to_datetime(ener[c_dt], errors="coerce")
    ener["energy_kwh"] = pd.to_numeric(ener[c_kwh], errors="coerce")
    ener = ener.dropna(subset=["dt", "energy_kwh"]).copy()
    # Clip extreme sensor spike glitches (> 99.5th percentile) during forecasting prep while keeping raw intact for anomaly model
    p995 = ener["energy_kwh"].quantile(0.995)
    ener["energy_kwh"] = ener["energy_kwh"].clip(lower=0.0, upper=float(p995))
    ener = ener.rename(
        columns={
            c_city: "city",
            c_sensor: "zone",
            c_street: "street_type",
            c_srv: "nearby_service",
        }
    )
    ener["date_time"] = ener["dt"].dt.strftime("%Y-%m-%d %H:%M:%S")
    ener = ener.sort_values(["zone", "dt"]).reset_index(drop=True)
    return ener[["date_time", "dt", "zone", "city", "street_type", "nearby_service", "energy_kwh"]]


def engineer_energy_features(df: pd.DataFrame, is_training: bool = True) -> pd.DataFrame:
    out = df.copy()
    if "dt" not in out.columns:
        out["dt"] = parse_datetime_column(out)
    if "zone" not in out.columns:
        out["zone"] = "IST-ENER-002"
    if "city" not in out.columns:
        out["city"] = "Istanbul"
    if "street_type" not in out.columns:
        out["street_type"] = "Ana Cadde"
    if "nearby_service" not in out.columns:
        out["nearby_service"] = "Ofis Binası"

    out = out.sort_values(["zone", "dt"]).reset_index(drop=True)
    out = _add_calendar_features(out, "dt")
    out["energy_kwh"] = pd.to_numeric(out["energy_kwh"], errors="coerce")

    grp = out.groupby("zone")["energy_kwh"]
    out["lag_1h"] = out["energy_kwh"]
    out["lag_2h"] = grp.shift(1)
    out["lag_3h"] = grp.shift(2)
    out["lag_24h"] = grp.shift(23)
    out["rolling_mean_6h"] = grp.transform(lambda s: s.rolling(6, min_periods=1).mean())
    out["rolling_mean_24h"] = grp.transform(lambda s: s.rolling(24, min_periods=1).mean())
    out["rolling_std_24h"] = grp.transform(lambda s: s.rolling(24, min_periods=2).std()).fillna(0.0)

    if is_training:
        for h in [1, 3, 6, 24]:
            out[f"target_h{h}"] = grp.shift(-h)
    return out


# ---------------------------------------------------------------------------
# 4. ANOMALY DETECTION DATASET & FEATURE ENGINEERING
# ---------------------------------------------------------------------------
ANOMALY_RAW_SCHEMA = [
    {"name": "date_time", "type": "datetime", "required": True, "description": "Observation timestamp (YYYY-MM-DD HH:MM:SS)"},
    {"name": "zone", "type": "string", "required": True, "description": "City or zone identifier (e.g., Istanbul, Ankara)"},
    {"name": "traffic_count", "type": "float", "required": True, "min": 0.0, "max": 10000.0, "description": "Hourly vehicle count"},
    {"name": "energy_kwh", "type": "float", "required": True, "min": 0.0, "max": 5000.0, "description": "Hourly energy usage (kWh)"},
    {"name": "noise_db", "type": "float", "required": True, "min": 0.0, "max": 200.0, "description": "Ambient noise level (dB)"},
]

ANOMALY_FEATURE_COLS = [
    "traffic_count",
    "energy_kwh",
    "noise_db",
    "hour",
    "is_weekend",
    "traffic_to_energy_ratio",
    "traffic_diff_1h",
    "energy_diff_1h",
    "noise_diff_1h",
    "zone",
]


def load_anomaly_raw() -> pd.DataFrame:
    path = RAW_DATA_DIR / DATASET_REGISTRY["aissc_sensors"]["file_name"]
    raw = pd.read_csv(path)
    c_city, _, _, _, c_dt, c_type, _, _, c_traf, c_kwh, _, c_noise = raw.columns[:12]
    raw["dt"] = pd.to_datetime(raw[c_dt], errors="coerce")
    raw = raw.dropna(subset=["dt"])

    traf = raw[raw[c_type] == "Trafik Sayacı"].groupby([c_city, "dt"])[c_traf].mean().rename("traffic_count")
    ener = raw[raw[c_type] == "Enerji Metre"].groupby([c_city, "dt"])[c_kwh].mean().rename("energy_kwh")
    env = raw[raw[c_type] == "Çevre Sensörü"].groupby([c_city, "dt"])[c_noise].mean().rename("noise_db")

    merged = pd.concat([traf, ener, env], axis=1).dropna().reset_index()
    merged = merged.rename(columns={c_city: "zone"}).sort_values(["zone", "dt"]).reset_index(drop=True)
    merged["date_time"] = merged["dt"].dt.strftime("%Y-%m-%d %H:%M:%S")
    return merged[["date_time", "dt", "zone", "traffic_count", "energy_kwh", "noise_db"]]


def engineer_anomaly_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "dt" not in out.columns:
        out["dt"] = parse_datetime_column(out)
    if "zone" not in out.columns:
        out["zone"] = "Istanbul"
    out = out.sort_values(["zone", "dt"]).reset_index(drop=True)
    out = _add_calendar_features(out, "dt")
    for col in ["traffic_count", "energy_kwh", "noise_db"]:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    out["traffic_to_energy_ratio"] = out["traffic_count"] / (out["energy_kwh"] + 1.0)
    grp = out.groupby("zone")
    out["traffic_diff_1h"] = grp["traffic_count"].diff().fillna(0.0)
    out["energy_diff_1h"] = grp["energy_kwh"].diff().fillna(0.0)
    out["noise_diff_1h"] = grp["noise_db"].diff().fillna(0.0)
    return out


# ---------------------------------------------------------------------------
# Extract Real Zone Catalog from Datasets
# ---------------------------------------------------------------------------
def extract_dataset_zones() -> List[Dict[str, Any]]:
    zones_list: List[Dict[str, Any]] = []

    # 1. AISSC Hybrid Real Sensors (Istanbul & Ankara)
    aissc_path = RAW_DATA_DIR / DATASET_REGISTRY["aissc_sensors"]["file_name"]
    if aissc_path.exists():
        raw = pd.read_csv(aissc_path)
        c_city, c_sensor, c_lat, c_lon, _, c_type, c_street, _, c_traf, c_kwh, _, c_noise = raw.columns[:12]
        # Clean invalid GPS outliers (valid Turkey lat ~36-42, lon ~26-45)
        valid_geo = raw[(raw[c_lat].between(35, 43)) & (raw[c_lon].between(25, 45))]
        geo_med = valid_geo.groupby(c_sensor)[[c_lat, c_lon]].median().to_dict(orient="index")

        for sensor_id, grp in raw.groupby(c_sensor):
            city = str(grp[c_city].iloc[0])
            s_type = str(grp[c_type].iloc[0])
            street = str(grp[c_street].iloc[0])
            lat = float(geo_med.get(sensor_id, {}).get(c_lat, 41.0))
            lon = float(geo_med.get(sensor_id, {}).get(c_lon, 29.0))
            traf_mean = grp[c_traf].dropna().mean()
            kwh_mean = grp[c_kwh].dropna().mean()
            noise_mean = grp[c_noise].dropna().mean()
            zones_list.append(
                {
                    "zone_code": str(sensor_id),
                    "zone_name": f"{city} - {sensor_id} ({street})",
                    "city": city,
                    "street_type": street,
                    "latitude": round(lat, 5),
                    "longitude": round(lon, 5),
                    "sensor_types": [s_type],
                    "latest_traffic": round(float(traf_mean), 2) if not pd.isna(traf_mean) else None,
                    "latest_aqi": None,
                    "latest_energy_kwh": round(float(kwh_mean), 2) if not pd.isna(kwh_mean) else None,
                    "noise_db": round(float(noise_mean), 2) if not pd.isna(noise_mean) else None,
                    "data_label": "Simulated Benchmark Data",
                }
            )

    # 2. Metro Interstate Traffic Corridor
    if (RAW_DATA_DIR / DATASET_REGISTRY["metro_traffic"]["file_name"]).exists():
        tdf = load_traffic_raw()
        zones_list.append(
            {
                "zone_code": DATASET_REGISTRY["metro_traffic"]["default_zone"],
                "zone_name": "I-94 Metro Interstate Corridor",
                "city": DATASET_REGISTRY["metro_traffic"]["city"],
                "street_type": "Interstate Highway",
                "latitude": DATASET_REGISTRY["metro_traffic"]["lat"],
                "longitude": DATASET_REGISTRY["metro_traffic"]["lon"],
                "sensor_types": ["Traffic Loop Detector", "Weather Station"],
                "latest_traffic": round(float(tdf["traffic_volume"].tail(24).mean()), 2),
                "latest_aqi": None,
                "latest_energy_kwh": None,
                "data_label": "Historical Reference Data",
            }
        )

    # 3. CityPulse Aarhus Air Quality Corridor
    if (RAW_DATA_DIR / DATASET_REGISTRY["citypulse_air"]["file_name"]).exists():
        adf = load_air_quality_raw()
        aqi_series = compute_aqi_from_pollutants(
            adf["particullate_matter"], adf["ozone"], adf["nitrogen_dioxide"], adf["sulfure_dioxide"]
        )
        zones_list.append(
            {
                "zone_code": DATASET_REGISTRY["citypulse_air"]["default_zone"],
                "zone_name": "Aarhus Urban Air Monitoring Station 01",
                "city": DATASET_REGISTRY["citypulse_air"]["city"],
                "street_type": "Urban Arterial",
                "latitude": DATASET_REGISTRY["citypulse_air"]["lat"],
                "longitude": DATASET_REGISTRY["citypulse_air"]["lon"],
                "sensor_types": ["Air Quality Multi-Sensor"],
                "latest_traffic": None,
                "latest_aqi": round(float(aqi_series.tail(24).mean()), 2),
                "latest_energy_kwh": None,
                "data_label": "Historical Reference Data",
            }
        )

    return zones_list


def save_unseen_test_sample(model_id: str, test_raw_df: pd.DataFrame, max_rows: int = 120) -> str:
    """Export tail slice of held-out test split as an unseen compatible CSV for demonstration."""
    SAMPLES_DATA_DIR.mkdir(parents=True, exist_ok=True)
    sample = test_raw_df.tail(max_rows).copy()
    if "dt" in sample.columns:
        sample = sample.drop(columns=["dt"])
    out_path = SAMPLES_DATA_DIR / f"{model_id}_unseen_test_sample.csv"
    sample.to_csv(out_path, index=False)
    return str(out_path)
