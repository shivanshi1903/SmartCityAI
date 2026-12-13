import React, { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { ArrowUpRight, Car, Wind, Zap } from "lucide-react";
import {
  Area,
  CartesianGrid,
  ComposedChart,
  Line,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { api } from "../api/client";
import { ProvenanceBadge, RiskBadge } from "../components/StatusBadges";

interface DomainPageProps {
  domain: "traffic" | "air_quality" | "energy";
}

const CONFIG = {
  traffic: {
    title: "Traffic Intelligence",
    subtitle: "Multi-horizon vehicle volume forecasting (Next 1h, 3h, 6h, 24h) and congestion classification.",
    icon: Car,
    unit: "veh/h",
    valueKey: "traffic_value",
  },
  air_quality: {
    title: "Air Quality Intelligence",
    subtitle: "Pollutant-derived EPA AQI forecasting and High-Pollution Period classification.",
    icon: Wind,
    unit: "AQI",
    valueKey: "aqi_value",
  },
  energy: {
    title: "Energy Intelligence",
    subtitle: "Hourly urban grid load forecasting (kWh), peak demand alerts, and energy anomaly screening.",
    icon: Zap,
    unit: "kWh",
    valueKey: "energy_kwh",
  },
};

export const DomainIntelligencePage: React.FC<DomainPageProps> = ({ domain }) => {
  const cfg = CONFIG[domain];
  const Icon = cfg.icon;
  const [modelMeta, setModelMeta] = useState<any>(null);
  const [readings, setReadings] = useState<any[]>([]);
  const [latestBatch, setLatestBatch] = useState<any>(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    setLoading(true);
    Promise.all([
      api.modelDetail(domain).catch(() => null),
      api.explorer(domain, undefined, 96).catch(() => ({ readings: [] })),
      api.predictionHistory(20).catch(() => ({ batches: [] })),
    ])
      .then(async ([m, exp, hist]) => {
        setModelMeta(m);
        setReadings(exp.readings || []);
        const match = (hist.batches || []).find((b: any) => b.model_id === domain);
        if (match) {
          const full = await api.predictionBatch(match.batch_id).catch(() => null);
          setLatestBatch(full);
        } else {
          setLatestBatch(null);
        }
      })
      .finally(() => setLoading(false));
  }, [domain]);

  const combinedSeries = React.useMemo(() => {
    if (latestBatch && latestBatch.forecast_points?.length) {
      const hist = (latestBatch.historical_series || []).slice(-36).map((h: any) => ({
        timestamp: h.timestamp,
        historical: h.actual_value,
        forecast: null,
        upper: null,
      }));
      const fc = (latestBatch.forecast_points || []).map((f: any) => ({
        timestamp: `${f.forecast_timestamp} (+${f.horizon_hours}h)`,
        historical: null,
        forecast: f.predicted_value,
        upper: f.upper_bound,
      }));
      return [...hist, ...fc];
    }
    return readings.slice(-48).map((r: any) => ({
      timestamp: r.timestamp.slice(0, 16).replace("T", " "),
      historical: r[cfg.valueKey],
      forecast: null,
      upper: null,
    }));
  }, [latestBatch, readings, cfg.valueKey]);

  if (loading) return <div className="text-sm text-slate-400 p-6">Loading {cfg.title}...</div>;

  return (
    <div className="space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div className="flex items-center gap-3">
          <div className="w-10 h-10 rounded-xl bg-blue-500/20 border border-blue-400/30 flex items-center justify-center">
            <Icon className="w-5 h-5 text-cyan-400" />
          </div>
          <div>
            <h1 className="text-2xl font-bold text-white">{cfg.title}</h1>
            <p className="text-sm text-slate-400">{cfg.subtitle}</p>
          </div>
        </div>
        <Link
          to="/prediction-center"
          className="inline-flex items-center gap-1.5 px-4 py-2 rounded-xl bg-blue-600/25 hover:bg-blue-600/40 border border-blue-400/35 text-xs font-semibold text-cyan-200"
        >
          Run New Forecast in Prediction Center <ArrowUpRight className="w-4 h-4" />
        </Link>
      </div>

      {/* Model Summary Strip */}
      {modelMeta && (
        <div className="grid sm:grid-cols-2 lg:grid-cols-4 gap-4">
          <div className="glass-panel rounded-xl p-4">
            <div className="text-xs text-slate-400">Active Algorithm</div>
            <div className="text-lg font-bold text-cyan-300 mt-1">{modelMeta.algorithm}</div>
            <div className="text-[11px] font-mono text-slate-400 mt-0.5">{modelMeta.version}</div>
          </div>
          <div className="glass-panel rounded-xl p-4">
            <div className="text-xs text-slate-400">Test RMSE / MAE</div>
            <div className="text-lg font-bold font-mono text-white mt-1">
              {modelMeta.primary_metrics?.RMSE} / {modelMeta.primary_metrics?.MAE}
            </div>
            <div className="text-[11px] text-slate-400 mt-0.5">{cfg.unit}</div>
          </div>
          <div className="glass-panel rounded-xl p-4">
            <div className="text-xs text-slate-400">Test R² Score</div>
            <div className="text-lg font-bold font-mono text-emerald-400 mt-1">{modelMeta.primary_metrics?.R2}</div>
            <div className="text-[11px] text-slate-400 mt-0.5">Chronological Test Split</div>
          </div>
          <div className="glass-panel rounded-xl p-4">
            <div className="text-xs text-slate-400">Supported Horizons</div>
            <div className="text-lg font-bold font-mono text-white mt-1">
              {(modelMeta.supported_horizons || []).map((h: number) => `${h}h`).join(", ")}
            </div>
            <div className="mt-1"><ProvenanceBadge label={modelMeta.dataset_classification} /></div>
          </div>
        </div>
      )}

      {/* Historical vs Forecast Chart */}
      <div className="glass-panel rounded-2xl p-6 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="font-semibold text-white">
              {latestBatch ? `Historical vs Predicted (${latestBatch.batch_id})` : "Historical Benchmark Telemetry"}
            </h2>
            <p className="text-xs text-slate-400">
              {latestBatch
                ? "Blue: uploaded/historical observations. Cyan: saved ML model multi-step forecast & 80% interval."
                : "Showing historical dataset baseline from backend. Upload new CSV in Prediction Center to generate live forecasts."}
            </p>
          </div>
          <ProvenanceBadge label={latestBatch ? "Prediction + Historical" : "Historical Reference Data"} />
        </div>

        <div className="h-80 w-full">
          <ResponsiveContainer width="100%" height="100%">
            <ComposedChart data={combinedSeries}>
              <CartesianGrid strokeDasharray="3 3" stroke="rgba(59,130,246,0.15)" />
              <XAxis dataKey="timestamp" tick={{ fill: "#94a3b8", fontSize: 10 }} minTickGap={24} />
              <YAxis tick={{ fill: "#94a3b8", fontSize: 11 }} />
              <Tooltip contentStyle={{ backgroundColor: "#081024", borderColor: "#2563eb", fontSize: "12px" }} />
              <Area type="monotone" dataKey="upper" stroke="none" fill="rgba(6,182,212,0.14)" name="80% Upper Bound" />
              <Line type="monotone" dataKey="historical" stroke="#3b82f6" strokeWidth={2} dot={false} name="Historical Observed" />
              <Line type="monotone" dataKey="forecast" stroke="#22d3ee" strokeWidth={2.5} dot={{ r: 4 }} name="ML Forecast" />
            </ComposedChart>
          </ResponsiveContainer>
        </div>

        {latestBatch?.forecast_points?.length > 0 && (
          <div className="grid sm:grid-cols-4 gap-3 pt-2">
            {latestBatch.forecast_points.map((fp: any) => (
              <div key={fp.horizon_hours} className="p-3 rounded-xl bg-navy-900 border border-cyan-500/25">
                <div className="flex items-center justify-between text-xs text-slate-400">
                  <span>+{fp.horizon_hours}h</span>
                  <RiskBadge status={fp.condition_label} />
                </div>
                <div className="text-lg font-bold font-mono text-cyan-300 mt-1">
                  {fp.predicted_value} {cfg.unit}
                </div>
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
};
