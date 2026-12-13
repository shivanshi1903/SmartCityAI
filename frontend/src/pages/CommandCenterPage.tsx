import React, { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { Activity, AlertTriangle, BrainCircuit, Car, Info, UploadCloud, Wind, Zap } from "lucide-react";
import { api } from "../api/client";
import { DriftBadge, ProvenanceBadge } from "../components/StatusBadges";

export const CommandCenterPage: React.FC = () => {
  const [summary, setSummary] = useState<any>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  useEffect(() => {
    api
      .dashboardSummary()
      .then(setSummary)
      .catch((e) => setError(e.message))
      .finally(() => setLoading(false));
  }, []);

  if (loading) return <div className="text-slate-400 text-sm p-6">Loading real model &amp; telemetry state...</div>;
  if (error) return <div className="text-rose-400 text-sm p-6">Failed to load command center: {error}</div>;

  const cards = summary?.status_cards || {};
  const models = summary?.models || [];
  const batches = summary?.recent_batches || [];

  const renderMetricVal = (val: number | null | undefined, unit: string) =>
    val !== null && val !== undefined ? `${val} ${unit}` : "Awaiting Data";

  return (
    <div className="space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold text-white tracking-tight">Smart City Command Center</h1>
          <p className="text-sm text-slate-400">
            Unified operational view of trained ML models, benchmark reference baselines, and recent inference batches.
          </p>
        </div>
        <Link
          to="/prediction-center"
          className="inline-flex items-center gap-2 px-4 py-2.5 rounded-xl bg-gradient-to-r from-blue-600 to-cyan-500 text-sm font-semibold text-white shadow-lg shadow-blue-600/20"
        >
          <UploadCloud className="w-4 h-4" /> Upload New City Data
        </Link>
      </div>

      {/* Explicit Provenance Banner */}
      <div className="p-3.5 rounded-xl bg-blue-500/10 border border-blue-400/25 flex items-start gap-3 text-xs text-blue-100">
        <Info className="w-4 h-4 text-cyan-400 shrink-0 mt-0.5" />
        <div>
          <span className="font-semibold text-cyan-300">Data Provenance Notice:</span> {summary?.data_provenance_notice}
        </div>
      </div>

      {/* Status KPI Cards (100% Backend Derived) */}
      <div className="grid sm:grid-cols-2 xl:grid-cols-4 gap-4">
        <div className="glass-panel rounded-2xl p-5 space-y-3">
          <div className="flex items-center justify-between">
            <span className="text-xs font-medium text-slate-400 uppercase tracking-wider">Traffic Status</span>
            <Car className="w-5 h-5 text-cyan-400" />
          </div>
          <div className="text-2xl font-bold text-white font-mono">
            {cards.traffic?.latest_prediction?.summary?.first_forecast?.predicted_value !== undefined
              ? `${cards.traffic.latest_prediction.summary.first_forecast.predicted_value} veh/h`
              : renderMetricVal(cards.traffic?.historical_avg_vehicles, "veh/h")}
          </div>
          <div className="flex items-center justify-between text-xs">
            <ProvenanceBadge label={cards.traffic?.label || "Historical Reference"} />
            <span className="text-slate-400">
              {cards.traffic?.latest_prediction ? `Batch ${cards.traffic.latest_prediction.batch_id.slice(0, 12)}` : "24h Reference Mean"}
            </span>
          </div>
        </div>

        <div className="glass-panel rounded-2xl p-5 space-y-3">
          <div className="flex items-center justify-between">
            <span className="text-xs font-medium text-slate-400 uppercase tracking-wider">Air Quality (AQI)</span>
            <Wind className="w-5 h-5 text-emerald-400" />
          </div>
          <div className="text-2xl font-bold text-white font-mono">
            {cards.air_quality?.latest_prediction?.summary?.first_forecast?.predicted_value !== undefined
              ? `${cards.air_quality.latest_prediction.summary.first_forecast.predicted_value} AQI`
              : renderMetricVal(cards.air_quality?.historical_avg_aqi, "AQI")}
          </div>
          <div className="flex items-center justify-between text-xs">
            <ProvenanceBadge label={cards.air_quality?.label || "Historical Reference"} />
            <span className="text-slate-400">CityPulse Reference</span>
          </div>
        </div>

        <div className="glass-panel rounded-2xl p-5 space-y-3">
          <div className="flex items-center justify-between">
            <span className="text-xs font-medium text-slate-400 uppercase tracking-wider">Energy Grid Load</span>
            <Zap className="w-5 h-5 text-blue-400" />
          </div>
          <div className="text-2xl font-bold text-white font-mono">
            {cards.energy?.latest_prediction?.summary?.first_forecast?.predicted_value !== undefined
              ? `${cards.energy.latest_prediction.summary.first_forecast.predicted_value} kWh`
              : renderMetricVal(cards.energy?.historical_avg_kwh, "kWh")}
          </div>
          <div className="flex items-center justify-between text-xs">
            <ProvenanceBadge label={cards.energy?.label || "Simulated Benchmark"} />
            <span className="text-slate-400">AISSC Grid Meters</span>
          </div>
        </div>

        <div className="glass-panel rounded-2xl p-5 space-y-3">
          <div className="flex items-center justify-between">
            <span className="text-xs font-medium text-slate-400 uppercase tracking-wider">Active Anomalies</span>
            <AlertTriangle className="w-5 h-5 text-amber-400" />
          </div>
          <div className="text-2xl font-bold text-white font-mono">{summary?.active_anomalies_count ?? 0}</div>
          <div className="flex items-center justify-between text-xs">
            <ProvenanceBadge label="ML Anomaly Scan" />
            <span className="text-slate-400">{summary?.models_loaded}/{summary?.models_total} Models Active</span>
          </div>
        </div>
      </div>

      {/* Model Status Table + Recent Prediction Batches */}
      <div className="grid lg:grid-cols-2 gap-6">
        <div className="glass-panel rounded-2xl p-6 space-y-4">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2">
              <BrainCircuit className="w-5 h-5 text-cyan-400" />
              <h2 className="font-semibold text-white">Model Status &amp; Primary Test Metrics</h2>
            </div>
            <Link to="/models" className="text-xs text-cyan-400 hover:underline">
              Inspect All
            </Link>
          </div>
          <div className="space-y-3">
            {models.map((m: any) => (
              <div key={m.model_id} className="p-3.5 rounded-xl bg-navy-900/80 border border-blue-500/15 flex flex-col sm:flex-row sm:items-center justify-between gap-2">
                <div>
                  <div className="flex items-center gap-2">
                    <span className="font-semibold text-sm text-white uppercase">{m.model_id.replace("_", " ")}</span>
                    <span className="text-[11px] font-mono text-cyan-300 bg-cyan-500/10 px-2 py-0.5 rounded">{m.algorithm}</span>
                    <span className="text-[11px] font-mono text-slate-400">{m.version}</span>
                  </div>
                  <div className="text-xs text-slate-400 mt-1">{m.training_dataset}</div>
                </div>
                <div className="flex flex-wrap gap-2 text-xs font-mono">
                  {Object.entries(m.primary_metrics || {}).slice(0, 3).map(([k, v]: any) => (
                    <span key={k} className="px-2 py-1 rounded bg-navy-950 border border-blue-500/20 text-slate-200">
                      {k}: {v}
                    </span>
                  ))}
                </div>
              </div>
            ))}
          </div>
        </div>

        <div className="glass-panel rounded-2xl p-6 space-y-4">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2">
              <Activity className="w-5 h-5 text-emerald-400" />
              <h2 className="font-semibold text-white">Recent Inference Batches</h2>
            </div>
            <Link to="/reports" className="text-xs text-cyan-400 hover:underline">
              All Reports
            </Link>
          </div>
          {batches.length === 0 ? (
            <div className="p-6 rounded-xl bg-navy-900/60 border border-dashed border-blue-500/25 text-center space-y-2">
              <p className="text-sm text-slate-300">No user inference batches executed yet.</p>
              <Link to="/prediction-center" className="inline-block text-xs text-cyan-400 hover:underline">
                Upload unseen CSV or run a Test Prediction →
              </Link>
            </div>
          ) : (
            <div className="space-y-2.5">
              {batches.map((b: any) => (
                <div key={b.batch_id} className="p-3 rounded-xl bg-navy-900/80 border border-blue-500/15 flex items-center justify-between gap-3 text-xs">
                  <div>
                    <div className="font-mono text-cyan-300 font-semibold">{b.batch_id}</div>
                    <div className="text-slate-400">
                      {b.model_id} · {b.records_processed} records · {b.source_type}
                    </div>
                  </div>
                  <div className="flex items-center gap-2">
                    <DriftBadge status={b.drift_status} />
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
