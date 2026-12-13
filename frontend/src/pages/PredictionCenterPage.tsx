import React, { useEffect, useState } from "react";
import {
  AlertCircle,
  Bot,
  CheckCircle2,
  Download,
  FileSpreadsheet,
  Play,
  Sliders,
  Sparkles,
  UploadCloud,
} from "lucide-react";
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
import { DriftBadge, ProvenanceBadge, RiskBadge } from "../components/StatusBadges";

const MODEL_OPTIONS = [
  { id: "traffic", label: "Traffic Forecast", desc: "Multi-horizon vehicle volume & congestion prediction" },
  { id: "air_quality", label: "Air Quality Prediction", desc: "Future AQI, pollution category & high-pollution alert" },
  { id: "energy", label: "Energy Forecast", desc: "Hourly kWh consumption, peak demand & energy anomaly" },
  { id: "anomaly", label: "Anomaly Detection", desc: "Multi-sensor unusual behavior detection & anomaly score" },
];

export const PredictionCenterPage: React.FC = () => {
  const [tab, setTab] = useState<"upload" | "manual">("upload");
  const [modelId, setModelId] = useState<string>("traffic");
  const [horizonHours, setHorizonHours] = useState<number>(1);
  const [schema, setSchema] = useState<any>(null);

  // CSV Upload workflow state
  const [file, setFile] = useState<File | null>(null);
  const [validationRes, setValidationRes] = useState<any>(null);
  const [driftRes, setDriftRes] = useState<any>(null);
  const [batchResult, setBatchResult] = useState<any>(null);
  const [analystNote, setAnalystNote] = useState<string>("");
  const [busy, setBusy] = useState<string>("");
  const [error, setError] = useState<string>("");

  // Manual Test Prediction state
  const [manualInputs, setManualInputs] = useState<Record<string, any>>({});
  const [manualResult, setManualResult] = useState<any>(null);

  useEffect(() => {
    setError("");
    setValidationRes(null);
    setDriftRes(null);
    setBatchResult(null);
    setManualResult(null);
    setAnalystNote("");
    api
      .modelSchema(modelId)
      .then((s) => {
        setSchema(s);
        const horizons = s.supported_horizons || [];
        setHorizonHours(horizons.length ? horizons[0] : 0);
        // Initialize manual form keys cleanly without fabricating hidden metrics
        const init: Record<string, any> = {};
        for (const field of s.raw_input_schema || []) {
          if (field.type === "datetime") {
            init[field.name] = "2026-12-11 18:00:00";
          } else {
            init[field.name] = "";
          }
        }
        setManualInputs(init);
      })
      .catch((e) => setError(e.message));
  }, [modelId]);

  const handleLoadUnseenSample = async () => {
    setError("");
    setBusy("Fetching unseen held-out test CSV...");
    try {
      const f = await api.fetchSampleFile(modelId);
      setFile(f);
      await runValidateAndDrift(f);
    } catch (e: any) {
      setError(e.message);
    } finally {
      setBusy("");
    }
  };

  const runValidateAndDrift = async (targetFile: File) => {
    setError("");
    setBatchResult(null);
    setBusy("Validating schema & running drift check...");
    try {
      const val = await api.validateUpload(modelId, targetFile);
      setValidationRes(val);
      if (val.validation?.is_valid) {
        const dr = await api.driftCheck(modelId, targetFile);
        setDriftRes(dr);
      } else {
        setDriftRes(null);
      }
    } catch (e: any) {
      setError(e.message);
    } finally {
      setBusy("");
    }
  };

  const handleFileChange = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const f = e.target.files?.[0];
    if (!f) return;
    setFile(f);
    await runValidateAndDrift(f);
  };

  const handleRunBatchModel = async () => {
    if (!file) return;
    setError("");
    setBusy("Running inference with saved model artifact...");
    try {
      const res = await api.uploadAndPredict(modelId, horizonHours || 1, file);
      setBatchResult(res);
      setDriftRes(res.drift_report);
      const exp = await api.explainWithAnalyst(
        "Summarize the prediction trajectory, error metrics, anomalies, and data drift for this batch.",
        modelId,
        res.batch_id
      );
      setAnalystNote(exp.narrative);
    } catch (e: any) {
      setError(e.message);
    } finally {
      setBusy("");
    }
  };

  const handleManualPredict = async (e: React.FormEvent) => {
    e.preventDefault();
    setError("");
    setBusy("Running single-record inference...");
    try {
      const res = await api.predictSingle(modelId, horizonHours || 1, manualInputs);
      setManualResult(res);
    } catch (e: any) {
      setError(e.message);
    } finally {
      setBusy("");
    }
  };

  // Merge Historical vs Forecast series cleanly for visualization
  const chartData = React.useMemo(() => {
    if (!batchResult) return [];
    const hist = (batchResult.historical_series || []).map((h: any) => ({
      timestamp: h.timestamp,
      historical: h.actual_value,
      predicted: null,
      lower: null,
      upper: null,
    }));
    const fc = (batchResult.forecast_points || []).map((f: any) => ({
      timestamp: `${f.forecast_timestamp} (+${f.horizon_hours}h)`,
      historical: null,
      predicted: f.predicted_value,
      lower: f.lower_bound,
      upper: f.upper_bound,
    }));
    return [...hist.slice(-36), ...fc];
  }, [batchResult]);

  const supportedHorizons: number[] = schema?.supported_horizons || [];

  return (
    <div className="space-y-6">
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold text-white tracking-tight">Smart Prediction Center</h1>
          <p className="text-sm text-slate-400">
            Upload unseen compatible sensor CSVs or run single-record inference using pre-trained saved models (zero retraining on upload).
          </p>
        </div>
        <div className="flex rounded-xl bg-navy-900 p-1 border border-blue-500/20">
          <button
            onClick={() => setTab("upload")}
            className={`px-4 py-2 rounded-lg text-xs font-semibold flex items-center gap-2 ${
              tab === "upload" ? "bg-blue-600 text-white" : "text-slate-400 hover:text-white"
            }`}
          >
            <UploadCloud className="w-4 h-4" /> CSV Batch Forecast
          </button>
          <button
            onClick={() => setTab("manual")}
            className={`px-4 py-2 rounded-lg text-xs font-semibold flex items-center gap-2 ${
              tab === "manual" ? "bg-blue-600 text-white" : "text-slate-400 hover:text-white"
            }`}
          >
            <Sliders className="w-4 h-4" /> Test Prediction (Manual)
          </button>
        </div>
      </div>

      {/* Step 1: Select Prediction Type */}
      <div className="grid sm:grid-cols-2 lg:grid-cols-4 gap-3">
        {MODEL_OPTIONS.map((opt) => (
          <button
            key={opt.id}
            onClick={() => setModelId(opt.id)}
            className={`text-left p-4 rounded-xl border transition-all ${
              modelId === opt.id
                ? "bg-blue-600/20 border-cyan-400/60 shadow-lg shadow-cyan-500/10"
                : "glass-panel border-blue-500/15 hover:border-blue-400/40"
            }`}
          >
            <div className="font-semibold text-sm text-white">{opt.label}</div>
            <div className="text-xs text-slate-400 mt-1">{opt.desc}</div>
          </button>
        ))}
      </div>

      {error && (
        <div className="p-4 rounded-xl bg-rose-500/15 border border-rose-500/40 text-rose-200 text-sm flex items-start gap-2.5">
          <AlertCircle className="w-5 h-5 text-rose-400 shrink-0 mt-0.5" />
          <div className="whitespace-pre-wrap">{error}</div>
        </div>
      )}

      {tab === "upload" ? (
        <div className="space-y-6">
          {/* Upload + Template + Horizon Bar */}
          <div className="glass-panel rounded-2xl p-6 space-y-5">
            <div className="flex flex-wrap items-center justify-between gap-4">
              <div>
                <h2 className="font-semibold text-white">1. Upload Compatible CSV &amp; Validate</h2>
                <p className="text-xs text-slate-400">
                  Required columns derived dynamically from <code className="text-cyan-300">GET /api/models/{modelId}/schema</code>.
                </p>
              </div>
              <div className="flex flex-wrap gap-2">
                <a
                  href={api.templateUrl(modelId)}
                  className="inline-flex items-center gap-1.5 px-3 py-2 rounded-lg bg-navy-900 hover:bg-navy-800 border border-blue-500/30 text-xs font-medium text-cyan-300"
                >
                  <Download className="w-3.5 h-3.5" /> Download Input Template
                </a>
                <button
                  type="button"
                  onClick={handleLoadUnseenSample}
                  className="inline-flex items-center gap-1.5 px-3 py-2 rounded-lg bg-indigo-500/20 hover:bg-indigo-500/30 border border-indigo-400/35 text-xs font-medium text-indigo-200"
                >
                  <Sparkles className="w-3.5 h-3.5" /> Load Unseen Test CSV
                </button>
              </div>
            </div>

            <div className="grid lg:grid-cols-3 gap-4 items-center">
              <label className="lg:col-span-2 flex flex-col items-center justify-center p-6 rounded-xl border-2 border-dashed border-blue-500/35 hover:border-cyan-400/60 bg-navy-950/60 cursor-pointer transition-colors">
                <FileSpreadsheet className="w-7 h-7 text-cyan-400 mb-2" />
                <span className="text-sm font-medium text-white">
                  {file ? `Selected: ${file.name} (${(file.size / 1024).toFixed(1)} KB)` : "Click to select a compatible .csv file"}
                </span>
                <span className="text-xs text-slate-400 mt-1">
                  Columns: {(schema?.raw_input_schema || []).map((c: any) => c.name).join(", ")}
                </span>
                <input type="file" accept=".csv" onChange={handleFileChange} className="hidden" />
              </label>

              <div className="space-y-3 p-4 rounded-xl bg-navy-900/80 border border-blue-500/15">
                {supportedHorizons.length > 0 ? (
                  <div>
                    <label className="block text-xs font-medium text-slate-300 mb-1.5">Forecast Horizon</label>
                    <div className="grid grid-cols-2 gap-2">
                      {supportedHorizons.map((h) => (
                        <button
                          key={h}
                          type="button"
                          onClick={() => setHorizonHours(h)}
                          className={`py-2 rounded-lg text-xs font-semibold border ${
                            horizonHours === h
                              ? "bg-cyan-500/20 border-cyan-400 text-cyan-200"
                              : "bg-navy-950 border-blue-500/20 text-slate-400"
                          }`}
                        >
                          Next {h} {h === 1 ? "hour" : "hours"}
                        </button>
                      ))}
                    </div>
                  </div>
                ) : (
                  <div className="text-xs text-slate-400">
                    Anomaly detection scores every sensor vector directly without horizon shifting.
                  </div>
                )}

                <button
                  type="button"
                  disabled={!file || !validationRes?.validation?.is_valid || Boolean(busy)}
                  onClick={handleRunBatchModel}
                  className="w-full py-2.5 rounded-xl bg-gradient-to-r from-blue-600 to-cyan-500 hover:from-blue-500 hover:to-cyan-400 font-semibold text-sm text-white flex items-center justify-center gap-2 disabled:opacity-40"
                >
                  <Play className="w-4 h-4" /> {busy || "Run Saved Model"}
                </button>
              </div>
            </div>
          </div>

          {/* Validation + Drift + Preview */}
          {validationRes && (
            <div className="grid lg:grid-cols-3 gap-6">
              <div className="glass-panel rounded-2xl p-5 space-y-3">
                <div className="flex items-center justify-between">
                  <h3 className="font-semibold text-sm text-white">2. Schema Validation</h3>
                  {validationRes.validation?.is_valid ? (
                    <span className="inline-flex items-center gap-1 text-xs text-emerald-400 font-semibold">
                      <CheckCircle2 className="w-4 h-4" /> Validated
                    </span>
                  ) : (
                    <span className="text-xs text-rose-400 font-semibold">Rejected</span>
                  )}
                </div>
                <div className="text-xs text-slate-300 space-y-1">
                  <div>Rows: {validationRes.validation?.row_count} | Columns: {validationRes.validation?.column_count}</div>
                </div>
                {validationRes.validation?.errors?.map((err: string, idx: number) => (
                  <div key={idx} className="p-2.5 rounded-lg bg-rose-500/15 border border-rose-500/35 text-xs text-rose-200">
                    {err}
                  </div>
                ))}
                {validationRes.validation?.warnings?.map((w: string, idx: number) => (
                  <div key={idx} className="p-2.5 rounded-lg bg-amber-500/15 border border-amber-500/30 text-xs text-amber-200">
                    {w}
                  </div>
                ))}
              </div>

              <div className="glass-panel rounded-2xl p-5 space-y-3">
                <div className="flex items-center justify-between">
                  <h3 className="font-semibold text-sm text-white">3. Data Drift Check</h3>
                  {driftRes && <DriftBadge status={driftRes.overall_status} />}
                </div>
                {driftRes ? (
                  <div className="space-y-2 text-xs">
                    <div className="text-slate-300">
                      Overall Drift Score: <span className="font-mono text-cyan-300">{driftRes.drift_score}</span>
                      {driftRes.detected_cadence_minutes ? ` · Cadence: ${driftRes.detected_cadence_minutes} min` : ""}
                    </div>
                    {driftRes.warnings?.slice(0, 3).map((w: string, idx: number) => (
                      <div key={idx} className="p-2 rounded bg-navy-900 border border-blue-500/20 text-slate-300">
                        {w}
                      </div>
                    ))}
                  </div>
                ) : (
                  <div className="text-xs text-slate-400">Drift check runs once schema validation passes.</div>
                )}
              </div>

              <div className="glass-panel rounded-2xl p-5 space-y-3 overflow-hidden">
                <h3 className="font-semibold text-sm text-white">4. Uploaded Data Preview</h3>
                <div className="overflow-x-auto max-h-40">
                  <table className="w-full text-[11px] text-left">
                    <thead className="text-slate-400 border-b border-blue-500/20">
                      <tr>
                        {(validationRes.validation?.columns || []).slice(0, 5).map((c: string) => (
                          <th key={c} className="py-1 pr-3 font-medium">{c}</th>
                        ))}
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-blue-500/10 text-slate-200">
                      {(validationRes.preview_rows || []).slice(0, 4).map((r: any, idx: number) => (
                        <tr key={idx}>
                          {(validationRes.validation?.columns || []).slice(0, 5).map((c: string) => (
                            <td key={c} className="py-1 pr-3 truncate max-w-[110px]">{String(r[c])}</td>
                          ))}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            </div>
          )}

          {/* Prediction Results & Visualization */}
          {batchResult && (
            <div className="space-y-6">
              <div className="glass-panel rounded-2xl p-6 space-y-4">
                <div className="flex flex-wrap items-center justify-between gap-4">
                  <div className="flex items-center gap-3">
                    <h2 className="text-lg font-bold text-white">Prediction Results</h2>
                    <ProvenanceBadge label="ML Inference Output" />
                    <DriftBadge status={batchResult.drift_report?.overall_status} />
                  </div>
                  <a
                    href={api.downloadBatchUrl(batchResult.batch_id)}
                    className="inline-flex items-center gap-2 px-4 py-2 rounded-lg bg-emerald-500/20 hover:bg-emerald-500/30 border border-emerald-400/40 text-xs font-semibold text-emerald-200"
                  >
                    <Download className="w-4 h-4" /> Download Results CSV
                  </a>
                </div>

                <div className="grid grid-cols-2 md:grid-cols-5 gap-3 text-xs">
                  <div className="p-3 rounded-xl bg-navy-900 border border-blue-500/15">
                    <div className="text-slate-400">Records Processed</div>
                    <div className="text-lg font-bold font-mono text-white mt-0.5">{batchResult.records_processed}</div>
                  </div>
                  <div className="p-3 rounded-xl bg-navy-900 border border-blue-500/15">
                    <div className="text-slate-400">Algorithm</div>
                    <div className="text-sm font-bold text-cyan-300 mt-1">{batchResult.algorithm}</div>
                  </div>
                  <div className="p-3 rounded-xl bg-navy-900 border border-blue-500/15">
                    <div className="text-slate-400">Model Version</div>
                    <div className="text-sm font-mono text-white mt-1">{batchResult.model_version}</div>
                  </div>
                  <div className="p-3 rounded-xl bg-navy-900 border border-blue-500/15">
                    <div className="text-slate-400">Avg Aligned Error</div>
                    <div className="text-lg font-bold font-mono text-white mt-0.5">
                      {batchResult.avg_prediction_error !== null ? `${batchResult.avg_prediction_error} ${batchResult.target_unit}` : "N/A"}
                    </div>
                  </div>
                  <div className="p-3 rounded-xl bg-navy-900 border border-blue-500/15">
                    <div className="text-slate-400">Anomalies Detected</div>
                    <div className="text-lg font-bold font-mono text-amber-300 mt-0.5">{batchResult.anomalies_detected}</div>
                  </div>
                </div>

                {batchResult.forecast_points?.length > 0 && (
                  <div className="space-y-4">
                    <div className="grid sm:grid-cols-2 lg:grid-cols-4 gap-3">
                      {batchResult.forecast_points.map((fp: any) => (
                        <div key={fp.horizon_hours} className="p-3.5 rounded-xl bg-navy-950/80 border border-cyan-500/25">
                          <div className="flex items-center justify-between text-xs text-slate-400">
                            <span>Next {fp.horizon_hours}h Forecast</span>
                            <RiskBadge status={fp.condition_label} />
                          </div>
                          <div className="text-xl font-bold font-mono text-cyan-300 mt-1">
                            {fp.predicted_value} {batchResult.target_unit}
                          </div>
                          <div className="text-[11px] text-slate-400 mt-1 font-mono">
                            80% PI: [{fp.lower_bound}, {fp.upper_bound}]
                          </div>
                        </div>
                      ))}
                    </div>

                    <div className="h-80 w-full">
                      <ResponsiveContainer width="100%" height="100%">
                        <ComposedChart data={chartData}>
                          <CartesianGrid strokeDasharray="3 3" stroke="rgba(59,130,246,0.15)" />
                          <XAxis dataKey="timestamp" tick={{ fill: "#94a3b8", fontSize: 10 }} minTickGap={24} />
                          <YAxis tick={{ fill: "#94a3b8", fontSize: 11 }} />
                          <Tooltip
                            contentStyle={{ backgroundColor: "#081024", borderColor: "#2563eb", color: "#f8fafc", fontSize: "12px" }}
                          />
                          <Area type="monotone" dataKey="upper" stroke="none" fill="rgba(6,182,212,0.15)" name="Upper 80% Bound" />
                          <Line type="monotone" dataKey="historical" stroke="#3b82f6" strokeWidth={2} dot={false} name="Historical Observed" />
                          <Line type="monotone" dataKey="predicted" stroke="#22d3ee" strokeWidth={2.5} dot={{ r: 4 }} name="ML Forecast" />
                        </ComposedChart>
                      </ResponsiveContainer>
                    </div>
                  </div>
                )}

                {analystNote && (
                  <div className="p-4 rounded-xl bg-indigo-500/10 border border-indigo-400/30 flex items-start gap-3">
                    <Bot className="w-5 h-5 text-indigo-300 shrink-0 mt-0.5" />
                    <div className="text-xs text-slate-200 leading-relaxed">
                      <span className="font-semibold text-indigo-200 block mb-1">AI Urban Analyst Explanation (Model-Grounded)</span>
                      {analystNote}
                    </div>
                  </div>
                )}

                <div className="overflow-x-auto max-h-72">
                  <table className="w-full text-xs text-left">
                    <thead className="text-slate-400 border-b border-blue-500/20 sticky top-0 bg-[#081024]">
                      <tr>
                        <th className="py-2 pr-4">Target Timestamp</th>
                        <th className="py-2 pr-4">Zone</th>
                        <th className="py-2 pr-4">Actual</th>
                        <th className="py-2 pr-4">Predicted</th>
                        <th className="py-2 pr-4">Interval</th>
                        <th className="py-2 pr-4">Condition</th>
                        <th className="py-2 pr-4">Risk</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-blue-500/10">
                      {batchResult.predictions.slice(0, 40).map((p: any) => (
                        <tr key={p.row_index}>
                          <td className="py-2 pr-4 font-mono text-slate-300">{p.timestamp}</td>
                          <td className="py-2 pr-4 text-slate-300">{p.zone_code}</td>
                          <td className="py-2 pr-4 font-mono text-slate-400">{p.actual_value ?? "-"}</td>
                          <td className="py-2 pr-4 font-mono text-cyan-300 font-semibold">{p.predicted_value}</td>
                          <td className="py-2 pr-4 font-mono text-slate-400">
                            {p.lower_bound !== null ? `[${p.lower_bound}, ${p.upper_bound}]` : "-"}
                          </td>
                          <td className="py-2 pr-4 text-slate-200">{p.predicted_label}</td>
                          <td className="py-2 pr-4"><RiskBadge status={p.risk_status} /></td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            </div>
          )}
        </div>
      ) : (
        /* Tab 2: Dynamic Test Prediction (Manual Single Record) */
        <div className="grid lg:grid-cols-12 gap-6">
          <form onSubmit={handleManualPredict} className="lg:col-span-7 glass-panel rounded-2xl p-6 space-y-4">
            <h2 className="font-semibold text-white">Dynamic Model Input Form ({modelId})</h2>
            <p className="text-xs text-slate-400">
              All fields below are rendered dynamically from the trained model schema. Missing required inputs are strictly rejected.
            </p>
            <div className="grid sm:grid-cols-2 gap-4">
              {(schema?.raw_input_schema || []).map((field: any) => (
                <div key={field.name}>
                  <label className="block text-xs font-medium text-slate-300 mb-1">
                    {field.name} {field.required && <span className="text-rose-400">*</span>}
                  </label>
                  <input
                    type={field.type === "float" || field.type === "int" ? "number" : "text"}
                    step="any"
                    required={field.required}
                    value={manualInputs[field.name] ?? ""}
                    onChange={(e) => setManualInputs({ ...manualInputs, [field.name]: e.target.value })}
                    placeholder={field.description}
                    className="w-full px-3 py-2 rounded-lg bg-navy-950 border border-blue-500/25 text-xs text-white focus:outline-none focus:border-cyan-400"
                  />
                </div>
              ))}
            </div>
            <button
              type="submit"
              disabled={Boolean(busy)}
              className="px-6 py-2.5 rounded-xl bg-gradient-to-r from-blue-600 to-cyan-500 font-semibold text-sm text-white"
            >
              {busy || "Predict"}
            </button>
          </form>

          <div className="lg:col-span-5 glass-panel rounded-2xl p-6 space-y-4">
            <h2 className="font-semibold text-white">Real-Time Inference Output</h2>
            {manualResult ? (
              <div className="space-y-3 text-sm">
                <div className="p-4 rounded-xl bg-navy-950 border border-cyan-500/30">
                  <div className="text-xs text-slate-400">Prediction ({manualResult.horizon_hours}h)</div>
                  <div className="text-3xl font-bold font-mono text-cyan-300 mt-1">
                    {manualResult.prediction} {manualResult.target_unit}
                  </div>
                  {manualResult.lower_bound !== null && (
                    <div className="text-xs font-mono text-slate-400 mt-1">
                      Interval: [{manualResult.lower_bound}, {manualResult.upper_bound}]
                    </div>
                  )}
                </div>
                <div className="flex items-center justify-between text-xs p-3 rounded-lg bg-navy-900">
                  <span className="text-slate-400">Condition / Risk</span>
                  <div className="flex items-center gap-2">
                    <span className="text-slate-200 font-medium">{manualResult.predicted_label}</span>
                    <RiskBadge status={manualResult.risk_status} />
                  </div>
                </div>
                <div className="flex items-center justify-between text-xs p-3 rounded-lg bg-navy-900">
                  <span className="text-slate-400">Model &amp; Version</span>
                  <span className="font-mono text-cyan-300">{manualResult.algorithm} ({manualResult.model_version})</span>
                </div>
              </div>
            ) : (
              <div className="text-xs text-slate-400">
                Complete the required schema inputs and click <strong>Predict</strong> to execute real inference.
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
};
