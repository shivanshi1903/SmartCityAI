import React, { useEffect, useState } from "react";
import { BrainCircuit, CheckCircle2, RefreshCw } from "lucide-react";
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { api } from "../api/client";
import { ProvenanceBadge } from "../components/StatusBadges";

export const ModelIntelligencePage: React.FC = () => {
  const [models, setModels] = useState<any[]>([]);
  const [selectedId, setSelectedId] = useState<string>("traffic");
  const [training, setTraining] = useState(false);
  const [msg, setMsg] = useState("");

  const fetchModels = () => {
    api.models().then((res) => {
      const list = res.models || [];
      setModels(list);
      if (list.length && !list.some((m: any) => m.model_id === selectedId)) {
        setSelectedId(list[0].model_id);
      }
    });
  };

  useEffect(() => {
    fetchModels();
  }, []);

  const handleRetrain = async () => {
    setTraining(true);
    setMsg("");
    try {
      const res = await api.trainModels();
      setModels(res.models || []);
      setMsg(`Successfully trained & persisted models: ${(res.trained_models || []).join(", ")}`);
    } catch (e: any) {
      setMsg(`Training error: ${e.message}`);
    } finally {
      setTraining(false);
    }
  };

  const active = models.find((m) => m.model_id === selectedId);

  return (
    <div className="space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div className="flex items-center gap-3">
          <div className="w-10 h-10 rounded-xl bg-indigo-500/20 border border-indigo-400/35 flex items-center justify-center">
            <BrainCircuit className="w-5 h-5 text-indigo-300" />
          </div>
          <div>
            <h1 className="text-2xl font-bold text-white">Smart City Model Intelligence</h1>
            <p className="text-sm text-slate-400">
              Actual evaluation metrics, candidate benchmarks, multi-horizon performance, and feature importances from training.
            </p>
          </div>
        </div>
        <button
          onClick={handleRetrain}
          disabled={training}
          className="inline-flex items-center gap-2 px-4 py-2.5 rounded-xl bg-gradient-to-r from-indigo-600 to-blue-600 hover:from-indigo-500 hover:to-blue-500 text-xs font-semibold text-white disabled:opacity-50"
        >
          <RefreshCw className={`w-4 h-4 ${training ? "animate-spin" : ""}`} />
          {training ? "Training Models..." : "Retrain & Benchmark Models"}
        </button>
      </div>

      {msg && (
        <div className="p-3.5 rounded-xl bg-emerald-500/15 border border-emerald-500/35 text-xs text-emerald-200 flex items-center gap-2">
          <CheckCircle2 className="w-4 h-4" /> {msg}
        </div>
      )}

      <div className="grid sm:grid-cols-2 lg:grid-cols-4 gap-3">
        {models.map((m) => (
          <button
            key={m.model_id}
            onClick={() => setSelectedId(m.model_id)}
            className={`text-left p-4 rounded-xl border transition-all ${
              selectedId === m.model_id ? "bg-blue-600/20 border-cyan-400/60" : "glass-panel border-blue-500/15"
            }`}
          >
            <div className="flex items-center justify-between">
              <span className="text-sm font-bold text-white uppercase">{m.model_id.replace("_", " ")}</span>
              <span className="text-[11px] font-mono text-cyan-300">{m.algorithm}</span>
            </div>
            <div className="text-[11px] font-mono text-slate-400 mt-1">{m.version}</div>
          </button>
        ))}
      </div>

      {active && (
        <div className="space-y-6">
          <div className="glass-panel rounded-2xl p-6 grid md:grid-cols-3 gap-4 text-xs">
            <div>
              <div className="text-slate-400">Training Dataset</div>
              <div className="text-sm font-semibold text-white mt-1">{active.training_dataset}</div>
              <div className="mt-1"><ProvenanceBadge label={active.dataset_classification} /></div>
            </div>
            <div>
              <div className="text-slate-400">Chronological Split (Train / Val / Test)</div>
              <div className="text-sm font-mono text-cyan-300 mt-1">
                {active.training_rows} / {active.validation_rows} / {active.test_rows}
              </div>
              <div className="text-slate-400 mt-1">Trained At: {active.trained_at?.slice(0, 19).replace("T", " ")} UTC</div>
            </div>
            <div>
              <div className="text-slate-400">Held-Out Test Metrics</div>
              <div className="flex flex-wrap gap-2 mt-1.5 font-mono">
                {Object.entries(active.primary_metrics || {}).map(([k, v]: any) => (
                  <span key={k} className="px-2 py-1 rounded bg-navy-950 border border-blue-500/25 text-white">
                    {k}: {v}
                  </span>
                ))}
              </div>
            </div>
          </div>

          <div className="grid lg:grid-cols-2 gap-6">
            <div className="glass-panel rounded-2xl p-6 space-y-4">
              <h2 className="font-semibold text-white text-sm">Candidate Model Comparison (Test Split)</h2>
              <div className="overflow-x-auto">
                <table className="w-full text-xs text-left">
                  <thead className="text-slate-400 border-b border-blue-500/20">
                    <tr>
                      <th className="py-2 pr-3">Algorithm</th>
                      <th className="py-2 pr-3">Status</th>
                      {Object.keys(active.candidate_comparison?.[0]?.test_metrics || {}).slice(0, 5).map((k) => (
                        <th key={k} className="py-2 pr-3">{k}</th>
                      ))}
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-blue-500/10">
                    {(active.candidate_comparison || []).map((c: any) => (
                      <tr key={c.algorithm} className={c.selected ? "bg-cyan-500/10" : ""}>
                        <td className="py-2 pr-3 font-semibold text-white">{c.algorithm}</td>
                        <td className="py-2 pr-3">
                          {c.selected ? <span className="text-emerald-400 font-semibold">Selected</span> : <span className="text-slate-400">Benchmarked</span>}
                        </td>
                        {Object.values(c.test_metrics || {}).slice(0, 5).map((v: any, idx: number) => (
                          <td key={idx} className="py-2 pr-3 font-mono text-slate-200">{v}</td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>

              {active.classification_comparison?.length > 0 && (
                <div className="pt-3 border-t border-blue-500/15 space-y-2">
                  <h3 className="text-xs font-semibold text-cyan-300">High-Pollution Period Classifier Comparison</h3>
                  <table className="w-full text-xs text-left">
                    <thead className="text-slate-400 border-b border-blue-500/20">
                      <tr>
                        <th className="py-1.5 pr-3">Classifier</th>
                        <th className="py-1.5 pr-3">Accuracy</th>
                        <th className="py-1.5 pr-3">Precision</th>
                        <th className="py-1.5 pr-3">Recall</th>
                        <th className="py-1.5 pr-3">F1</th>
                        <th className="py-1.5 pr-3">ROC-AUC</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-blue-500/10">
                      {active.classification_comparison.map((c: any) => (
                        <tr key={c.algorithm} className={c.selected ? "bg-cyan-500/10" : ""}>
                          <td className="py-1.5 pr-3 text-white font-medium">{c.algorithm}</td>
                          <td className="py-1.5 pr-3 font-mono">{c.test_metrics?.Accuracy}</td>
                          <td className="py-1.5 pr-3 font-mono">{c.test_metrics?.Precision}</td>
                          <td className="py-2 pr-3 font-mono">{c.test_metrics?.Recall}</td>
                          <td className="py-1.5 pr-3 font-mono">{c.test_metrics?.F1}</td>
                          <td className="py-1.5 pr-3 font-mono">{c.test_metrics?.ROC_AUC}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </div>

            <div className="glass-panel rounded-2xl p-6 space-y-4">
              <h2 className="font-semibold text-white text-sm">Top Feature Importances</h2>
              <div className="h-64 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={(active.feature_importances || []).slice(0, 10)} layout="vertical" margin={{ left: 32 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="rgba(59,130,246,0.12)" />
                    <XAxis type="number" tick={{ fill: "#94a3b8", fontSize: 11 }} />
                    <YAxis dataKey="feature" type="category" width={120} tick={{ fill: "#cbd5e1", fontSize: 11 }} />
                    <Tooltip contentStyle={{ backgroundColor: "#081024", borderColor: "#2563eb", fontSize: "12px" }} />
                    <Bar dataKey="importance" fill="#22d3ee" radius={[0, 4, 4, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
