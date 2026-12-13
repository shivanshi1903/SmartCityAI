import React, { useEffect, useState } from "react";
import { Bot, Send } from "lucide-react";
import { api } from "../api/client";
import { ProvenanceBadge } from "../components/StatusBadges";

export const AIAnalystPage: React.FC = () => {
  const [question, setQuestion] = useState("Explain the active predictions, top driving features, and any drift or risk signals.");
  const [modelId, setModelId] = useState<string>("");
  const [batchId, setBatchId] = useState<string>("");
  const [batches, setBatches] = useState<any[]>([]);
  const [response, setResponse] = useState<any>(null);
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    api.predictionHistory(15).then((r) => {
      const list = r.batches || [];
      setBatches(list);
      if (list.length) setBatchId(list[0].batch_id);
    });
  }, []);

  const askAnalyst = async (e: React.FormEvent) => {
    e.preventDefault();
    setLoading(true);
    try {
      const res = await api.explainWithAnalyst(question, modelId || undefined, batchId || undefined);
      setResponse(res);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div className="flex items-center gap-3">
          <div className="w-10 h-10 rounded-xl bg-indigo-500/20 border border-indigo-400/35 flex items-center justify-center">
            <Bot className="w-5 h-5 text-indigo-300" />
          </div>
          <div>
            <h1 className="text-2xl font-bold text-white">AI Urban Analyst</h1>
            <p className="text-sm text-slate-400">
              Bedrock-ready explanation layer grounded strictly on actual ML predictions, feature importances, and drift telemetry.
            </p>
          </div>
        </div>
        <ProvenanceBadge label="Zero-Hallucination Model Grounding" />
      </div>

      <form onSubmit={askAnalyst} className="glass-panel rounded-2xl p-6 space-y-4">
        <div className="grid sm:grid-cols-2 gap-4">
          <div>
            <label className="block text-xs text-slate-300 mb-1">Target Model Scope</label>
            <select
              value={modelId}
              onChange={(e) => setModelId(e.target.value)}
              className="w-full px-3 py-2 rounded-lg bg-navy-950 border border-blue-500/25 text-xs text-white"
            >
              <option value="">Auto (from selected batch)</option>
              <option value="traffic">Traffic Prediction</option>
              <option value="air_quality">Air Quality Prediction</option>
              <option value="energy">Energy Forecasting</option>
              <option value="anomaly">Anomaly Detection</option>
            </select>
          </div>
          <div>
            <label className="block text-xs text-slate-300 mb-1">Prediction Batch Context</label>
            <select
              value={batchId}
              onChange={(e) => setBatchId(e.target.value)}
              className="w-full px-3 py-2 rounded-lg bg-navy-950 border border-blue-500/25 text-xs text-white"
            >
              <option value="">Latest Available Batch</option>
              {batches.map((b) => (
                <option key={b.batch_id} value={b.batch_id}>
                  {b.batch_id} ({b.model_id}, {b.records_processed} rows)
                </option>
              ))}
            </select>
          </div>
        </div>

        <div>
          <label className="block text-xs text-slate-300 mb-1">Analyst Query</label>
          <textarea
            rows={3}
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            className="w-full p-3 rounded-lg bg-navy-950 border border-blue-500/25 text-sm text-white focus:outline-none focus:border-cyan-400"
          />
        </div>

        <button
          type="submit"
          disabled={loading}
          className="inline-flex items-center gap-2 px-5 py-2.5 rounded-xl bg-gradient-to-r from-indigo-600 to-cyan-500 text-xs font-semibold text-white"
        >
          <Send className="w-4 h-4" /> {loading ? "Analyzing Outputs..." : "Generate Grounded Analysis"}
        </button>
      </form>

      {response && (
        <div className="glass-panel rounded-2xl p-6 space-y-4">
          <div className="flex items-center justify-between">
            <span className="text-sm font-semibold text-white">Urban Analyst Synthesis</span>
            <span className="text-xs font-mono text-cyan-300">Provider: {response.provider}</span>
          </div>
          <p className="text-sm text-slate-200 leading-relaxed">{response.narrative}</p>
          {response.grounded_facts?.length > 0 && (
            <div className="pt-3 border-t border-blue-500/15 space-y-1">
              <div className="text-xs font-semibold text-slate-400">Verified Context Citations</div>
              {response.grounded_facts.map((f: string, idx: number) => (
                <div key={idx} className="text-xs font-mono text-cyan-300">• {f}</div>
              ))}
            </div>
          )}
        </div>
      )}
    </div>
  );
};
