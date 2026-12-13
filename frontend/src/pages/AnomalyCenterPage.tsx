import React, { useEffect, useState } from "react";
import { AlertTriangle } from "lucide-react";
import { api } from "../api/client";
import { PlotlyChart } from "../components/PlotlyChart";
import { ProvenanceBadge, RiskBadge } from "../components/StatusBadges";

export const AnomalyCenterPage: React.FC = () => {
  const [anomalies, setAnomalies] = useState<any[]>([]);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    api
      .anomalies(120)
      .then((res) => setAnomalies(res.anomalies || []))
      .finally(() => setLoading(false));
  }, []);

  const scatterData = React.useMemo(() => {
    if (!anomalies.length) return [];
    return [
      {
        x: anomalies.map((a) => a.timestamp || a.id),
        y: anomalies.map((a) => a.anomaly_score),
        text: anomalies.map((a) => `${a.zone_code}: ${a.explanation}`),
        mode: "markers",
        type: "scatter",
        marker: {
          size: 9,
          color: anomalies.map((a) => a.anomaly_score),
          colorscale: "YlOrRd",
          showscale: true,
        },
      },
    ];
  }, [anomalies]);

  return (
    <div className="space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div className="flex items-center gap-3">
          <div className="w-10 h-10 rounded-xl bg-amber-500/20 border border-amber-400/35 flex items-center justify-center">
            <AlertTriangle className="w-5 h-5 text-amber-400" />
          </div>
          <div>
            <h1 className="text-2xl font-bold text-white">Anomaly Center</h1>
            <p className="text-sm text-slate-400">
              Genuine sensor outliers detected by the trained Isolation Forest / Local Outlier Factor model (never synthetic alerts).
            </p>
          </div>
        </div>
        <ProvenanceBadge label="ML Anomaly Model Output" />
      </div>

      <div className="glass-panel rounded-2xl p-6">
        <h2 className="font-semibold text-white text-sm mb-2">Anomaly Score Distribution Over Time</h2>
        {loading ? (
          <div className="text-xs text-slate-400">Loading anomaly records...</div>
        ) : anomalies.length === 0 ? (
          <div className="text-xs text-slate-400">No anomalies recorded yet.</div>
        ) : (
          <PlotlyChart
            data={scatterData}
            layout={{ xaxis: { title: "Timestamp" }, yaxis: { title: "Model Anomaly Score" } }}
            height={300}
          />
        )}
      </div>

      <div className="glass-panel rounded-2xl p-6 overflow-x-auto">
        <table className="w-full text-xs text-left">
          <thead className="text-slate-400 border-b border-blue-500/20">
            <tr>
              <th className="py-2 pr-4">Timestamp</th>
              <th className="py-2 pr-4">Zone</th>
              <th className="py-2 pr-4">Score</th>
              <th className="py-2 pr-4">Severity</th>
              <th className="py-2 pr-4">Source</th>
              <th className="py-2 pr-4">Diagnostic Driver</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-blue-500/10">
            {anomalies.map((a) => (
              <tr key={a.id}>
                <td className="py-2.5 pr-4 font-mono text-slate-300">{a.timestamp}</td>
                <td className="py-2.5 pr-4 font-mono text-cyan-300">{a.zone_code}</td>
                <td className="py-2.5 pr-4 font-mono text-white font-semibold">{a.anomaly_score}</td>
                <td className="py-2.5 pr-4"><RiskBadge status={a.severity} /></td>
                <td className="py-2.5 pr-4 text-slate-400">{a.source}</td>
                <td className="py-2.5 pr-4 text-slate-300">{a.explanation}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
};
