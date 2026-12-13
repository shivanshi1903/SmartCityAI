import React, { useEffect, useState } from "react";
import { Download, FileBarChart2 } from "lucide-react";
import { api } from "../api/client";
import { DriftBadge } from "../components/StatusBadges";

export const ReportsPage: React.FC = () => {
  const [reports, setReports] = useState<any>(null);

  useEffect(() => {
    api.reports().then(setReports);
  }, []);

  return (
    <div className="space-y-6">
      <div className="flex items-center gap-3">
        <div className="w-10 h-10 rounded-xl bg-emerald-500/20 border border-emerald-400/35 flex items-center justify-center">
          <FileBarChart2 className="w-5 h-5 text-emerald-300" />
        </div>
        <div>
          <h1 className="text-2xl font-bold text-white">Prediction &amp; Drift Reports</h1>
          <p className="text-sm text-slate-400">Exportable batch prediction records and historical data drift audits.</p>
        </div>
      </div>

      <div className="glass-panel rounded-2xl p-6 overflow-x-auto space-y-4">
        <h2 className="font-semibold text-white text-sm">Inference Batch Reports</h2>
        <table className="w-full text-xs text-left">
          <thead className="text-slate-400 border-b border-blue-500/20">
            <tr>
              <th className="py-2 pr-4">Batch ID</th>
              <th className="py-2 pr-4">Model</th>
              <th className="py-2 pr-4">Version</th>
              <th className="py-2 pr-4">Records</th>
              <th className="py-2 pr-4">Avg Error</th>
              <th className="py-2 pr-4">Anomalies</th>
              <th className="py-2 pr-4">Drift</th>
              <th className="py-2 pr-4">Export</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-blue-500/10">
            {(reports?.prediction_reports || []).map((b: any) => (
              <tr key={b.batch_id}>
                <td className="py-2.5 pr-4 font-mono text-cyan-300">{b.batch_id}</td>
                <td className="py-2.5 pr-4 text-white uppercase">{b.model_id}</td>
                <td className="py-2.5 pr-4 font-mono text-slate-400">{b.model_version}</td>
                <td className="py-2.5 pr-4 font-mono">{b.records_processed}</td>
                <td className="py-2.5 pr-4 font-mono">{b.avg_error_metric ?? "-"}</td>
                <td className="py-2.5 pr-4 font-mono text-amber-300">{b.anomalies_detected}</td>
                <td className="py-2.5 pr-4"><DriftBadge status={b.drift_status} /></td>
                <td className="py-2.5 pr-4">
                  <a
                    href={api.downloadBatchUrl(b.batch_id)}
                    className="inline-flex items-center gap-1 text-cyan-300 hover:underline font-medium"
                  >
                    <Download className="w-3.5 h-3.5" /> CSV
                  </a>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
};
