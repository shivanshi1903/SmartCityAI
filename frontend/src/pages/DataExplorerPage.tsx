import React, { useEffect, useState } from "react";
import { Database } from "lucide-react";
import { api } from "../api/client";
import { ProvenanceBadge } from "../components/StatusBadges";

export const DataExplorerPage: React.FC = () => {
  const [datasets, setDatasets] = useState<any[]>([]);
  const [domain, setDomain] = useState<string>("traffic");
  const [readings, setReadings] = useState<any[]>([]);

  useEffect(() => {
    api.datasets().then((r) => setDatasets(r.datasets || []));
  }, []);

  useEffect(() => {
    api.explorer(domain, undefined, 80).then((r) => setReadings(r.readings || []));
  }, [domain]);

  return (
    <div className="space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div className="flex items-center gap-3">
          <div className="w-10 h-10 rounded-xl bg-blue-500/20 border border-blue-400/35 flex items-center justify-center">
            <Database className="w-5 h-5 text-blue-300" />
          </div>
          <div>
            <h1 className="text-2xl font-bold text-white">Data Explorer</h1>
            <p className="text-sm text-slate-400">
              Inspect ingested Kaggle &amp; Benchmark reference datasets with explicit provenance classification.
            </p>
          </div>
        </div>
        <ProvenanceBadge label="Historical / Simulated Reference Data" />
      </div>

      <div className="grid lg:grid-cols-3 gap-4">
        {datasets.map((d) => (
          <div key={d.slug} className="glass-panel rounded-2xl p-5 space-y-2.5 text-xs">
            <div className="flex items-center justify-between gap-2">
              <span className="font-semibold text-sm text-white">{d.name}</span>
              <ProvenanceBadge label={d.data_classification} />
            </div>
            <div className="text-slate-400">{d.source_name}</div>
            <div className="font-mono text-cyan-300">
              {d.row_count.toLocaleString()} rows × {d.column_count} cols
            </div>
            <div className="text-slate-400">
              Window: {d.date_start?.slice(0, 10)} → {d.date_end?.slice(0, 10)}
            </div>
          </div>
        ))}
      </div>

      <div className="glass-panel rounded-2xl p-6 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <h2 className="font-semibold text-white text-sm">Reference Telemetry Sample</h2>
          <div className="flex gap-2">
            {["traffic", "air_quality", "energy"].map((dom) => (
              <button
                key={dom}
                onClick={() => setDomain(dom)}
                className={`px-3 py-1.5 rounded-lg text-xs font-semibold border ${
                  domain === dom ? "bg-blue-600 text-white border-cyan-400" : "bg-navy-900 text-slate-400 border-blue-500/20"
                }`}
              >
                {dom.replace("_", " ").toUpperCase()}
              </button>
            ))}
          </div>
        </div>

        <div className="overflow-x-auto max-h-80">
          <table className="w-full text-xs text-left">
            <thead className="text-slate-400 border-b border-blue-500/20 sticky top-0 bg-[#081024]">
              <tr>
                <th className="py-2 pr-4">Timestamp</th>
                <th className="py-2 pr-4">Zone</th>
                <th className="py-2 pr-4">Domain</th>
                <th className="py-2 pr-4">Value</th>
                <th className="py-2 pr-4">Metadata</th>
                <th className="py-2 pr-4">Classification</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-blue-500/10">
              {readings.map((r) => (
                <tr key={r.id}>
                  <td className="py-2 pr-4 font-mono text-slate-300">{r.timestamp.slice(0, 19).replace("T", " ")}</td>
                  <td className="py-2 pr-4 font-mono text-cyan-300">{r.zone_code}</td>
                  <td className="py-2 pr-4 text-slate-300">{r.domain}</td>
                  <td className="py-2 pr-4 font-mono text-white font-semibold">
                    {r.traffic_value ?? r.aqi_value ?? r.energy_kwh ?? "-"}
                  </td>
                  <td className="py-2 pr-4 font-mono text-slate-400">{JSON.stringify(r.metadata)}</td>
                  <td className="py-2 pr-4"><ProvenanceBadge label="Historical Reference" /></td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
};
