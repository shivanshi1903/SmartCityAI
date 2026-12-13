import React, { useEffect, useState } from "react";
import { Cloud, Settings } from "lucide-react";
import { api } from "../api/client";

export const SettingsPage: React.FC = () => {
  const [status, setStatus] = useState<any>(null);

  useEffect(() => {
    api.settingsStatus().then(setStatus);
  }, []);

  if (!status) return <div className="text-sm text-slate-400 p-6">Loading platform diagnostics...</div>;

  return (
    <div className="space-y-6">
      <div className="flex items-center gap-3">
        <div className="w-10 h-10 rounded-xl bg-blue-500/20 border border-blue-400/35 flex items-center justify-center">
          <Settings className="w-5 h-5 text-cyan-300" />
        </div>
        <div>
          <h1 className="text-2xl font-bold text-white">Platform Settings &amp; AWS Architecture</h1>
          <p className="text-sm text-slate-400">Database engine diagnostics, saved artifact health, and AWS deployment readiness.</p>
        </div>
      </div>

      <div className="grid lg:grid-cols-2 gap-6">
        <div className="glass-panel rounded-2xl p-6 space-y-3 text-xs">
          <h2 className="font-semibold text-white text-sm">Runtime &amp; Storage</h2>
          <div className="p-3 rounded-lg bg-navy-900 flex justify-between">
            <span className="text-slate-400">Database Engine</span>
            <span className="font-mono text-cyan-300">{status.database?.engine}</span>
          </div>
          <div className="p-3 rounded-lg bg-navy-900 space-y-1.5">
            <div className="text-slate-400">Loaded .pkl Model Artifacts</div>
            <div className="flex flex-wrap gap-2">
              {Object.entries(status.models_loaded || {}).map(([k, v]: any) => (
                <span
                  key={k}
                  className={`px-2.5 py-1 rounded font-mono ${
                    v ? "bg-emerald-500/20 text-emerald-300" : "bg-rose-500/20 text-rose-300"
                  }`}
                >
                  {k}: {v ? "Loaded" : "Missing"}
                </span>
              ))}
            </div>
          </div>
        </div>

        <div className="glass-panel rounded-2xl p-6 space-y-3 text-xs">
          <div className="flex items-center gap-2">
            <Cloud className="w-4 h-4 text-cyan-400" />
            <h2 className="font-semibold text-white text-sm">AWS Architecture Integration Status</h2>
          </div>
          <div className="grid grid-cols-2 gap-2">
            <div className="p-2.5 rounded bg-navy-900">Region: <span className="font-mono text-cyan-300">{status.aws?.region}</span></div>
            <div className="p-2.5 rounded bg-navy-900">S3 Bucket: <span className="font-mono text-slate-300">{status.aws?.s3_bucket || "Local Disk"}</span></div>
            <div className="p-2.5 rounded bg-navy-900">RDS Postgres: <span className="font-mono text-slate-300">{status.aws?.rds_postgres_active ? "Active" : "Local Fallback"}</span></div>
            <div className="p-2.5 rounded bg-navy-900">Bedrock Model: <span className="font-mono text-slate-300 truncate block">{status.aws?.bedrock_model_id}</span></div>
          </div>
        </div>
      </div>

      <div className="glass-panel rounded-2xl p-6 space-y-3">
        <h2 className="font-semibold text-white text-sm">Audit Log</h2>
        <div className="space-y-2 text-xs">
          {(status.recent_audit_logs || []).map((a: any) => (
            <div key={a.id} className="p-2.5 rounded-lg bg-navy-900 flex flex-wrap justify-between gap-2">
              <span className="font-mono text-cyan-300">{a.action}</span>
              <span className="text-slate-300">{a.resource_type}: {a.resource_id}</span>
              <span className="font-mono text-slate-400">{a.created_at?.slice(0, 19).replace("T", " ")}</span>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
};
