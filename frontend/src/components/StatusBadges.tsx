import React from "react";

export const ProvenanceBadge: React.FC<{ label: string }> = ({ label }) => {
  const lower = label.toLowerCase();
  let cls = "bg-indigo-500/15 text-indigo-300 border-indigo-400/30";
  if (lower.includes("prediction") || lower.includes("forecast") || lower.includes("ml")) {
    cls = "bg-cyan-500/15 text-cyan-300 border-cyan-400/35";
  } else if (lower.includes("simulated")) {
    cls = "bg-amber-500/15 text-amber-300 border-amber-400/30";
  } else if (lower.includes("historical") || lower.includes("reference")) {
    cls = "bg-blue-500/15 text-blue-300 border-blue-400/30";
  }
  return (
    <span className={`inline-flex items-center px-2 py-0.5 rounded-full text-[11px] font-medium border ${cls}`}>
      {label}
    </span>
  );
};

export const DriftBadge: React.FC<{ status?: string }> = ({ status = "Low" }) => {
  const s = status.toLowerCase();
  const cls =
    s === "high"
      ? "bg-rose-500/20 text-rose-300 border-rose-500/40"
      : s === "moderate"
      ? "bg-amber-500/20 text-amber-300 border-amber-500/40"
      : "bg-emerald-500/20 text-emerald-300 border-emerald-500/40";
  return (
    <span className={`inline-flex items-center px-2.5 py-0.5 rounded-full text-xs font-semibold border ${cls}`}>
      Drift: {status}
    </span>
  );
};

export const RiskBadge: React.FC<{ status?: string }> = ({ status = "Normal" }) => {
  const s = status.toLowerCase();
  let cls = "bg-emerald-500/15 text-emerald-300 border-emerald-500/35";
  if (s.includes("critical") || s.includes("severe") || s.includes("anomaly") || s === "high") {
    cls = "bg-rose-500/20 text-rose-300 border-rose-500/40";
  } else if (s.includes("moderate") || s.includes("elevated") || s.includes("peak") || s.includes("heavy")) {
    cls = "bg-amber-500/20 text-amber-300 border-amber-500/40";
  }
  return (
    <span className={`inline-flex items-center px-2 py-0.5 rounded-md text-xs font-medium border ${cls}`}>
      {status}
    </span>
  );
};
