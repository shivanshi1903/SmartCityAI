import React, { useEffect, useState } from "react";
import { NavLink, Outlet, useNavigate } from "react-router-dom";
import {
  Activity,
  AlertTriangle,
  Bot,
  BrainCircuit,
  Car,
  Cpu,
  Database,
  FileBarChart2,
  LayoutDashboard,
  LogOut,
  MapPin,
  Menu,
  Settings,
  Sliders,
  UploadCloud,
  Wind,
  X,
  Zap,
} from "lucide-react";
import { motion } from "framer-motion";
import { api } from "../api/client";

const NAV_ITEMS = [
  { to: "/command-center", label: "Command Center", icon: LayoutDashboard },
  { to: "/prediction-center", label: "Prediction Center", icon: UploadCloud },
  { to: "/traffic", label: "Traffic Intelligence", icon: Car },
  { to: "/air-quality", label: "Air Quality", icon: Wind },
  { to: "/energy", label: "Energy Intelligence", icon: Zap },
  { to: "/zones", label: "Zone Intelligence", icon: MapPin },
  { to: "/anomalies", label: "Anomaly Center", icon: AlertTriangle },
  { to: "/models", label: "Model Intelligence", icon: BrainCircuit },
  { to: "/explorer", label: "Data Explorer", icon: Database },
  { to: "/analyst", label: "AI Urban Analyst", icon: Bot },
  { to: "/reports", label: "Reports", icon: FileBarChart2 },
  { to: "/settings", label: "Settings", icon: Settings },
];

export const Layout: React.FC = () => {
  const [mobileOpen, setMobileOpen] = useState(false);
  const [health, setHealth] = useState<{ database_engine?: string; models_loaded?: Record<string, boolean> } | null>(null);
  const navigate = useNavigate();

  useEffect(() => {
    api.health().then(setHealth).catch(() => setHealth(null));
  }, []);

  const loadedCount = health?.models_loaded
    ? Object.values(health.models_loaded).filter(Boolean).length
    : 0;

  const handleLogout = () => {
    localStorage.removeItem("smartcity_token");
    localStorage.removeItem("smartcity_user");
    navigate("/login");
  };

  const userJson = localStorage.getItem("smartcity_user");
  const currentUser = userJson ? JSON.parse(userJson) : null;

  const sidebarContent = (
    <div className="flex flex-col h-full">
      <div className="px-5 py-5 border-b border-blue-500/15 flex items-center justify-between">
        <NavLink to="/" className="flex items-center gap-2.5">
          <div className="w-9 h-9 rounded-xl bg-gradient-to-br from-blue-500 via-cyan-400 to-indigo-500 flex items-center justify-center shadow-lg shadow-cyan-500/20">
            <Cpu className="w-5 h-5 text-slate-950" />
          </div>
          <div>
            <div className="font-bold text-sm tracking-tight text-white">SmartCity AI</div>
            <div className="text-[10px] uppercase tracking-widest text-cyan-400">Urban Intelligence</div>
          </div>
        </NavLink>
        <button className="lg:hidden text-slate-400 hover:text-white" onClick={() => setMobileOpen(false)}>
          <X className="w-5 h-5" />
        </button>
      </div>

      <nav className="flex-1 overflow-y-auto px-3 py-4 space-y-1">
        {NAV_ITEMS.map((item) => {
          const Icon = item.icon;
          return (
            <NavLink
              key={item.to}
              to={item.to}
              onClick={() => setMobileOpen(false)}
              className={({ isActive }) =>
                `flex items-center gap-3 px-3 py-2.5 rounded-lg text-sm font-medium transition-all ${
                  isActive
                    ? "bg-gradient-to-r from-blue-600/30 to-cyan-500/15 text-cyan-200 border border-cyan-400/30 shadow-sm shadow-cyan-500/10"
                    : "text-slate-400 hover:text-slate-100 hover:bg-blue-500/10"
                }`
              }
            >
              <Icon className="w-4 h-4 shrink-0" />
              <span>{item.label}</span>
            </NavLink>
          );
        })}
      </nav>

      <div className="p-4 border-t border-blue-500/15 space-y-2.5 text-xs">
        <div className="p-2.5 rounded-lg bg-navy-900/90 border border-blue-500/15 space-y-1.5">
          <div className="flex items-center justify-between">
            <span className="text-slate-400">ML Models Loaded</span>
            <span className="font-mono font-semibold text-emerald-400">{loadedCount}/4</span>
          </div>
          <div className="flex items-center justify-between">
            <span className="text-slate-400">DB Engine</span>
            <span className="font-mono text-cyan-300 uppercase">{health?.database_engine || "..."}</span>
          </div>
        </div>

        {currentUser ? (
          <div className="flex items-center justify-between px-2 py-1.5">
            <div className="truncate">
              <div className="text-slate-200 font-medium truncate">{currentUser.full_name}</div>
              <div className="text-[11px] text-slate-400 truncate">{currentUser.email}</div>
            </div>
            <button onClick={handleLogout} title="Sign Out" className="text-slate-400 hover:text-rose-400 p-1">
              <LogOut className="w-4 h-4" />
            </button>
          </div>
        ) : (
          <NavLink
            to="/login"
            className="flex items-center justify-center gap-2 w-full py-2 rounded-lg bg-blue-600/20 hover:bg-blue-600/30 text-blue-200 border border-blue-500/30 font-medium"
          >
            <Sliders className="w-3.5 h-3.5" /> Analyst Sign In
          </NavLink>
        )}
      </div>
    </div>
  );

  return (
    <div className="min-h-screen flex bg-[#040814] urban-grid-bg text-slate-100">
      {/* Desktop Sidebar */}
      <aside className="hidden lg:flex lg:w-64 lg:flex-col lg:fixed lg:inset-y-0 bg-[#070d1f]/95 border-r border-blue-500/15 backdrop-blur-xl z-30">
        {sidebarContent}
      </aside>

      {/* Mobile Drawer */}
      {mobileOpen && (
        <div className="fixed inset-0 z-50 lg:hidden flex">
          <div className="fixed inset-0 bg-black/70" onClick={() => setMobileOpen(false)} />
          <div className="relative w-72 max-w-full bg-[#070d1f] border-r border-blue-500/20 z-10">
            {sidebarContent}
          </div>
        </div>
      )}

      {/* Main Content */}
      <div className="flex-1 lg:pl-64 flex flex-col min-w-0">
        <header className="sticky top-0 z-20 h-14 px-4 sm:px-6 border-b border-blue-500/15 bg-[#040814]/80 backdrop-blur-md flex items-center justify-between gap-4">
          <div className="flex items-center gap-3">
            <button className="lg:hidden p-1.5 rounded-lg text-slate-300 hover:bg-blue-500/10" onClick={() => setMobileOpen(true)}>
              <Menu className="w-5 h-5" />
            </button>
            <div className="flex items-center gap-2 text-xs text-slate-400">
              <Activity className="w-3.5 h-3.5 text-emerald-400" />
              <span className="hidden sm:inline">Inference-First Architecture:</span>
              <span className="text-cyan-300 font-medium">Saved ML Artifacts Loaded</span>
            </div>
          </div>
          <div className="flex items-center gap-2">
            <span className="px-2.5 py-1 rounded-full text-[11px] bg-blue-500/10 border border-blue-500/25 text-blue-200">
              Historical / Simulated Reference + ML Predictions
            </span>
          </div>
        </header>

        <main className="flex-1 p-4 sm:p-6 lg:p-8 max-w-[1600px] w-full mx-auto">
          <motion.div
            initial={{ opacity: 0, y: 8 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.2 }}
          >
            <Outlet />
          </motion.div>
        </main>
      </div>
    </div>
  );
};
