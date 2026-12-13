import React, { useState } from "react";
import { useNavigate } from "react-router-dom";
import { Cpu, Lock, Mail, User } from "lucide-react";
import { api } from "../api/client";

export const LoginPage: React.FC = () => {
  const [mode, setMode] = useState<"login" | "register">("login");
  const [email, setEmail] = useState("analyst@smartcity.ai");
  const [password, setPassword] = useState("SmartCity2026!");
  const [fullName, setFullName] = useState("");
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);
  const navigate = useNavigate();

  const submit = async (e: React.FormEvent) => {
    e.preventDefault();
    setError("");
    setLoading(true);
    try {
      const res =
        mode === "login"
          ? await api.login(email, password)
          : await api.register(email, fullName || "Urban Analyst", password);
      localStorage.setItem("smartcity_token", res.access_token);
      localStorage.setItem("smartcity_user", JSON.stringify(res.user));
      navigate("/command-center");
    } catch (err: any) {
      setError(err.message || "Authentication failed");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="min-h-screen bg-[#040814] urban-grid-bg flex items-center justify-center p-6">
      <div className="glass-panel rounded-2xl p-8 w-full max-w-md space-y-6">
        <div className="flex items-center gap-3">
          <div className="w-10 h-10 rounded-xl bg-gradient-to-br from-blue-500 to-cyan-400 flex items-center justify-center">
            <Cpu className="w-5 h-5 text-slate-950" />
          </div>
          <div>
            <h1 className="text-xl font-bold text-white">SmartCity AI Console</h1>
            <p className="text-xs text-slate-400">JWT / Cognito-ready Analyst Authentication</p>
          </div>
        </div>

        <div className="flex rounded-lg bg-navy-900 p-1 border border-blue-500/20">
          <button
            type="button"
            onClick={() => setMode("login")}
            className={`flex-1 py-2 text-xs font-semibold rounded-md ${mode === "login" ? "bg-blue-600 text-white" : "text-slate-400"}`}
          >
            Sign In
          </button>
          <button
            type="button"
            onClick={() => setMode("register")}
            className={`flex-1 py-2 text-xs font-semibold rounded-md ${mode === "register" ? "bg-blue-600 text-white" : "text-slate-400"}`}
          >
            Create Account
          </button>
        </div>

        {error && (
          <div className="p-3 rounded-lg bg-rose-500/15 border border-rose-500/35 text-rose-200 text-xs">{error}</div>
        )}

        <form onSubmit={submit} className="space-y-4">
          {mode === "register" && (
            <div>
              <label className="block text-xs text-slate-300 mb-1">Full Name</label>
              <div className="relative">
                <User className="w-4 h-4 text-slate-400 absolute left-3 top-3" />
                <input
                  value={fullName}
                  onChange={(e) => setFullName(e.target.value)}
                  required
                  className="w-full pl-9 pr-3 py-2.5 rounded-lg bg-navy-950 border border-blue-500/25 text-sm text-white focus:outline-none focus:border-cyan-400"
                  placeholder="Dr. Maya Lin"
                />
              </div>
            </div>
          )}

          <div>
            <label className="block text-xs text-slate-300 mb-1">Email</label>
            <div className="relative">
              <Mail className="w-4 h-4 text-slate-400 absolute left-3 top-3" />
              <input
                type="email"
                value={email}
                onChange={(e) => setEmail(e.target.value)}
                required
                className="w-full pl-9 pr-3 py-2.5 rounded-lg bg-navy-950 border border-blue-500/25 text-sm text-white focus:outline-none focus:border-cyan-400"
              />
            </div>
          </div>

          <div>
            <label className="block text-xs text-slate-300 mb-1">Password</label>
            <div className="relative">
              <Lock className="w-4 h-4 text-slate-400 absolute left-3 top-3" />
              <input
                type="password"
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                required
                className="w-full pl-9 pr-3 py-2.5 rounded-lg bg-navy-950 border border-blue-500/25 text-sm text-white focus:outline-none focus:border-cyan-400"
              />
            </div>
          </div>

          <button
            type="submit"
            disabled={loading}
            className="w-full py-2.5 rounded-lg bg-gradient-to-r from-blue-600 to-cyan-500 hover:from-blue-500 hover:to-cyan-400 font-semibold text-sm text-white disabled:opacity-50"
          >
            {loading ? "Authenticating..." : mode === "login" ? "Sign In to Platform" : "Register Analyst"}
          </button>
        </form>

        <div className="text-[11px] text-slate-400 text-center">
          Default seeded analyst credentials pre-filled for local evaluation (<code className="text-cyan-300">analyst@smartcity.ai</code>).
        </div>
      </div>
    </div>
  );
};
