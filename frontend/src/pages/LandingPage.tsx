import React, { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { ArrowRight, BrainCircuit, CheckCircle2, Cpu, Database, ShieldCheck, UploadCloud } from "lucide-react";
import { motion } from "framer-motion";
import { api } from "../api/client";

export const LandingPage: React.FC = () => {
  const [modelsCount, setModelsCount] = useState<number>(0);

  useEffect(() => {
    api.models().then((r) => setModelsCount(r.models?.length || 0)).catch(() => {});
  }, []);

  const pipelineSteps = [
    "Benchmark / Kaggle Dataset Ingestion",
    "Validation, Cleaning & Feature Engineering",
    "Chronological Train / Val / Test Split",
    "Model Selection & Saved .pkl Artifacts",
    "New User CSV Upload & Schema Validation",
    "Same Preprocessing → Saved Model → Forecast & Drift",
  ];

  return (
    <div className="min-h-screen bg-[#040814] urban-grid-bg text-slate-100 flex flex-col">
      <header className="px-6 sm:px-10 py-5 border-b border-blue-500/15 flex items-center justify-between max-w-7xl w-full mx-auto">
        <div className="flex items-center gap-3">
          <div className="w-10 h-10 rounded-xl bg-gradient-to-br from-blue-500 via-cyan-400 to-indigo-500 flex items-center justify-center shadow-lg shadow-cyan-500/20">
            <Cpu className="w-5 h-5 text-slate-950" />
          </div>
          <div>
            <div className="font-bold text-lg text-white tracking-tight">SmartCity AI</div>
            <div className="text-xs text-cyan-400">Predictive Urban Intelligence Platform</div>
          </div>
        </div>
        <div className="flex items-center gap-3">
          <Link to="/login" className="px-4 py-2 text-sm text-slate-300 hover:text-white">
            Sign In
          </Link>
          <Link
            to="/command-center"
            className="px-4 py-2 rounded-lg bg-gradient-to-r from-blue-600 to-cyan-500 hover:from-blue-500 hover:to-cyan-400 text-sm font-semibold text-white shadow-lg shadow-blue-600/25"
          >
            Launch Command Center
          </Link>
        </div>
      </header>

      <main className="flex-1 max-w-7xl w-full mx-auto px-6 sm:px-10 py-14 space-y-16">
        <motion.section
          initial={{ opacity: 0, y: 16 }}
          animate={{ opacity: 1, y: 0 }}
          className="grid lg:grid-cols-12 gap-10 items-center"
        >
          <div className="lg:col-span-7 space-y-6">
            <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-cyan-500/10 border border-cyan-400/30 text-cyan-300 text-xs font-medium">
              <CheckCircle2 className="w-3.5 h-3.5" />
              {modelsCount > 0 ? `${modelsCount} Trained Predictive Models Ready for Inference` : "End-to-End ML Training & Inference Engine"}
            </div>
            <h1 className="text-4xl sm:text-5xl font-extrabold tracking-tight text-white leading-tight">
              Real Predictive Urban Intelligence.{" "}
              <span className="bg-gradient-to-r from-cyan-400 via-blue-400 to-indigo-400 bg-clip-text text-transparent">
                Trained on Benchmark Data, Built for Unseen City Sensors.
              </span>
            </h1>
            <p className="text-slate-300 text-lg leading-relaxed max-w-2xl">
              SmartCity AI trains multi-horizon Traffic, Air Quality (AQI), Energy Consumption, and Multi-Sensor Anomaly Detection models using Kaggle &amp; Urban Benchmark datasets, serializes reusable preprocessing + model artifacts, and executes real-time schema-validated inference on newly uploaded city CSVs.
            </p>
            <div className="flex flex-wrap gap-4 pt-2">
              <Link
                to="/prediction-center"
                className="inline-flex items-center gap-2 px-6 py-3 rounded-xl bg-gradient-to-r from-blue-600 to-cyan-500 hover:from-blue-500 hover:to-cyan-400 font-semibold text-white shadow-xl shadow-blue-600/25"
              >
                <UploadCloud className="w-4 h-4" /> Open Smart Prediction Center
              </Link>
              <Link
                to="/models"
                className="inline-flex items-center gap-2 px-6 py-3 rounded-xl bg-navy-850 hover:bg-navy-800 border border-blue-500/30 font-semibold text-slate-200"
              >
                <BrainCircuit className="w-4 h-4 text-cyan-400" /> View Model Intelligence <ArrowRight className="w-4 h-4" />
              </Link>
            </div>
          </div>

          <div className="lg:col-span-5 glass-panel rounded-2xl p-6 space-y-4">
            <div className="text-xs uppercase tracking-widest text-cyan-400 font-semibold">End-to-End ML Pipeline</div>
            <div className="space-y-2.5">
              {pipelineSteps.map((step, idx) => (
                <div key={step} className="flex items-center gap-3 p-2.5 rounded-lg bg-navy-900/80 border border-blue-500/15">
                  <span className="w-6 h-6 rounded-md bg-blue-500/20 text-cyan-300 font-mono text-xs flex items-center justify-center font-bold">
                    {idx + 1}
                  </span>
                  <span className="text-sm text-slate-200">{step}</span>
                </div>
              ))}
            </div>
          </div>
        </motion.section>

        <section className="grid md:grid-cols-3 gap-6">
          <div className="glass-panel rounded-2xl p-6 space-y-2">
            <ShieldCheck className="w-6 h-6 text-emerald-400" />
            <h3 className="font-semibold text-white">Strict Validation &amp; Drift Detection</h3>
            <p className="text-sm text-slate-400">
              Every CSV upload is checked for schema, types, ranges, missingness, and Kolmogorov-Smirnov / distribution drift against training baselines before inference.
            </p>
          </div>
          <div className="glass-panel rounded-2xl p-6 space-y-2">
            <BrainCircuit className="w-6 h-6 text-cyan-400" />
            <h3 className="font-semibold text-white">No Retraining on Upload</h3>
            <p className="text-sm text-slate-400">
              Inference loads serialized <code className="text-cyan-300">.pkl</code> model &amp; preprocessing artifacts directly, preserving exact scaling, encoding, and lag transforms.
            </p>
          </div>
          <div className="glass-panel rounded-2xl p-6 space-y-2">
            <Database className="w-6 h-6 text-indigo-400" />
            <h3 className="font-semibold text-white">AWS &amp; PostgreSQL Ready</h3>
            <p className="text-sm text-slate-400">
              14-table relational audit &amp; forecast storage compatible with AWS RDS PostgreSQL, S3 artifact sync, SageMaker endpoints, and Bedrock Urban Analyst.
            </p>
          </div>
        </section>
      </main>
    </div>
  );
};
