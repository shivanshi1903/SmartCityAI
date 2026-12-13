import React, { useEffect } from "react";
import { BrowserRouter, Navigate, Route, Routes } from "react-router-dom";
import { API_BASE_URL } from "./api/client";
import { Layout } from "./components/Layout";
import { AIAnalystPage } from "./pages/AIAnalystPage";
import { AnomalyCenterPage } from "./pages/AnomalyCenterPage";
import { CommandCenterPage } from "./pages/CommandCenterPage";
import { DataExplorerPage } from "./pages/DataExplorerPage";
import { DomainIntelligencePage } from "./pages/DomainIntelligencePage";
import { LandingPage } from "./pages/LandingPage";
import { LoginPage } from "./pages/LoginPage";
import { ModelIntelligencePage } from "./pages/ModelIntelligencePage";
import { PredictionCenterPage } from "./pages/PredictionCenterPage";
import { ReportsPage } from "./pages/ReportsPage";
import { SettingsPage } from "./pages/SettingsPage";
import { ZoneIntelligencePage } from "./pages/ZoneIntelligencePage";

export const App: React.FC = () => {
  useEffect(() => {
    const checkHealth = async () => {
      try {
        const response = await fetch(`${API_BASE_URL}/api/health`);
        if (response.ok) {
          const data = await response.json();
          console.log("SmartCity AI Health:", data);
        }
      } catch (err) {
        console.warn("Health check skipped:", err);
      }
    };
    checkHealth();
  }, []);

  return (
    <BrowserRouter>
      <Routes>
        <Route path="/" element={<LandingPage />} />
        <Route path="/login" element={<LoginPage />} />
        <Route element={<Layout />}>
          <Route path="/command-center" element={<CommandCenterPage />} />
          <Route path="/traffic" element={<DomainIntelligencePage domain="traffic" />} />
          <Route path="/air-quality" element={<DomainIntelligencePage domain="air_quality" />} />
          <Route path="/energy" element={<DomainIntelligencePage domain="energy" />} />
          <Route path="/prediction-center" element={<PredictionCenterPage />} />
          <Route path="/zones" element={<ZoneIntelligencePage />} />
          <Route path="/anomalies" element={<AnomalyCenterPage />} />
          <Route path="/models" element={<ModelIntelligencePage />} />
          <Route path="/explorer" element={<DataExplorerPage />} />
          <Route path="/analyst" element={<AIAnalystPage />} />
          <Route path="/reports" element={<ReportsPage />} />
          <Route path="/settings" element={<SettingsPage />} />
        </Route>
        <Route path="*" element={<Navigate to="/" replace />} />
      </Routes>
    </BrowserRouter>
  );
};

export default App;
