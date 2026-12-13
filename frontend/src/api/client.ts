export interface AuthUser {
  id: number;
  email: string;
  full_name: string;
  role: string;
  auth_provider: string;
}

export const API_BASE_URL = (import.meta.env.VITE_API_BASE_URL || "").trim().replace(/\/+$/, "");
const API_BASE = `${API_BASE_URL}/api`;

function getHeaders(extra: Record<string, string> = {}): Record<string, string> {
  const token = localStorage.getItem("smartcity_token");
  const headers: Record<string, string> = { ...extra };
  if (token) {
    headers["Authorization"] = `Bearer ${token}`;
  }
  return headers;
}

async function request<T>(path: string, init: RequestInit = {}): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    ...init,
    headers: getHeaders((init.headers as Record<string, string>) || {}),
  });
  if (!res.ok) {
    let detail = `Request failed (${res.status})`;
    try {
      const data = await res.json();
      detail = data.detail || data.message || JSON.stringify(data);
    } catch {
      detail = await res.text();
    }
    throw new Error(detail);
  }
  return res.json() as Promise<T>;
}

export const api = {
  health: () => request<{ status: string; database_engine: string; models_loaded: Record<string, boolean> }>("/health"),

  login: (email: string, password: string) =>
    request<{ access_token: string; user: AuthUser }>("/auth/login", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ email, password }),
    }),

  register: (email: string, full_name: string, password: string) =>
    request<{ access_token: string; user: AuthUser }>("/auth/register", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ email, full_name, password }),
    }),

  dashboardSummary: () => request<any>("/dashboard/summary"),
  models: () => request<{ models: any[] }>("/models"),
  modelDetail: (modelId: string) => request<any>(`/models/${modelId}`),
  modelMetrics: (modelId: string) => request<any>(`/models/${modelId}/metrics`),
  modelSchema: (modelId?: string) => request<any>(modelId ? `/models/${modelId}/schema` : "/model/schema"),
  trainModels: (models?: string[]) =>
    request<any>("/model/train", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ models: models || null }),
    }),

  datasets: () => request<{ datasets: any[] }>("/datasets"),
  zones: () => request<{ zones: any[] }>("/zones"),
  explorer: (domain?: string, zoneCode?: string, limit = 120) => {
    const params = new URLSearchParams();
    if (domain) params.set("domain", domain);
    if (zoneCode) params.set("zone_code", zoneCode);
    params.set("limit", String(limit));
    return request<any>(`/explorer?${params.toString()}`);
  },
  anomalies: (limit = 100) => request<any>(`/anomalies?limit=${limit}`),

  validateUpload: (modelId: string, file: File) => {
    const fd = new FormData();
    fd.append("model_id", modelId);
    fd.append("file", file);
    return request<any>("/data/validate", { method: "POST", body: fd });
  },

  driftCheck: (modelId: string, file: File) => {
    const fd = new FormData();
    fd.append("model_id", modelId);
    fd.append("file", file);
    return request<any>("/data/drift-check", { method: "POST", body: fd });
  },

  uploadAndPredict: (modelId: string, horizonHours: number, file: File) => {
    const fd = new FormData();
    fd.append("model_id", modelId);
    fd.append("horizon_hours", String(horizonHours));
    fd.append("file", file);
    return request<any>("/predictions/upload", { method: "POST", body: fd });
  },

  predictSingle: (modelId: string, horizonHours: number, features: Record<string, any>) =>
    request<any>("/predictions/single", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model_id: modelId, horizon_hours: horizonHours, features }),
    }),

  predictionHistory: (limit = 25) => request<{ batches: any[] }>(`/predictions/history?limit=${limit}`),
  predictionBatch: (batchId: string) => request<any>(`/predictions/${batchId}`),
  predictionSummary: (batchId: string) => request<any>(`/predictions/${batchId}/summary`),

  explainWithAnalyst: (question: string, modelId?: string, batchId?: string) =>
    request<any>("/analyst/explain", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, model_id: modelId || null, batch_id: batchId || null }),
    }),

  reports: () => request<any>("/reports"),
  settingsStatus: () => request<any>("/settings/status"),

  templateUrl: (modelId: string) => `${API_BASE}/models/${modelId}/template`,
  sampleCsvUrl: (modelId: string) => `${API_BASE}/samples/${modelId}`,
  downloadBatchUrl: (batchId: string) => `${API_BASE}/predictions/${batchId}/download`,

  fetchSampleFile: async (modelId: string): Promise<File> => {
    const res = await fetch(`${API_BASE}/samples/${modelId}`);
    if (!res.ok) throw new Error(`Failed to fetch unseen test sample for ${modelId}`);
    const blob = await res.blob();
    return new File([blob], `${modelId}_unseen_test_sample.csv`, { type: "text/csv" });
  },
};
