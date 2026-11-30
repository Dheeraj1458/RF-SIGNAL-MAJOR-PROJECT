import type {
  AppSettings,
  CalibrationRequest,
  CalibrationRun,
  DataSplit,
  Dataset,
  DatasetCreate,
  DatasetFile,
  DatasetStatistics,
  EvaluationRun,
  HealthResponse,
  MlRuntime,
  ModelRecord,
  ModulationClass,
  PredictionPage,
  PredictionSummary,
  RunDetail,
  SnrAnalysis,
  Normalization,
  SampleAnalysis,
  SampleList,
  SamplePrediction,
  SplitCreate,
  SystemStatus,
  TrainRequest,
  UploadPrediction,
  UploadAnalysis,
  UploadFormat,
} from "@/types/api";

// VITE_API_URL set   -> call the backend directly (backend CORS_ORIGINS must allow this page).
// VITE_API_URL empty -> same-origin "/api", proxied by the Vite dev server (see vite.config.ts).
export const API_BASE_URL = (import.meta.env.VITE_API_URL || "/api").replace(/\/$/, "");

export class ApiError extends Error {
  constructor(
    message: string,
    public status: number,
  ) {
    super(message);
    this.name = "ApiError";
  }
}

// Optional shared key for state-changing endpoints (only when the backend sets API_KEY).
// NOTE: anything prefixed VITE_ is embedded in the JS bundle - it is not a secret from
// people who can load the page; it only keeps other network clients out.
const API_KEY = import.meta.env.VITE_API_KEY;

/** Headers for raw fetch calls (e.g. the SSE analysis stream). */
export function apiHeaders(): Record<string, string> {
  return API_KEY ? { "X-API-Key": API_KEY } : {};
}

function baseHeaders(isForm: boolean, extra?: HeadersInit): HeadersInit {
  return {
    ...(isForm ? {} : { "Content-Type": "application/json" }),
    ...(API_KEY ? { "X-API-Key": API_KEY } : {}),
    ...extra,
  };
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const isForm = init?.body instanceof FormData;
  let res: Response;
  try {
    res = await fetch(`${API_BASE_URL}${path}`, {
      ...init,
      // Let the browser set the multipart boundary for FormData bodies.
      headers: baseHeaders(isForm, init?.headers),
    });
  } catch {
    throw new ApiError("Backend unreachable. Is the FastAPI server running?", 0);
  }

  if (!res.ok) {
    let detail = res.statusText;
    try {
      const body = await res.json();
      if (typeof body?.detail === "string") detail = body.detail;
      else if (Array.isArray(body?.detail)) detail = body.detail.map((d: { msg: string }) => d.msg).join("; ");
    } catch {
      /* non-JSON error body */
    }
    throw new ApiError(detail, res.status);
  }

  if (res.status === 204) return undefined as T;
  return (await res.json()) as T;
}

/** Download a file produced by the backend (report / CSV) through fetch, then save it. */
export async function downloadFile(path: string, fallbackName: string): Promise<void> {
  let res: Response;
  try {
    res = await fetch(`${API_BASE_URL}${path}`, { headers: baseHeaders(true) });
  } catch {
    throw new ApiError("Backend unreachable. Is the FastAPI server running?", 0);
  }
  if (!res.ok) {
    let detail = res.statusText;
    try {
      detail = (await res.json())?.detail ?? detail;
    } catch {
      /* ignore */
    }
    throw new ApiError(String(detail), res.status);
  }
  const match = /filename="([^"]+)"/.exec(res.headers.get("content-disposition") ?? "");
  const url = URL.createObjectURL(await res.blob());
  const a = document.createElement("a");
  a.href = url;
  a.download = match?.[1] ?? fallbackName;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function query(params: Record<string, string | number | null | undefined>) {
  const q = new URLSearchParams();
  Object.entries(params).forEach(([k, v]) => {
    if (v !== undefined && v !== null && v !== "") q.set(k, String(v));
  });
  const s = q.toString();
  return s ? `?${s}` : "";
}

export interface HistoryQuery {
  model_id?: number;
  level?: string;
  source?: string;
  modulation?: string;
  q?: string;
}

export interface SampleQuery {
  modulation?: string;
  snr_db?: number;
  split_id?: number;
  subset?: "train" | "val" | "test";
  offset?: number;
  limit?: number;
}

export const api = {
  health: () => request<HealthResponse>("/health"),
  systemStatus: () => request<SystemStatus>("/system/status"),

  // datasets
  listDatasetFiles: () => request<DatasetFile[]>("/datasets/files"),
  listDatasets: () => request<Dataset[]>("/datasets"),
  getDataset: (id: number) => request<Dataset>(`/datasets/${id}`),
  createDataset: (body: DatasetCreate) =>
    request<Dataset>("/datasets", { method: "POST", body: JSON.stringify(body) }),
  deleteDataset: (id: number) => request<void>(`/datasets/${id}`, { method: "DELETE" }),
  ingestDataset: (id: number) => request<Dataset>(`/datasets/${id}/ingest`, { method: "POST" }),
  datasetStatistics: (id: number) => request<DatasetStatistics>(`/datasets/${id}/statistics`),
  listSamples: (id: number, q: SampleQuery) =>
    request<SampleList>(`/datasets/${id}/samples${query({ ...q })}`),
  analyzeSample: (id: number, index: number, normalization: Normalization) =>
    request<SampleAnalysis>(`/datasets/${id}/samples/${index}${query({ normalization })}`),
  listSplits: (id: number) => request<DataSplit[]>(`/datasets/${id}/splits`),
  createSplit: (id: number, body: SplitCreate) =>
    request<DataSplit>(`/datasets/${id}/splits`, { method: "POST", body: JSON.stringify(body) }),
  deleteSplit: (id: number, splitId: number) =>
    request<void>(`/datasets/${id}/splits/${splitId}`, { method: "DELETE" }),

  // signals
  uploadFormat: () => request<UploadFormat>("/signals/format"),
  analyzeUpload: (file: File, normalization: Normalization) => {
    const form = new FormData();
    form.append("file", file);
    form.append("normalization", normalization);
    return request<UploadAnalysis>("/signals/analyze", { method: "POST", body: form });
  },

  // models
  mlRuntime: () => request<MlRuntime>("/models/runtime"),
  listModels: () => request<ModelRecord[]>("/models"),
  getModel: (id: number) => request<ModelRecord>(`/models/${id}`),
  trainModel: (body: TrainRequest) =>
    request<ModelRecord>("/models/train", { method: "POST", body: JSON.stringify(body) }),
  cancelTraining: (id: number) => request<ModelRecord>(`/models/${id}/cancel`, { method: "POST" }),
  deleteModel: (id: number) => request<void>(`/models/${id}`, { method: "DELETE" }),
  modelEvaluation: (id: number) => request<EvaluationRun>(`/models/${id}/evaluation`),
  predictSample: (id: number, index: number, mcPasses = 0, datasetId?: number) =>
    request<SamplePrediction>(`/models/${id}/predict/sample`, {
      method: "POST",
      body: JSON.stringify({ index, dataset_id: datasetId ?? null, mc_passes: mcPasses }),
    }),
  predictUpload: (id: number, file: File, segment: boolean, mcPasses = 0) => {
    const form = new FormData();
    form.append("file", file);
    form.append("segment", String(segment));
    form.append("mc_passes", String(mcPasses));
    return request<UploadPrediction>(`/models/${id}/predict/upload`, { method: "POST", body: form });
  },

  // reliability
  calibrate: (id: number, body: CalibrationRequest) =>
    request<CalibrationRun>(`/reliability/models/${id}/calibrate`, { method: "POST", body: JSON.stringify(body) }),
  latestCalibration: (id: number) => request<CalibrationRun>(`/reliability/models/${id}/calibration`),

  // prediction history & reports
  listPredictions: (q: HistoryQuery & { sort?: "date" | "confidence"; order?: "asc" | "desc"; offset?: number; limit?: number }) =>
    request<PredictionPage>(`/predictions${query({ ...q })}`),
  predictionSummary: (modelId?: number) => request<PredictionSummary>(`/predictions/summary${query({ model_id: modelId })}`),
  deletePrediction: (id: number) => request<void>(`/predictions/${id}`, { method: "DELETE" }),
  clearPredictions: (modelId?: number) =>
    request<{ deleted: number }>(`/predictions${query({ model_id: modelId })}`, { method: "DELETE" }),
  getRun: (id: number) => request<RunDetail>(`/predictions/${id}`),
  downloadRun: (id: number, format: "json" | "csv") =>
    downloadFile(`/predictions/${id}/download${query({ format })}`, `run_${String(id).padStart(6, "0")}.${format}`),
  exportPredictionsCsv: (q: HistoryQuery) =>
    downloadFile(`/predictions/export.csv${query({ ...q })}`, "prediction_history.csv"),
  exportReport: (modelId: number, format: "markdown" | "json") =>
    downloadFile(`/models/${modelId}/report${query({ format })}`, `model_${modelId}_report.${format === "json" ? "json" : "md"}`),
  modulationClasses: () => request<ModulationClass[]>("/modulation-classes"),
  snrAnalysis: (modelId?: number) =>
    request<SnrAnalysis>(`/snr-analysis${query({ model_id: modelId })}`),

  // settings
  getSettings: () => request<AppSettings>("/settings"),
  updateSettings: (body: Partial<AppSettings>) =>
    request<AppSettings>("/settings", { method: "PUT", body: JSON.stringify(body) }),
  resetSettings: () => request<AppSettings>("/settings/reset", { method: "POST" }),
  defaultSettings: () => request<AppSettings>("/settings/defaults"),
};
