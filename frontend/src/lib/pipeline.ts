import { API_BASE_URL, ApiError, apiHeaders } from "@/lib/api";
import type { AppSettings, Dataset } from "@/types/api";

export type PipelineStageStatus = "pending" | "processing" | "completed" | "failed";

export interface PipelineRunStage {
  key: string;
  label: string;
  status: PipelineStageStatus;
  started_at?: string;
  finished_at?: string;
  duration_ms?: number;
  summary?: Record<string, unknown>;
  error?: string | null;
}

export interface PipelineRun {
  id: number;
  dataset_id: number | null;
  status: "queued" | "running" | "completed" | "failed" | "cancelled";
  queue_position: number | null;
  current_stage: number;
  progress: number;
  stages: PipelineRunStage[];
  detail: {
    stage: string;
    phase: string;
    epoch: number;
    epochs: number;
    elapsed_seconds?: number;
    last?: Record<string, number>;
    model_id?: number;
  } | null;
  config: AppSettings;
  split_id: number | null;
  model_id: number | null;
  calibration_id: number | null;
  summary: {
    dataset_id: number;
    split_id: number;
    model_id: number;
    calibration_id: number;
    test_accuracy: number | null;
    test_macro_f1: number | null;
    test_top3_accuracy: number | null;
    temperature: number | null;
    test_ece_before: number | null;
    test_ece_after: number | null;
    samples_exported: number;
    samples_dir: string | null;
  } | null;
  error_message: string | null;
  created_at: string | null;
  finished_at: string | null;
}

export interface DatasetUploadSpec {
  extensions: string[];
  accept: string;
  max_bytes: number;
  expected: string;
  notes: string[];
}

async function json<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(`${API_BASE_URL}${path}`, {
      ...init,
      headers: { "Content-Type": "application/json", ...apiHeaders(), ...init?.headers },
    });
  } catch {
    throw new ApiError("Backend unreachable. Is the FastAPI server running?", 0);
  }
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const b = await res.json();
      detail = typeof b?.detail === "string" ? b.detail : Array.isArray(b?.detail) ? b.detail.map((d: { msg: string }) => d.msg).join("; ") : detail;
    } catch {
      /* ignore */
    }
    throw new ApiError(detail, res.status);
  }
  return (await res.json()) as T;
}

export interface ChannelOptions {
  timing_offset: boolean;
  multipath: boolean;
  cfo_max: number;
  phase_offset: boolean;
}

export interface GenerateDatasetRequest {
  name?: string;
  frames_per_cell: number;
  snr_min: number;
  snr_max: number;
  snr_step: number;
  seed: number;
  channel: ChannelOptions;
}

export interface SampleGroup {
  group: string;
  source: "held-out test split" | "signal generator";
  count: number;
  files: { file: string; file_csv?: string; true_class: string; snr_db: number }[];
}

export const pipelineApi = {
  generateDataset: (body: GenerateDatasetRequest) =>
    json<Dataset>("/datasets/generate", { method: "POST", body: JSON.stringify(body) }),
  combineDatasets: (ids: number[], name?: string) =>
    json<Dataset>("/datasets/combine", { method: "POST", body: JSON.stringify({ dataset_ids: ids, name: name || null }) }),
  sampleLibrary: () => json<SampleGroup[]>("/samples"),
  generateInputs: (body: { per_cell: number; snrs: number[]; seed: number; channel?: ChannelOptions }) =>
    json<{ group: string; count: number }>("/samples/generate", { method: "POST", body: JSON.stringify(body) }),
  /** Fetch a library file and wrap it as a File, so it goes through the normal upload path. */
  sampleFile: async (group: string, file: string): Promise<File> => {
    const res = await fetch(`${API_BASE_URL}/samples/${encodeURIComponent(group)}/${encodeURIComponent(file)}`, { headers: apiHeaders() });
    if (!res.ok) throw new ApiError(`Could not load ${file} (${res.status})`, res.status);
    return new File([await res.blob()], file, { type: "application/octet-stream" });
  },
  uploadSpec: () => json<DatasetUploadSpec>("/datasets/upload-spec"),
  start: (datasetId: number, overrides?: Partial<AppSettings>) =>
    json<PipelineRun>("/pipeline/runs", { method: "POST", body: JSON.stringify({ dataset_id: datasetId, overrides: overrides ?? null }) }),
  list: () => json<PipelineRun[]>("/pipeline/runs?limit=10"),
  get: (id: number) => json<PipelineRun>(`/pipeline/runs/${id}`),
  cancel: (id: number) => json<PipelineRun>(`/pipeline/runs/${id}/cancel`, { method: "POST" }),
};

/**
 * Upload a dataset file as a raw streamed body (XHR, so real upload progress is available).
 * The backend checks extension, real file content and size before registering it.
 */
export function uploadDataset(
  file: File,
  onProgress: (fraction: number) => void,
): { promise: Promise<Dataset>; abort: () => void } {
  const xhr = new XMLHttpRequest();
  const promise = new Promise<Dataset>((resolve, reject) => {
    xhr.open("POST", `${API_BASE_URL}/datasets/upload?filename=${encodeURIComponent(file.name)}`);
    xhr.setRequestHeader("Content-Type", "application/octet-stream");
    Object.entries(apiHeaders()).forEach(([k, v]) => xhr.setRequestHeader(k, v));
    xhr.upload.onprogress = (e) => e.lengthComputable && onProgress(e.loaded / e.total);
    xhr.onload = () => {
      let body: { detail?: unknown } | Dataset | null = null;
      try {
        body = JSON.parse(xhr.responseText);
      } catch {
        /* ignore */
      }
      if (xhr.status >= 200 && xhr.status < 300) resolve(body as Dataset);
      else {
        const d = (body as { detail?: unknown } | null)?.detail;
        reject(new ApiError(typeof d === "string" ? d : `Upload failed (${xhr.status})`, xhr.status));
      }
    };
    xhr.onerror = () => reject(new ApiError("Backend unreachable during upload", 0));
    xhr.onabort = () => reject(new ApiError("Upload cancelled", 0));
    xhr.send(file);
  });
  return { promise, abort: () => xhr.abort() };
}

/** Live run snapshots over Server-Sent Events (EventSource reconnects automatically). */
export function subscribeRun(id: number, onSnapshot: (r: PipelineRun) => void, onEnd: () => void): () => void {
  const es = new EventSource(`${API_BASE_URL}/pipeline/runs/${id}/events`);
  es.addEventListener("snapshot", (e) => onSnapshot(JSON.parse((e as MessageEvent).data)));
  es.addEventListener("end", () => {
    es.close();
    onEnd();
  });
  return () => es.close();
}
