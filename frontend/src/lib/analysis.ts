import { API_BASE_URL, ApiError, apiHeaders } from "@/lib/api";
import type { Normalization, Prediction, Reliability, SignalAnalysis } from "@/types/api";

/** Events streamed by POST /api/analysis/run (Server-Sent Events). */
export interface StageEvent {
  index: number;
  key: string;
  label: string;
  status: "processing" | "completed" | "failed";
  summary?: Record<string, unknown>;
  error?: string;
  duration_ms?: number;
  progress: number;
}

export interface AnalysisResult {
  run_id: number;
  model: { id: number; name: string };
  signal: {
    source: "upload" | "dataset";
    filename?: string;
    dataset_id?: number;
    dataset_name?: string;
    index?: number;
    layout: string;
    n_samples: number;
    size_bytes?: number;
    snr_db: number | null;
    split_subset: string | null;
    n_windows: number;
    discarded_samples: number;
  };
  ground_truth: { true_class: string; correct: boolean } | null;
  prediction: Prediction;
  reliability: Reliability;
  analysis: SignalAnalysis;
  windows: { window: number; start_sample: number; predicted_class: string; confidence: number }[];
  notes: string[];
}

export interface RunHandlers {
  onStart?: (stages: { key: string; label: string }[]) => void;
  onStage: (e: StageEvent) => void;
  onError: (e: { index: number; key: string; label: string; message: string }) => void;
  onComplete: (result: AnalysisResult) => void;
}

export type AnalysisInput =
  | { kind: "upload"; file: File }
  | { kind: "dataset"; datasetId: number; index: number };

export interface AnalysisOptions {
  modelId?: number;
  segment?: boolean;
  mcPasses?: number;
  normalization?: Normalization;
}

/**
 * Start the backend pipeline and dispatch its SSE events as they arrive.
 * Request-level failures (no trained model, TensorFlow missing, bad form) reject with ApiError
 * before any stage starts. Resolves when the stream ends (complete or error).
 */
export async function runAnalysis(
  input: AnalysisInput,
  opts: AnalysisOptions,
  handlers: RunHandlers,
  signal?: AbortSignal,
): Promise<void> {
  const form = new FormData();
  if (input.kind === "upload") form.append("file", input.file);
  else {
    form.append("dataset_id", String(input.datasetId));
    form.append("index", String(input.index));
  }
  if (opts.modelId) form.append("model_id", String(opts.modelId));
  form.append("segment", String(!!opts.segment));
  form.append("mc_passes", String(opts.mcPasses ?? 0));
  form.append("normalization", opts.normalization ?? "none");

  let res: Response;
  try {
    res = await fetch(`${API_BASE_URL}/analysis/run`, {
      method: "POST",
      body: form,
      headers: { ...apiHeaders(), Accept: "text/event-stream" },
      signal,
    });
  } catch (err) {
    if ((err as Error).name === "AbortError") throw err;
    throw new ApiError("Backend unreachable. Is the FastAPI server running?", 0);
  }
  if (!res.ok || !res.body) {
    let detail = res.statusText;
    try {
      const body = await res.json();
      detail = typeof body?.detail === "string" ? body.detail : JSON.stringify(body?.detail ?? detail);
    } catch {
      /* not JSON */
    }
    throw new ApiError(detail, res.status);
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let finished = false;

  const dispatch = (block: string) => {
    let event = "message";
    const data: string[] = [];
    for (const line of block.split("\n")) {
      if (line.startsWith("event:")) event = line.slice(6).trim();
      else if (line.startsWith("data:")) data.push(line.slice(5).trimStart());
    }
    if (!data.length) return;
    const payload = JSON.parse(data.join("\n"));
    if (event === "start") handlers.onStart?.(payload.stages);
    else if (event === "stage") handlers.onStage(payload as StageEvent);
    else if (event === "error") {
      finished = true;
      handlers.onError(payload);
    } else if (event === "complete") {
      finished = true;
      handlers.onComplete(payload.result as AnalysisResult);
    }
  };

  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true }).replace(/\r\n/g, "\n");
    let sep: number;
    while ((sep = buffer.indexOf("\n\n")) !== -1) {
      dispatch(buffer.slice(0, sep));
      buffer = buffer.slice(sep + 2);
    }
  }
  if (buffer.trim()) dispatch(buffer);
  if (!finished) throw new ApiError("The analysis stream ended unexpectedly before completion.", 0);
}
