// API helpers — all calls go to /api/... (proxied to FastAPI :8000).

export type Algorithm = "sft" | "dpo" | "kto" | "orpo" | "simpo";
export type Preset = "ultra_light" | "balanced" | "quality";

export interface TrainRequest {
  algorithm: Algorithm;
  preset: Preset;
  output_dir: string;
  dataset?: string;
  base_model?: string;
}

export interface TrainJobInfo {
  id: string;
  status: string;
  algorithm: string;
  preset: string;
  dataset: string;
  output_dir: string;
  created_at: number;
  started_at: number | null;
  finished_at: number | null;
  error: string | null;
  result: Record<string, unknown> | null;
}

export interface AlgorithmInfo { name: string; description: string }
export interface HealthInfo {
  status: string;
  gpu_available: boolean;
  gpu_name?: string;
  vram_total_gb?: number;
  vram_allocated_gb?: number;
}
export interface AdapterInfo {
  path: string;
  name: string;
  algorithm?: string | null;
  final_loss?: number | null;
  size_mb?: number | null;
  modified_at?: number | null;
}
export interface MemoryEstimate {
  estimated_peak_gb: number;
  available_gb: number;
  headroom_gb: number;
  utilization: number;
  level: "ok" | "caution" | "risky" | "infeasible";
  message: string;
}

async function json<T>(r: Response): Promise<T> {
  if (!r.ok) throw new Error(`${r.status}: ${await r.text()}`);
  return r.json();
}

export const api = {
  health: () => fetch("/api/health").then(r => json<HealthInfo>(r)),
  algorithms: () => fetch("/api/algorithms").then(r => json<AlgorithmInfo[]>(r)),
  adapters: () => fetch("/api/adapters").then(r => json<AdapterInfo[]>(r)),

  startTrain: (req: TrainRequest) =>
    fetch("/api/train", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(req),
    }).then(r => json<TrainJobInfo>(r)),

  estimateMemory: (req: TrainRequest) =>
    fetch("/api/train/estimate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(req),
    }).then(r => json<MemoryEstimate>(r)),

  listJobs: () => fetch("/api/train/jobs").then(r => json<TrainJobInfo[]>(r)),
  getJob: (id: string) => fetch(`/api/train/jobs/${id}`).then(r => json<TrainJobInfo>(r)),
  cancelJob: (id: string) =>
    fetch(`/api/train/jobs/${id}/cancel`, { method: "POST" })
      .then(r => json<{ id: string; cancel_requested: boolean }>(r)),

  chatOnce: (body: {
    message: string;
    adapter?: string;
    max_new_tokens?: number;
    temperature?: number;
    system_prompt?: string;
  }) =>
    fetch("/api/chat/once", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }).then(r => json<{ text: string }>(r)),

  runEval: (body: { adapter: string; dataset_path: string; max_new_tokens?: number }) =>
    fetch("/api/eval", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }).then(r =>
      json<{ bleu: number; rouge1: number; rouge2: number; rougeL: number; n: number }>(r)
    ),
};
