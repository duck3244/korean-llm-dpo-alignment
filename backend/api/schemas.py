"""API Pydantic 스키마."""

from __future__ import annotations

from typing import List, Literal, Optional

from pydantic import BaseModel, Field


Algorithm = Literal["sft", "dpo", "kto", "orpo", "simpo"]
Preset = Literal["ultra_light", "balanced", "quality"]


class TrainRequest(BaseModel):
    algorithm: Algorithm = "dpo"
    preset: Preset = "balanced"
    output_dir: str = Field(default="./output/run", description="LoRA 어댑터 저장 경로")
    dataset: Optional[str] = Field(default=None, description="HF dataset name 또는 로컬 CSV 경로")
    base_model: Optional[str] = None


class TrainJobInfo(BaseModel):
    id: str
    status: str
    algorithm: str
    preset: str
    dataset: str
    output_dir: str
    created_at: float
    started_at: Optional[float] = None
    finished_at: Optional[float] = None
    error: Optional[str] = None
    result: Optional[dict] = None


class ChatRequest(BaseModel):
    message: str
    adapter: Optional[str] = Field(default=None, description="없으면 베이스 모델로 응답")
    max_new_tokens: int = 512
    temperature: float = 0.7
    top_p: float = 0.9
    system_prompt: Optional[str] = None


class HealthResponse(BaseModel):
    status: str
    gpu_available: bool
    gpu_name: Optional[str] = None
    vram_total_gb: Optional[float] = None
    vram_allocated_gb: Optional[float] = None


class AlgorithmInfo(BaseModel):
    name: str
    description: str


class AdapterInfo(BaseModel):
    path: str = Field(description="상대 경로 — 그대로 chat/eval API의 adapter 필드에 사용")
    name: str = Field(description="디렉토리명")
    algorithm: Optional[str] = None
    final_loss: Optional[float] = None
    size_mb: Optional[float] = None
    modified_at: Optional[float] = None


class MemoryEstimateResponse(BaseModel):
    estimated_peak_gb: float
    available_gb: float
    headroom_gb: float
    utilization: float
    level: Literal["ok", "caution", "risky", "infeasible"]
    message: str


class EvalRequest(BaseModel):
    adapter: str
    dataset_path: str = Field(description="CSV with columns: question,answer")
    max_new_tokens: int = 256


class EvalResult(BaseModel):
    bleu: float
    rouge1: float
    rouge2: float
    rougeL: float
    n: int
