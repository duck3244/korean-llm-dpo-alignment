"""헬스 / 시스템 정보."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from fastapi import APIRouter

from api.schemas import AdapterInfo, AlgorithmInfo, HealthResponse
from core.trainer_factory import supported_algorithms

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
def health():
    cuda = torch.cuda.is_available()
    if cuda:
        props = torch.cuda.get_device_properties(0)
        return HealthResponse(
            status="ok",
            gpu_available=True,
            gpu_name=props.name,
            vram_total_gb=props.total_memory / 1024 ** 3,
            vram_allocated_gb=torch.cuda.memory_allocated() / 1024 ** 3,
        )
    return HealthResponse(status="ok", gpu_available=False)


@router.get("/algorithms", response_model=list[AlgorithmInfo])
def algorithms():
    return [AlgorithmInfo(name=n, description=d) for n, d in supported_algorithms().items()]


@router.get("/adapters", response_model=list[AdapterInfo])
def adapters(root: str = "./output"):
    """출력 디렉토리(기본 ./output) 하위에서 adapter_config.json 이 있는 LoRA 어댑터 디렉토리를 나열."""
    base = Path(root)
    if not base.exists() or not base.is_dir():
        return []
    out: list[AdapterInfo] = []
    for d in sorted(base.iterdir()):
        cfg = d / "adapter_config.json"
        if not cfg.is_file():
            continue
        weights = d / "adapter_model.safetensors"
        snap = d / "config_snapshot.json"
        algorithm = None
        final_loss = None
        if snap.is_file():
            try:
                meta = json.loads(snap.read_text(encoding="utf-8"))
                algorithm = meta.get("algorithm")
            except Exception:
                pass
        # final_loss 는 README.md 에 자동 기록되지만 파싱 부담이라 생략 — UI 표시는 algorithm 만으로 충분
        out.append(AdapterInfo(
            path=f"./output/{d.name}" if root == "./output" else str(d),
            name=d.name,
            algorithm=algorithm,
            final_loss=final_loss,
            size_mb=round(weights.stat().st_size / 1024 / 1024, 2) if weights.is_file() else None,
            modified_at=cfg.stat().st_mtime,
        ))
    return out
