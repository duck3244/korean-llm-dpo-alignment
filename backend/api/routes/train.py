"""학습 잡 시작/조회 + SSE 로그 스트리밍."""

from __future__ import annotations

import asyncio
import json
import time

from fastapi import APIRouter, HTTPException
from sse_starlette.sse import EventSourceResponse

import torch

from api.schemas import MemoryEstimateResponse, TrainJobInfo, TrainRequest
from api.services.trainer_service import trainer_service
from core.memory_estimator import estimate as estimate_memory
from jobs.tracker import read_events_since

router = APIRouter(prefix="/train", tags=["train"])


def _available_gb() -> float:
    if not torch.cuda.is_available():
        return 0.0
    total = torch.cuda.get_device_properties(0).total_memory / 1024 ** 3
    used = torch.cuda.memory_allocated() / 1024 ** 3
    # 약 90% 까지를 가용으로 간주 (10% 는 system / fragmentation 마진)
    return round(total * 0.95 - used, 2)


@router.post("/estimate", response_model=MemoryEstimateResponse)
def estimate_endpoint(req: TrainRequest):
    """학습 시작 전 VRAM 추정 + 위험도 라벨."""
    base = req.base_model or "torchtorchkimtorch/Llama-3.2-Korean-GGACHI-1B-Instruct-v1"
    est = estimate_memory(
        algorithm=req.algorithm,
        preset=req.preset,
        base_model=base,
        available_gb=_available_gb(),
    )
    return MemoryEstimateResponse(**est.__dict__)


@router.post("", response_model=TrainJobInfo)
async def start(req: TrainRequest):
    if trainer_service.is_busy:
        raise HTTPException(status_code=409, detail="GPU busy: another job is running")
    try:
        job_id = await trainer_service.start_job(
            algorithm=req.algorithm,
            preset=req.preset,
            output_dir=req.output_dir,
            dataset=req.dataset,
            base_model=req.base_model,
        )
    except RuntimeError as e:
        raise HTTPException(status_code=409, detail=str(e))
    return trainer_service.get(job_id)


@router.get("/jobs", response_model=list[TrainJobInfo])
def list_jobs():
    return trainer_service.list_all()


@router.get("/jobs/{job_id}", response_model=TrainJobInfo)
def get_job(job_id: str):
    job = trainer_service.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="job not found")
    return job


@router.post("/jobs/{job_id}/cancel")
def cancel_job(job_id: str):
    job = trainer_service.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="job not found")
    if job["status"] not in {"queued", "running"}:
        raise HTTPException(status_code=409, detail=f"job not cancellable (status={job['status']})")
    ok = trainer_service.cancel(job_id)
    if not ok:
        raise HTTPException(status_code=409, detail="job is not the currently running one")
    return {"id": job_id, "cancel_requested": True}


@router.get("/jobs/{job_id}/stream")
async def stream_job(job_id: str):
    """SSE 로 학습 이벤트 스트림. 잡 종료 시 자동 종료."""

    async def gen():
        offset = 0
        while True:
            job = trainer_service.get(job_id)
            if job is None:
                yield {"event": "error", "data": json.dumps({"error": "job not found"})}
                return
            evs = read_events_since(job_id, offset=offset)
            for ev in evs:
                yield {"event": ev.get("event", "log"), "data": json.dumps(ev, ensure_ascii=False)}
                offset += 1
            if job["status"] in {"succeeded", "failed", "cancelled"}:
                yield {"event": "end", "data": json.dumps({"status": job["status"]})}
                return
            await asyncio.sleep(0.5)

    return EventSourceResponse(gen())
