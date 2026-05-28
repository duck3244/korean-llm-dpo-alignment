"""백그라운드 학습 잡 실행 + 상태 트래킹.

MVP 단순화: 단일 머신, 단일 GPU 가정. asyncio.Lock 으로 동시 학습 1건 제한.
프로세스 분리는 후속 단계(잡 worker)에서 추가. 지금은 백그라운드 스레드.
"""

from __future__ import annotations

import asyncio
import gc
import logging
import threading
import traceback
from dataclasses import asdict
from typing import Optional

import torch

from api.services.inference_service import inference_service
from core.pipeline import run_training
from jobs.tracker import (
    append_event, create_job, get_job, list_jobs, update_status,
)


def _hard_gpu_cleanup(label: str = "") -> None:
    """이전 trainer/model이 보유 중일 수 있는 GPU 메모리를 적극 회수.

    PyTorch caching allocator는 텐서가 GC된 뒤에도 reserved memory를 풀에 보관한다.
    학습 시작 전후로 강제 cleanup 해야 다음 잡이 OOM되지 않는다.
    """
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        torch.cuda.ipc_collect()
    logger.info(
        "gpu cleanup [%s]: allocated=%.2fGB reserved=%.2fGB",
        label,
        torch.cuda.memory_allocated() / 1024 ** 3 if torch.cuda.is_available() else 0,
        torch.cuda.memory_reserved() / 1024 ** 3 if torch.cuda.is_available() else 0,
    )

logger = logging.getLogger(__name__)

_GPU_LOCK = asyncio.Lock()


class TrainerService:
    """싱글톤. 학습 잡 1건만 동시 실행."""

    def __init__(self):
        self._current_thread: Optional[threading.Thread] = None
        self._current_job_id: Optional[str] = None
        self._cancel_event: Optional[threading.Event] = None

    async def start_job(
        self,
        algorithm: str,
        preset: str,
        output_dir: str,
        dataset: Optional[str],
        base_model: Optional[str],
    ) -> str:
        if _GPU_LOCK.locked():
            raise RuntimeError("another training job is already running")

        # 학습 시작 전 추론 엔진 unload + 이전 잡 잔여 메모리(caching allocator)까지 정리
        try:
            inference_service.unload()
        except Exception:
            logger.exception("inference unload failed (continuing)")
        _hard_gpu_cleanup("pre-train")

        job_id = create_job(
            algorithm=algorithm,
            preset=preset,
            dataset=dataset or "(default)",
            output_dir=output_dir,
        )
        # GPU lock 은 잡 종료 시까지 보유 → 별도 태스크에서 잡고 스레드 종료를 await
        asyncio.create_task(self._run_locked(
            job_id, algorithm, preset, output_dir, dataset, base_model,
        ))
        return job_id

    async def _run_locked(
        self, job_id, algorithm, preset, output_dir, dataset, base_model
    ):
        async with _GPU_LOCK:
            done = threading.Event()
            cancel_event = threading.Event()
            self._cancel_event = cancel_event

            def _train():
                try:
                    update_status(job_id, "running")
                    append_event(job_id, {"event": "started"})
                    overrides_ds = {"hf_dataset": dataset} if dataset else None
                    overrides_model = {"base_model": base_model} if base_model else None
                    res = run_training(
                        algorithm=algorithm,
                        output_dir=output_dir,
                        preset=preset,
                        dataset_overrides=overrides_ds,
                        model_overrides=overrides_model,
                        progress_callback=lambda ev: append_event(job_id, ev),
                        cancel_event=cancel_event,
                    )
                    if cancel_event.is_set():
                        update_status(job_id, "cancelled", result=asdict(res))
                        append_event(job_id, {"event": "cancelled", "result": asdict(res)})
                    else:
                        update_status(job_id, "succeeded", result=asdict(res))
                        append_event(job_id, {"event": "succeeded", "result": asdict(res)})
                except Exception as e:
                    logger.exception("training failed")
                    err = f"{type(e).__name__}: {e}\n{traceback.format_exc()}"
                    status = "cancelled" if cancel_event.is_set() else "failed"
                    update_status(job_id, status, error=err)
                    append_event(job_id, {"event": status, "error": str(e)})
                finally:
                    # trainer / model / optimizer 가 보유한 GPU 메모리 회수
                    _hard_gpu_cleanup("post-train")
                    done.set()

            t = threading.Thread(target=_train, name=f"train-{job_id}", daemon=True)
            self._current_thread = t
            self._current_job_id = job_id
            t.start()
            # 스레드 종료까지 비동기 대기
            await asyncio.get_event_loop().run_in_executor(None, done.wait)
            self._current_thread = None
            self._current_job_id = None
            self._cancel_event = None

    def cancel(self, job_id: str) -> bool:
        """현재 실행 중인 잡 ID 가 일치하면 cancel flag set → 다음 step에서 종료."""
        if self._current_job_id != job_id or self._cancel_event is None:
            return False
        self._cancel_event.set()
        logger.info("cancel requested for job=%s", job_id)
        return True

    def get(self, job_id: str):
        return get_job(job_id)

    def list_all(self):
        return list_jobs()

    @property
    def is_busy(self) -> bool:
        return _GPU_LOCK.locked()

    @property
    def current_job_id(self) -> Optional[str]:
        return self._current_job_id


trainer_service = TrainerService()
