"""추론 엔진 싱글톤 + 어댑터 핫스왑."""

from __future__ import annotations

import logging
import threading
from typing import Optional

from core.config import ModelConfig
from core.inference_engine import InferenceEngine

logger = logging.getLogger(__name__)


class InferenceService:
    """단일 엔진. 어댑터 경로가 바뀌면 재로드."""

    def __init__(self):
        self._engine: Optional[InferenceEngine] = None
        self._adapter: Optional[str] = None
        self._lock = threading.Lock()

    def ensure(self, adapter: Optional[str]):
        with self._lock:
            if self._engine is not None and self._adapter == adapter:
                return self._engine
            # load() 가 실패해도 기존 엔진/어댑터 상태가 깨지지 않도록 atomic 갱신
            new_engine = InferenceEngine(ModelConfig(), adapter_path=adapter)
            new_engine.load()
            self._engine = new_engine
            self._adapter = adapter
            logger.info("inference engine swapped → adapter=%s", adapter or "base")
            return self._engine

    def unload(self) -> None:
        """추론 엔진과 GPU 메모리 회수. 학습 시작 전에 호출."""
        with self._lock:
            eng = self._engine
            self._engine = None
            self._adapter = None
        if eng is not None:
            eng.unload()


inference_service = InferenceService()
