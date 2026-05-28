"""학습된 어댑터를 로드해 한국어 응답을 생성. 토큰 스트리밍 지원."""

from __future__ import annotations

import logging
import threading
from typing import Iterator, Optional

import torch
from transformers import TextIteratorStreamer

from core.config import ModelConfig
from core.model_setup import load_for_inference
from core.prompts import build_chat_messages

logger = logging.getLogger(__name__)


class InferenceEngine:
    def __init__(self, model_cfg: ModelConfig, adapter_path: Optional[str] = None):
        self.cfg = model_cfg
        self.adapter_path = adapter_path
        self.model = None
        self.tokenizer = None
        self._lock = threading.Lock()  # 동시 호출 직렬화

    def load(self) -> None:
        with self._lock:
            if self.model is not None:
                return
            self.model, self.tokenizer = load_for_inference(self.cfg, self.adapter_path)
            logger.info("inference engine loaded (adapter=%s)", self.adapter_path or "base")

    def unload(self) -> None:
        """GPU 메모리 회수. 학습 시작 전 호출하여 OOM 회피."""
        import gc
        with self._lock:
            self.model = None
            self.tokenizer = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
        logger.info("inference engine unloaded")

    def generate(
        self,
        user_message: str,
        system_prompt: Optional[str] = None,
        max_new_tokens: int = 512,
        temperature: float = 0.7,
        top_p: float = 0.9,
        repetition_penalty: float = 1.1,
    ) -> str:
        with self._lock:
            self._ensure_loaded()
            inputs = self._encode(user_message, system_prompt)
            with torch.inference_mode():
                out = self.model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=temperature > 0,
                    temperature=max(temperature, 1e-5),
                    top_p=top_p,
                    repetition_penalty=repetition_penalty,
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                )
            gen = out[0, inputs["input_ids"].shape[1]:]
            return self.tokenizer.decode(gen, skip_special_tokens=True).strip()

    def stream(
        self,
        user_message: str,
        system_prompt: Optional[str] = None,
        max_new_tokens: int = 512,
        temperature: float = 0.7,
        top_p: float = 0.9,
        repetition_penalty: float = 1.1,
    ) -> Iterator[str]:
        with self._lock:
            self._ensure_loaded()
            inputs = self._encode(user_message, system_prompt)
            streamer = TextIteratorStreamer(
                self.tokenizer, skip_prompt=True, skip_special_tokens=True
            )
            kwargs = dict(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=temperature > 0,
                temperature=max(temperature, 1e-5),
                top_p=top_p,
                repetition_penalty=repetition_penalty,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
                streamer=streamer,
            )
            thread = threading.Thread(target=self.model.generate, kwargs=kwargs)
            thread.start()
            for token in streamer:
                yield token
            thread.join()

    def _ensure_loaded(self):
        if self.model is None:
            raise RuntimeError("InferenceEngine not loaded. Call load() first.")

    def _encode(self, user_message: str, system_prompt: Optional[str]):
        msgs = build_chat_messages(user_message, system_prompt)
        prompt = self.tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True
        )
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        return inputs
