"""채팅 추론 (단발 응답 + SSE 토큰 스트리밍)."""

from __future__ import annotations

import asyncio
import json

from fastapi import APIRouter, HTTPException
from sse_starlette.sse import EventSourceResponse

from api.schemas import ChatRequest
from api.services.inference_service import inference_service
from api.services.trainer_service import trainer_service

router = APIRouter(prefix="/chat", tags=["chat"])


def _guard_gpu():
    if trainer_service.is_busy:
        raise HTTPException(
            status_code=409,
            detail="GPU busy: training in progress. Cancel or wait.",
        )


@router.post("/once")
def chat_once(req: ChatRequest):
    _guard_gpu()
    eng = inference_service.ensure(req.adapter)
    text = eng.generate(
        req.message,
        system_prompt=req.system_prompt,
        max_new_tokens=req.max_new_tokens,
        temperature=req.temperature,
        top_p=req.top_p,
    )
    return {"text": text}


@router.post("/stream")
async def chat_stream(req: ChatRequest):
    _guard_gpu()
    eng = inference_service.ensure(req.adapter)

    async def gen():
        loop = asyncio.get_event_loop()
        # 동기 generator 를 비동기로 펌프
        it = eng.stream(
            req.message,
            system_prompt=req.system_prompt,
            max_new_tokens=req.max_new_tokens,
            temperature=req.temperature,
            top_p=req.top_p,
        )
        sentinel = object()

        def _next():
            try:
                return next(it)
            except StopIteration:
                return sentinel

        while True:
            tok = await loop.run_in_executor(None, _next)
            if tok is sentinel:
                break
            yield {"event": "token", "data": json.dumps({"text": tok}, ensure_ascii=False)}
        yield {"event": "end", "data": "{}"}

    return EventSourceResponse(gen())
