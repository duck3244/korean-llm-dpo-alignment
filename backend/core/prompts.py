"""채팅 프롬프트 포맷팅."""

from __future__ import annotations

from typing import Optional


DEFAULT_SYSTEM_PROMPT = (
    "당신은 한국어로 정확하고 친절하게 답변하는 AI 어시스턴트입니다. "
    "안전하고 도움이 되며 솔직한 응답을 제공하세요."
)


def build_chat_messages(
    user_message: str,
    system_prompt: Optional[str] = None,
    history: Optional[list] = None,
) -> list:
    """OpenAI/HF chat-completion 호환 messages 리스트."""
    msgs = []
    if system_prompt:
        msgs.append({"role": "system", "content": system_prompt})
    elif system_prompt is None:
        msgs.append({"role": "system", "content": DEFAULT_SYSTEM_PROMPT})
    if history:
        msgs.extend(history)
    msgs.append({"role": "user", "content": user_message})
    return msgs
