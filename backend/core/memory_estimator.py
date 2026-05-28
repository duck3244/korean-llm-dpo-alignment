"""학습 시작 전 VRAM 사용량 추정.

근거: 본 프로젝트에서 실측한 1B 4-bit LoRA + paged_adamw_8bit + gradient checkpointing
조합의 peak VRAM. 다른 모델 크기는 hidden_size / vocab_size 비율로 스케일.

대략적 추정이며 실제는 ±15% 변동 가능 (시퀀스 길이 분포, fragmentation 등).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

# 1B 4-bit + LoRA(r=16) + paged_adamw_8bit 기준 peak (GB). 본 프로젝트 검증 실측 + DPO/balanced OOM.
_BASE_PEAK_GB = {
    ("sft",   "ultra_light"): 2.8,
    ("sft",   "balanced"):    4.0,
    ("sft",   "quality"):     4.5,
    ("dpo",   "ultra_light"): 4.4,
    ("dpo",   "balanced"):    7.5,
    ("dpo",   "quality"):     8.2,
    ("kto",   "ultra_light"): 4.0,
    ("kto",   "balanced"):    6.5,
    ("kto",   "quality"):     7.5,
    ("orpo",  "ultra_light"): 5.0,
    ("orpo",  "balanced"):    7.5,
    ("orpo",  "quality"):     8.5,
    ("simpo", "ultra_light"): 5.0,
    ("simpo", "balanced"):    7.5,
    ("simpo", "quality"):     8.5,
}


@dataclass
class MemoryEstimate:
    estimated_peak_gb: float
    available_gb: float
    headroom_gb: float
    utilization: float  # 0~1+
    level: str          # ok | caution | risky | infeasible
    message: str


def _model_scale(base_model: str) -> float:
    """모델명에서 파라미터 규모 추정. 디폴트 1.0 (1B 가정)."""
    name = base_model.lower()
    # 명시적 패턴
    for size, scale in (
        ("70b", 16.0), ("65b", 15.0), ("34b", 8.0), ("13b", 4.5), ("8b",  3.0),
        ("7b",  3.0),  ("4b",  2.2),  ("3b",  1.9),  ("2b",  1.5), ("2.1b", 1.55),
        ("1.5b", 1.25), ("1b",  1.0),  ("500m", 0.65), ("125m", 0.4),
    ):
        if size in name:
            return scale
    return 1.0


def estimate(
    algorithm: str,
    preset: str,
    base_model: str = "torchtorchkimtorch/Llama-3.2-Korean-GGACHI-1B-Instruct-v1",
    available_gb: float = 7.5,
) -> MemoryEstimate:
    key = (algorithm.lower(), preset.lower())
    base = _BASE_PEAK_GB.get(key)
    if base is None:
        # 미등록 조합: balanced 기준으로 보수 추정
        base = _BASE_PEAK_GB.get((algorithm.lower(), "balanced"), 6.0)

    scale = _model_scale(base_model)
    est = base * scale

    headroom = available_gb - est
    util = est / available_gb if available_gb > 0 else 999.0

    if util <= 0.75:
        level = "ok"
        msg = f"여유 있음 (예상 {est:.1f} GB / 가용 {available_gb:.1f} GB)"
    elif util <= 0.95:
        level = "caution"
        msg = (f"⚠️ 빠듯함. 예상 peak {est:.1f} GB / 가용 {available_gb:.1f} GB. "
               f"활성화 메모리 변동에 따라 OOM 가능.")
    elif util <= 1.10:
        level = "risky"
        msg = (f"⚠️ OOM 위험 큼. 예상 {est:.1f} GB > 가용 {available_gb:.1f} GB. "
               f"preset을 한 단계 낮추거나 알고리즘을 변경하세요.")
    else:
        level = "infeasible"
        msg = (f"❌ 실행 불가 추정. 예상 {est:.1f} GB ≫ 가용 {available_gb:.1f} GB. "
               f"ultra_light 프리셋 또는 더 작은 모델 사용 권장.")

    return MemoryEstimate(
        estimated_peak_gb=round(est, 2),
        available_gb=round(available_gb, 2),
        headroom_gb=round(headroom, 2),
        utilization=round(util, 3),
        level=level,
        message=msg,
    )
