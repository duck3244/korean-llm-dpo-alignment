"""알고리즘별 학습 설정.

- TRL v1.5+ 의 SFTConfig/DPOConfig/KTOConfig 와 experimental ORPOConfig/CPOConfig 를 래핑.
- RTX 4060 8GB(가용 ~7.6GB) 환경에 맞춘 프리셋.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import List, Literal, Optional

import torch


Algorithm = Literal["sft", "dpo", "orpo", "kto", "simpo"]


@dataclass
class ModelConfig:
    base_model: str = "torchtorchkimtorch/Llama-3.2-Korean-GGACHI-1B-Instruct-v1"
    max_length: int = 1024
    torch_dtype: torch.dtype = torch.bfloat16
    load_in_4bit: bool = True
    bnb_4bit_quant_type: str = "nf4"
    bnb_4bit_use_double_quant: bool = True
    trust_remote_code: bool = True
    attn_implementation: str = "sdpa"  # flash-attn 미설치 환경 호환


@dataclass
class LoRAConfig:
    r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    target_modules: List[str] = field(
        default_factory=lambda: [
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ]
    )
    bias: str = "none"
    task_type: str = "CAUSAL_LM"


@dataclass
class DatasetConfig:
    # PoC 디폴트: 10k 경량판으로 빠르게 시작
    hf_dataset: str = "maywell/ko_Ultrafeedback_binarized_10k"
    split_train: str = "train"
    split_eval: Optional[str] = "test"  # 없으면 train_test_split
    # 컬럼명 (HF 데이터셋 표준; KTO 는 별도 변환)
    prompt_column: str = "prompt"
    chosen_column: str = "chosen"
    rejected_column: str = "rejected"
    # 품질 필터
    min_chosen_length: int = 5
    max_prompt_length: int = 512
    eval_ratio_if_no_split: float = 0.05


@dataclass
class TrainingHyperparams:
    """모든 정렬 알고리즘이 공유하는 학습 하이퍼파라미터."""

    output_dir: str = "./output"
    num_train_epochs: int = 1
    per_device_train_batch_size: int = 1
    per_device_eval_batch_size: int = 1
    gradient_accumulation_steps: int = 8
    learning_rate: float = 5e-5
    lr_scheduler_type: str = "cosine"
    warmup_ratio: float = 0.1
    weight_decay: float = 0.0
    max_grad_norm: float = 1.0
    optim: str = "paged_adamw_8bit"  # 4060 8GB 권장

    # 정밀도
    bf16: bool = True
    fp16: bool = False
    gradient_checkpointing: bool = True

    # 로깅 / 저장
    logging_steps: int = 5
    save_strategy: str = "epoch"
    save_total_limit: int = 2
    eval_strategy: str = "epoch"

    # 시퀀스
    max_length: int = 1024
    max_prompt_length: int = 512

    # 기타
    seed: int = 42
    report_to: str = "none"
    remove_unused_columns: bool = False
    dataloader_pin_memory: bool = False
    dataloader_num_workers: int = 0


@dataclass
class AlgorithmSpecific:
    """알고리즘별 고유 파라미터 (TRL 트레이너 config 에 그대로 전달)."""

    # DPO
    dpo_beta: float = 0.1
    dpo_loss_type: str = "sigmoid"  # "sigmoid" | "ipo" | "hinge" | "kto_pair"

    # ORPO (reference-free, SFT 단계 흡수)
    orpo_beta: float = 0.1

    # KTO (단일 응답 + binary label)
    kto_desirable_weight: float = 1.0
    kto_undesirable_weight: float = 1.0
    kto_beta: float = 0.1

    # SimPO (CPOTrainer + loss_type="simpo")
    simpo_beta: float = 2.0
    simpo_gamma_beta_ratio: float = 0.5


# 4060 8GB 기준 프리셋
PRESETS = {
    "ultra_light": {
        "per_device_train_batch_size": 1,
        "gradient_accumulation_steps": 16,
        "max_length": 512,
        "max_prompt_length": 256,
        "num_train_epochs": 1,
        "learning_rate": 5e-5,
        "logging_steps": 20,
        "eval_strategy": "no",
        "save_strategy": "epoch",
        "save_total_limit": 1,
    },
    "balanced": {
        "per_device_train_batch_size": 1,
        "gradient_accumulation_steps": 8,
        "max_length": 1024,
        "max_prompt_length": 512,
        "num_train_epochs": 1,
        "learning_rate": 5e-5,
        "logging_steps": 10,
        "eval_strategy": "epoch",
        "save_strategy": "epoch",
        "save_total_limit": 2,
    },
    "quality": {
        "per_device_train_batch_size": 1,
        "gradient_accumulation_steps": 16,
        "max_length": 1024,
        "max_prompt_length": 512,
        "num_train_epochs": 3,
        "learning_rate": 3e-5,
        "warmup_ratio": 0.1,
        "logging_steps": 5,
        "eval_strategy": "epoch",
        "save_strategy": "epoch",
        "save_total_limit": 3,
    },
}


def env_setup() -> None:
    """프로세스 진입 시 1회 호출. CUDA caching allocator 와 토크나이저 병렬화 제어."""
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    os.environ.setdefault(
        "PYTORCH_CUDA_ALLOC_CONF",
        "max_split_size_mb:512,expandable_segments:True",
    )
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    # trl.experimental 의 ORPO/CPO/SimPO 사용 시 경고 침묵
    os.environ.setdefault("TRL_EXPERIMENTAL_SILENCE", "1")


def apply_preset(base: TrainingHyperparams, preset: str) -> TrainingHyperparams:
    if preset not in PRESETS:
        raise ValueError(f"unknown preset: {preset}. choose from {list(PRESETS)}")
    overrides = PRESETS[preset]
    return _replace_dataclass(base, overrides)


def _replace_dataclass(obj, overrides: dict):
    from dataclasses import replace
    valid = {k: v for k, v in overrides.items() if hasattr(obj, k)}
    return replace(obj, **valid)
