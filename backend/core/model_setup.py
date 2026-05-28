"""모델 / 토크나이저 / LoRA 어댑터 로딩.

DPO 시 정책-레퍼런스 모델을 두 번 로드하지 않도록 PEFT 어댑터 unload 트릭 사용:
- DPOTrainer 에 ref_model=None 을 넘기면 학습 중 LoRA 어댑터를 disable 한 상태를
  레퍼런스로 사용한다 (TRL 공식 권장 패턴, 4060 8GB 메모리 절약).
"""

from __future__ import annotations

import logging
from typing import Tuple

import torch
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)

from core.config import LoRAConfig, ModelConfig

logger = logging.getLogger(__name__)


def load_tokenizer(cfg: ModelConfig) -> PreTrainedTokenizerBase:
    tok = AutoTokenizer.from_pretrained(
        cfg.base_model,
        trust_remote_code=cfg.trust_remote_code,
        padding_side="left",  # DPO/ORPO 는 left padding 권장
        use_fast=True,
    )
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
        tok.pad_token_id = tok.eos_token_id
    return tok


def load_base_model(cfg: ModelConfig) -> PreTrainedModel:
    quant = None
    if cfg.load_in_4bit:
        quant = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=cfg.bnb_4bit_quant_type,
            bnb_4bit_compute_dtype=cfg.torch_dtype,
            bnb_4bit_use_double_quant=cfg.bnb_4bit_use_double_quant,
        )

    model = AutoModelForCausalLM.from_pretrained(
        cfg.base_model,
        quantization_config=quant,
        torch_dtype=cfg.torch_dtype,
        device_map="auto",
        trust_remote_code=cfg.trust_remote_code,
        attn_implementation=cfg.attn_implementation,
        low_cpu_mem_usage=True,
    )
    model.config.use_cache = False  # gradient checkpointing 호환
    if cfg.load_in_4bit:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    return model


def attach_lora(model: PreTrainedModel, cfg: LoRAConfig) -> PreTrainedModel:
    peft_cfg = LoraConfig(
        r=cfg.r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        target_modules=cfg.target_modules,
        bias=cfg.bias,
        task_type=cfg.task_type,
    )
    model = get_peft_model(model, peft_cfg)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in model.parameters())
    logger.info(
        "LoRA attached: trainable=%.2fM total=%.2fM (%.2f%%)",
        n_train / 1e6, n_total / 1e6, 100.0 * n_train / n_total,
    )
    return model


def load_for_training(
    model_cfg: ModelConfig, lora_cfg: LoRAConfig
) -> Tuple[PreTrainedModel, PreTrainedTokenizerBase]:
    tok = load_tokenizer(model_cfg)
    base = load_base_model(model_cfg)
    model = attach_lora(base, lora_cfg)
    return model, tok


def load_for_inference(
    model_cfg: ModelConfig, adapter_path: str
) -> Tuple[PreTrainedModel, PreTrainedTokenizerBase]:
    tok = load_tokenizer(model_cfg)
    base = load_base_model(model_cfg)
    if adapter_path:
        model = PeftModel.from_pretrained(base, adapter_path)
        model.eval()
    else:
        model = base.eval()
    return model, tok


def vram_snapshot() -> dict:
    if not torch.cuda.is_available():
        return {"available": False}
    return {
        "available": True,
        "allocated_gb": torch.cuda.memory_allocated() / 1024 ** 3,
        "reserved_gb": torch.cuda.memory_reserved() / 1024 ** 3,
        "total_gb": torch.cuda.get_device_properties(0).total_memory / 1024 ** 3,
    }
