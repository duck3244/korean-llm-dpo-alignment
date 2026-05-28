"""알고리즘 → TRL 트레이너 팩토리.

stable:        SFT, DPO, KTO
experimental:  ORPO (trl.experimental.orpo), SimPO/CPO (trl.experimental.cpo)

ref_model 처리:
- DPO + PEFT 모델 → ref_model=None 으로 두면 TRL 이 어댑터 disable 트릭 사용 (메모리 절약)
"""

from __future__ import annotations

import logging
from dataclasses import asdict
from typing import Optional

from datasets import Dataset
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from core.config import AlgorithmSpecific, TrainingHyperparams

logger = logging.getLogger(__name__)


def _common_kwargs(hp: TrainingHyperparams, output_dir: str) -> dict:
    return {
        "output_dir": output_dir,
        "num_train_epochs": hp.num_train_epochs,
        "per_device_train_batch_size": hp.per_device_train_batch_size,
        "per_device_eval_batch_size": hp.per_device_eval_batch_size,
        "gradient_accumulation_steps": hp.gradient_accumulation_steps,
        "learning_rate": hp.learning_rate,
        "lr_scheduler_type": hp.lr_scheduler_type,
        "warmup_ratio": hp.warmup_ratio,
        "weight_decay": hp.weight_decay,
        "max_grad_norm": hp.max_grad_norm,
        "optim": hp.optim,
        "bf16": hp.bf16,
        "fp16": hp.fp16,
        "gradient_checkpointing": hp.gradient_checkpointing,
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "logging_steps": hp.logging_steps,
        "save_strategy": hp.save_strategy,
        "save_total_limit": hp.save_total_limit,
        "eval_strategy": hp.eval_strategy,
        "seed": hp.seed,
        "report_to": hp.report_to,
        "remove_unused_columns": hp.remove_unused_columns,
        "dataloader_pin_memory": hp.dataloader_pin_memory,
        "dataloader_num_workers": hp.dataloader_num_workers,
    }


def build_trainer(
    algorithm: str,
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    train_dataset: Dataset,
    eval_dataset: Optional[Dataset],
    hp: TrainingHyperparams,
    algo: AlgorithmSpecific,
    output_dir: str,
):
    algorithm = algorithm.lower()
    common = _common_kwargs(hp, output_dir)

    if algorithm == "sft":
        from trl import SFTConfig, SFTTrainer
        cfg = SFTConfig(max_length=hp.max_length, **common)
        return SFTTrainer(
            model=model,
            args=cfg,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            processing_class=tokenizer,
        )

    if algorithm == "dpo":
        from trl import DPOConfig, DPOTrainer
        cfg = DPOConfig(
            beta=algo.dpo_beta,
            loss_type=algo.dpo_loss_type,
            max_length=hp.max_length,
            **common,
        )
        return DPOTrainer(
            model=model,
            ref_model=None,  # PEFT 어댑터 disable 트릭 사용
            args=cfg,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            processing_class=tokenizer,
        )

    if algorithm == "kto":
        from trl import KTOConfig, KTOTrainer
        cfg = KTOConfig(
            beta=algo.kto_beta,
            desirable_weight=algo.kto_desirable_weight,
            undesirable_weight=algo.kto_undesirable_weight,
            max_length=hp.max_length,
            **common,
        )
        return KTOTrainer(
            model=model,
            ref_model=None,
            args=cfg,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            processing_class=tokenizer,
        )

    if algorithm == "orpo":
        from trl.experimental.orpo import ORPOConfig, ORPOTrainer
        cfg = ORPOConfig(
            beta=algo.orpo_beta,
            max_length=hp.max_length,
            **common,
        )
        return ORPOTrainer(
            model=model,
            args=cfg,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            processing_class=tokenizer,
        )

    if algorithm == "simpo":
        # SimPO = CPOTrainer + loss_type="simpo"
        from trl.experimental.cpo import CPOConfig, CPOTrainer
        cfg = CPOConfig(
            loss_type="simpo",
            beta=algo.simpo_beta,
            simpo_gamma=algo.simpo_gamma_beta_ratio * algo.simpo_beta,
            max_length=hp.max_length,
            **common,
        )
        return CPOTrainer(
            model=model,
            args=cfg,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            processing_class=tokenizer,
        )

    raise ValueError(f"unknown algorithm: {algorithm}. choose from sft/dpo/kto/orpo/simpo")


def supported_algorithms() -> dict:
    return {
        "sft": "stable - Supervised Fine-tuning (warm-up용)",
        "dpo": "stable - Direct Preference Optimization (디폴트)",
        "kto": "stable - Kahneman-Tversky Optimization (binary feedback)",
        "orpo": "experimental - Odds Ratio PO (reference-free, SFT+정렬 통합)",
        "simpo": "experimental - Simple PO (reference-free, length-normalized)",
    }
