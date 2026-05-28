"""CLI 와 API 가 공유하는 학습/추론 파이프라인 진입점."""

from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import asdict, dataclass
from typing import Any, Callable, Dict, Optional

from core.config import (
    AlgorithmSpecific,
    DatasetConfig,
    LoRAConfig,
    ModelConfig,
    TrainingHyperparams,
    apply_preset,
    env_setup,
)
from core.data_loader import load_preference_dataset
from core.model_setup import load_for_training, vram_snapshot
from core.trainer_factory import build_trainer

logger = logging.getLogger(__name__)


@dataclass
class TrainResult:
    output_dir: str
    algorithm: str
    final_loss: float
    global_step: int
    train_samples: int
    eval_samples: Optional[int]
    duration_seconds: float
    vram_peak_gb: float


def run_training(
    algorithm: str,
    output_dir: str,
    preset: str = "balanced",
    model_overrides: Optional[Dict[str, Any]] = None,
    lora_overrides: Optional[Dict[str, Any]] = None,
    dataset_overrides: Optional[Dict[str, Any]] = None,
    hp_overrides: Optional[Dict[str, Any]] = None,
    algo_overrides: Optional[Dict[str, Any]] = None,
    progress_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
    cancel_event: Optional[Any] = None,
) -> TrainResult:
    env_setup()
    os.makedirs(output_dir, exist_ok=True)

    model_cfg = _merge(ModelConfig(), model_overrides)
    lora_cfg = _merge(LoRAConfig(), lora_overrides)
    ds_cfg = _merge(DatasetConfig(), dataset_overrides)
    hp = apply_preset(TrainingHyperparams(output_dir=output_dir), preset)
    hp = _merge(hp, hp_overrides)
    algo = _merge(AlgorithmSpecific(), algo_overrides)

    snapshot_path = os.path.join(output_dir, "config_snapshot.json")
    with open(snapshot_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "algorithm": algorithm,
                "preset": preset,
                "model": asdict(model_cfg, dict_factory=_safe_dict_factory),
                "lora": asdict(lora_cfg),
                "dataset": asdict(ds_cfg),
                "training": asdict(hp),
                "algo_specific": asdict(algo),
            },
            f, ensure_ascii=False, indent=2,
        )

    logger.info("loading dataset for algorithm=%s ...", algorithm)
    train_ds, eval_ds = load_preference_dataset(ds_cfg, algorithm)

    logger.info("loading model + LoRA adapter ...")
    model, tokenizer = load_for_training(model_cfg, lora_cfg)

    if progress_callback:
        progress_callback({"event": "model_loaded", "vram": vram_snapshot()})

    logger.info("building trainer ...")
    trainer = build_trainer(
        algorithm=algorithm,
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        hp=hp,
        algo=algo,
        output_dir=output_dir,
    )

    from transformers import TrainerCallback

    if progress_callback:
        class _Cb(TrainerCallback):
            def on_log(self, args, state, control, logs=None, **kw):
                if logs:
                    progress_callback({"event": "log", "step": state.global_step, "logs": logs})
        trainer.add_callback(_Cb())

    if cancel_event is not None:
        class _Cancel(TrainerCallback):
            def on_step_end(self, args, state, control, **kw):
                if cancel_event.is_set():
                    logger.info("cancel requested → stop training at step %d", state.global_step)
                    control.should_training_stop = True
        trainer.add_callback(_Cancel())

    logger.info("starting training ...")
    t0 = time.time()
    train_out = trainer.train()
    dt = time.time() - t0

    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)

    import gc

    import torch
    peak = torch.cuda.max_memory_allocated() / 1024 ** 3 if torch.cuda.is_available() else 0.0

    result = TrainResult(
        output_dir=output_dir,
        algorithm=algorithm,
        final_loss=float(train_out.training_loss),
        global_step=int(train_out.global_step),
        train_samples=len(train_ds),
        eval_samples=len(eval_ds) if eval_ds is not None else None,
        duration_seconds=dt,
        vram_peak_gb=peak,
    )

    # 학습 산출물 회수
    # 핵심: HF Trainer + Accelerator + PEFT가 model 텐서들을 강하게 참조하므로
    # 단순 del로는 caching allocator의 reserved 메모리가 풀리지 않는다.
    # model을 CPU 로 옮겨 GPU 텐서를 즉시 분리시킨 뒤 trainer/model 순서로 del.
    try:
        trainer.accelerator.free_memory()
    except Exception:
        pass
    try:
        # 4bit bnb 가중치는 cpu()로 이동 불가 → 가능한 부분만 이동
        if hasattr(model, "base_model"):
            for p in model.parameters():
                if p.device.type == "cuda":
                    p.data = p.data.cpu()
    except Exception:
        pass
    del trainer
    del model
    del tokenizer
    del train_ds
    if eval_ds is not None:
        del eval_ds
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    return result


def _merge(base, overrides: Optional[Dict[str, Any]]):
    from dataclasses import replace
    if not overrides:
        return base
    valid = {k: v for k, v in overrides.items() if hasattr(base, k)}
    return replace(base, **valid)


def _safe_dict_factory(items):
    out = {}
    for k, v in items:
        try:
            json.dumps(v)
            out[k] = v
        except TypeError:
            out[k] = str(v)
    return out
