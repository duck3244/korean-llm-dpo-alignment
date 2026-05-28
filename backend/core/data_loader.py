"""선호도 데이터셋 로더.

지원 포맷:
- HF dataset(prompt/chosen/rejected)  → DPO/ORPO/SimPO/CPO
- KTO 형식(prompt/completion/label)   → 위 데이터에서 자동 변환
- 로컬 CSV(prompt,chosen,rejected) 폴백
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional, Tuple

from datasets import Dataset, DatasetDict, load_dataset

from core.config import DatasetConfig

logger = logging.getLogger(__name__)


def load_preference_dataset(
    cfg: DatasetConfig, algorithm: str
) -> Tuple[Dataset, Optional[Dataset]]:
    """알고리즘 종류에 맞는 형식으로 데이터셋을 반환한다.

    - DPO/ORPO/SimPO/CPO: (prompt, chosen, rejected)
    - KTO: (prompt, completion, label[bool])
    - SFT: (prompt, completion)  — chosen 만 사용
    """
    raw = _load_raw(cfg)
    train_raw, eval_raw = _split(raw, cfg)

    train = _format_for(train_raw, algorithm, cfg)
    eval_ds = _format_for(eval_raw, algorithm, cfg) if eval_raw is not None else None

    train = _quality_filter(train, algorithm, cfg)
    if eval_ds is not None:
        eval_ds = _quality_filter(eval_ds, algorithm, cfg)

    logger.info(
        "dataset ready: algorithm=%s train=%d eval=%s",
        algorithm,
        len(train),
        len(eval_ds) if eval_ds is not None else "none",
    )
    return train, eval_ds


def _load_raw(cfg: DatasetConfig):
    if Path(cfg.hf_dataset).exists() and cfg.hf_dataset.endswith(".csv"):
        ds = load_dataset("csv", data_files=cfg.hf_dataset)
        return ds
    return load_dataset(cfg.hf_dataset)


def _split(ds, cfg: DatasetConfig) -> Tuple[Dataset, Optional[Dataset]]:
    if isinstance(ds, DatasetDict):
        train = ds[cfg.split_train]
        if cfg.split_eval and cfg.split_eval in ds:
            return train, ds[cfg.split_eval]
        if cfg.eval_ratio_if_no_split > 0:
            split = train.train_test_split(test_size=cfg.eval_ratio_if_no_split, seed=42)
            return split["train"], split["test"]
        return train, None
    # Dataset 직접
    if cfg.eval_ratio_if_no_split > 0:
        split = ds.train_test_split(test_size=cfg.eval_ratio_if_no_split, seed=42)
        return split["train"], split["test"]
    return ds, None


def _format_for(ds: Dataset, algorithm: str, cfg: DatasetConfig) -> Dataset:
    p, c, r = cfg.prompt_column, cfg.chosen_column, cfg.rejected_column

    def to_text(v):
        # 일부 데이터셋은 chat-message 리스트 형태 → 마지막 turn 의 content 사용
        if isinstance(v, list):
            for turn in reversed(v):
                if isinstance(turn, dict) and "content" in turn:
                    return turn["content"]
            return ""
        return v or ""

    if algorithm in {"dpo", "orpo", "simpo", "cpo"}:
        def _row(ex):
            return {
                "prompt": to_text(ex[p]),
                "chosen": to_text(ex[c]),
                "rejected": to_text(ex[r]),
            }
        return ds.map(_row, remove_columns=ds.column_names)

    if algorithm == "kto":
        # chosen → label=True, rejected → label=False 로 펼치기
        def _expand(batch):
            prompts, completions, labels = [], [], []
            for prompt, chosen, rejected in zip(batch[p], batch[c], batch[r]):
                pt = to_text(prompt)
                prompts.append(pt); completions.append(to_text(chosen)); labels.append(True)
                prompts.append(pt); completions.append(to_text(rejected)); labels.append(False)
            return {"prompt": prompts, "completion": completions, "label": labels}
        return ds.map(_expand, batched=True, remove_columns=ds.column_names)

    if algorithm == "sft":
        def _row(ex):
            return {"prompt": to_text(ex[p]), "completion": to_text(ex[c])}
        return ds.map(_row, remove_columns=ds.column_names)

    raise ValueError(f"unknown algorithm: {algorithm}")


def _quality_filter(ds: Dataset, algorithm: str, cfg: DatasetConfig) -> Dataset:
    def ok(ex):
        if "prompt" in ex and len(ex["prompt"]) > cfg.max_prompt_length * 4:  # 대략적 char 컷
            return False
        if algorithm in {"dpo", "orpo", "simpo", "cpo"}:
            if len((ex.get("chosen") or "").strip()) < cfg.min_chosen_length:
                return False
            if not (ex.get("rejected") or "").strip():
                return False
            if ex["chosen"].strip() == ex["rejected"].strip():
                return False
        if algorithm == "sft" and len((ex.get("completion") or "").strip()) < cfg.min_chosen_length:
            return False
        return True

    n_before = len(ds)
    ds = ds.filter(ok)
    logger.info("quality filter: %d -> %d", n_before, len(ds))
    return ds
