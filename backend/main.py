"""CLI 진입점.

사용:
    python main.py train --algorithm dpo --preset balanced --output ./output/dpo-run-1
    python main.py train --algorithm orpo --dataset maywell/ko_Ultrafeedback_binarized_10k
    python main.py chat --adapter ./output/dpo-run-1
    python main.py eval --adapter ./output/dpo-run-1 --dataset ./data/test.csv
    python main.py list-algorithms
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from core.config import ModelConfig, env_setup
from core.inference_engine import InferenceEngine
from core.pipeline import run_training
from core.trainer_factory import supported_algorithms

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)


def cmd_train(args) -> int:
    overrides_ds = {"hf_dataset": args.dataset} if args.dataset else None
    overrides_model = {"base_model": args.base_model} if args.base_model else None

    print(f"=== training: algorithm={args.algorithm} preset={args.preset} ===")
    result = run_training(
        algorithm=args.algorithm,
        output_dir=args.output,
        preset=args.preset,
        dataset_overrides=overrides_ds,
        model_overrides=overrides_model,
        progress_callback=lambda ev: print(json.dumps(ev, ensure_ascii=False)),
    )
    print("=== done ===")
    print(json.dumps(result.__dict__, ensure_ascii=False, indent=2))
    return 0


def cmd_chat(args) -> int:
    env_setup()
    eng = InferenceEngine(ModelConfig(), adapter_path=args.adapter)
    eng.load()
    print("Loaded. 'exit' 또는 Ctrl-C 로 종료.")
    while True:
        try:
            user = input("\n사용자> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not user or user.lower() in {"exit", "quit"}:
            break
        print("어시스턴트> ", end="", flush=True)
        for tok in eng.stream(user, max_new_tokens=args.max_new_tokens, temperature=args.temperature):
            print(tok, end="", flush=True)
        print()
    return 0


def cmd_eval(args) -> int:
    """간단 회귀 평가: CSV(question,answer) → 응답 생성 → BLEU/ROUGE."""
    import csv
    from core.eval_metrics import (
        aggregate_rouge, compute_corpus_bleu, compute_rouge,
    )

    env_setup()
    eng = InferenceEngine(ModelConfig(), adapter_path=args.adapter)
    eng.load()

    preds, refs, rouges = [], [], []
    with open(args.dataset, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for i, row in enumerate(rows, 1):
        q, ref = row["question"], row["answer"]
        pred = eng.generate(q, max_new_tokens=args.max_new_tokens, temperature=0.0)
        preds.append(pred); refs.append(ref); rouges.append(compute_rouge(pred, ref))
        print(f"[{i}/{len(rows)}] BLEU/ROUGE batched at end")

    bleu = compute_corpus_bleu(preds, refs)
    rouge = aggregate_rouge(rouges)
    out = {"bleu": bleu, **rouge, "n": len(preds)}
    print(json.dumps(out, ensure_ascii=False, indent=2))
    if args.output:
        Path(args.output).write_text(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


def cmd_list(args) -> int:
    for name, desc in supported_algorithms().items():
        print(f"  {name:10s} {desc}")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(prog="korean-llm-dpo-alignment")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_tr = sub.add_parser("train", help="정렬 학습")
    p_tr.add_argument("--algorithm", choices=["sft", "dpo", "kto", "orpo", "simpo"], default="dpo")
    p_tr.add_argument("--preset", choices=["ultra_light", "balanced", "quality"], default="balanced")
    p_tr.add_argument("--output", default="./output/run")
    p_tr.add_argument("--dataset", default=None, help="HF dataset name 또는 CSV 경로")
    p_tr.add_argument("--base-model", default=None)
    p_tr.set_defaults(func=cmd_train)

    p_ch = sub.add_parser("chat", help="학습된 어댑터로 대화")
    p_ch.add_argument("--adapter", required=True)
    p_ch.add_argument("--max-new-tokens", type=int, default=512)
    p_ch.add_argument("--temperature", type=float, default=0.7)
    p_ch.set_defaults(func=cmd_chat)

    p_ev = sub.add_parser("eval", help="BLEU/ROUGE 회귀 평가")
    p_ev.add_argument("--adapter", required=True)
    p_ev.add_argument("--dataset", required=True, help="CSV with question,answer")
    p_ev.add_argument("--max-new-tokens", type=int, default=256)
    p_ev.add_argument("--output", default=None)
    p_ev.set_defaults(func=cmd_eval)

    p_ls = sub.add_parser("list-algorithms", help="지원 알고리즘 목록")
    p_ls.set_defaults(func=cmd_list)

    args = p.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
