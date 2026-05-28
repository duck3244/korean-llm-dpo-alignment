"""정렬 후 응답 품질 회귀 검사용 BLEU/ROUGE.

DPO 의 정렬 효과 자체는 reward_accuracy / KL 로 TRL 이 자동 로깅한다.
여기서는 base vs aligned 응답을 동일 reference 와 비교해 회귀를 잡는 용도.
LogicKor 같은 본격 LLM-as-judge 평가는 별도 스크립트(scripts/eval_logickor.py)에서.
"""

from __future__ import annotations

from typing import Dict, List


def compute_sentence_bleu(prediction: str, reference: str) -> float:
    from sacrebleu import sentence_bleu
    if not prediction.strip() or not reference.strip():
        return 0.0
    return float(sentence_bleu(prediction, [reference], tokenize="intl").score)


def compute_corpus_bleu(predictions: List[str], references: List[str]) -> float:
    from sacrebleu import corpus_bleu
    if not predictions:
        return 0.0
    return float(corpus_bleu(predictions, [references], tokenize="intl").score)


def compute_rouge(prediction: str, reference: str) -> Dict[str, float]:
    from rouge_score import rouge_scorer
    if not prediction.strip() or not reference.strip():
        return {"rouge1": 0.0, "rouge2": 0.0, "rougeL": 0.0}
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=False)
    s = scorer.score(reference, prediction)
    return {
        "rouge1": float(s["rouge1"].fmeasure),
        "rouge2": float(s["rouge2"].fmeasure),
        "rougeL": float(s["rougeL"].fmeasure),
    }


def aggregate_rouge(rows: List[Dict[str, float]]) -> Dict[str, float]:
    if not rows:
        return {"rouge1": 0.0, "rouge2": 0.0, "rougeL": 0.0}
    n = len(rows)
    return {
        k: sum(r[k] for r in rows) / n for k in ("rouge1", "rouge2", "rougeL")
    }
