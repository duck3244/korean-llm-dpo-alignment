"""BLEU/ROUGE 회귀 평가 API."""

from __future__ import annotations

import csv
from pathlib import Path

from fastapi import APIRouter, HTTPException

from api.schemas import EvalRequest, EvalResult
from api.services.inference_service import inference_service
from api.services.trainer_service import trainer_service
from core.eval_metrics import aggregate_rouge, compute_corpus_bleu, compute_rouge

router = APIRouter(prefix="/eval", tags=["eval"])


@router.post("", response_model=EvalResult)
def run_eval(req: EvalRequest):
    if trainer_service.is_busy:
        raise HTTPException(status_code=409, detail="GPU busy")

    ds_path = Path(req.dataset_path)
    if not ds_path.exists():
        raise HTTPException(status_code=404, detail=f"dataset not found: {ds_path}")

    eng = inference_service.ensure(req.adapter)

    preds, refs, rouges = [], [], []
    with ds_path.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        q = row.get("question") or row.get("prompt") or ""
        ref = row.get("answer") or row.get("chosen") or ""
        pred = eng.generate(q, max_new_tokens=req.max_new_tokens, temperature=0.0)
        preds.append(pred); refs.append(ref); rouges.append(compute_rouge(pred, ref))

    bleu = compute_corpus_bleu(preds, refs)
    rouge = aggregate_rouge(rouges)
    return EvalResult(bleu=bleu, **rouge, n=len(preds))
