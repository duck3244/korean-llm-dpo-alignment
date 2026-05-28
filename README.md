# Korean LLM DPO Alignment

한국어 LLM 의 SFT 위에 DPO/ORPO/KTO/SimPO 정렬을 추가하는 학습·추론·평가 풀스택 프로젝트.
TRL v1.5+ 기반, RTX 4060 8GB 환경에 최적화.

> 개인 사용 / 단일 GPU MVP. py311_pt conda 환경 사용.

![학습 페이지 실행 화면](./demo.png)

> 학습 페이지: 알고리즘/프리셋 선택 → 실시간 VRAM 추정 배지(`ok`/`caution`/`risky`/`infeasible`) → 잡 목록 + 협조 취소.

## 주요 기능

- **정렬 알고리즘 5종**: SFT, DPO(stable, 디폴트), KTO(stable), ORPO(experimental), SimPO(experimental)
- **메모리 효율**: 4bit NF4 양자화 + LoRA, **DPO / KTO** 시 PEFT 어댑터 disable 트릭으로 ref 모델 메모리 절감 (ORPO/SimPO 는 reference-free)
- **사전 VRAM 추정**: 학습 시작 전 알고리즘×프리셋×모델 기반 peak VRAM 예측 + 4단계 위험도 라벨, OOM 위험 시 confirm
- **풀스택**: FastAPI 백엔드 + React(Vite + TS) 프론트엔드 + CLI
- **잡 트래킹**: 파일 기반 잡 상태(`jobs_data/<id>/{state.json,events.jsonl}`) + SSE 로그/토큰 스트리밍 + **협조 취소** (다음 step 직후 정상 종료)
- **GPU 직렬화**: `asyncio.Lock` + 학습 전/후 hard GPU cleanup (caching allocator reserved 영역까지 회수)
- **추론 어댑터 핫스왑**: 동일 어댑터면 캐시 재사용, 변경 시 atomic swap
- **어댑터 자동 발견**: `output/` 스캔 → 평가/추론 UI 드롭다운에 노출
- **회귀 평가**: BLEU / ROUGE
- **데이터셋**: HF dataset 또는 로컬 CSV (디폴트: `maywell/ko_Ultrafeedback_binarized_10k`)

## 아키텍처

```
┌──────────────┐    /api    ┌────────────────────┐
│  Vite :5173  │ ─proxy────►│  FastAPI :8000     │
│  React + TS  │            │  (uvicorn)         │
└──────────────┘            ├────────────────────┤
                            │ TrainerService     │  (asyncio.Lock: 1 GPU 1 job, cancel_event)
                            │ InferenceService   │  (어댑터 hot-swap, atomic ensure)
                            └────────┬───────────┘
                                     │
                            ┌────────▼───────────┐
                            │ core/pipeline.py   │  알고리즘 → trainer factory
                            │ trl SFT/DPO/KTO/   │
                            │     ORPO/SimPO     │
                            └────────────────────┘
```

자세한 클래스/시퀀스 다이어그램은 [`docs/uml.md`](./docs/uml.md), 설계 노트는 [`docs/architecture.md`](./docs/architecture.md).

## 디렉토리

```
korean-llm-dpo-alignment/
├── backend/
│   ├── core/              # 학습/추론 로직 (config, data, model, trainer, pipeline, memory_estimator)
│   ├── api/               # FastAPI 라우터 + 서비스 (train/chat/eval/health)
│   ├── jobs/              # 파일 기반 잡 트래커
│   ├── scripts/           # debug/verify 보조 스크립트
│   ├── main.py            # CLI 진입점
│   └── requirements.txt
├── frontend/              # Vite + React + TypeScript (Train/Chat/Eval 페이지)
├── docs/
│   ├── architecture.md    # 설계 노트
│   └── uml.md             # Mermaid 다이어그램 모음
├── demo.png
└── README.md
```

## 빠른 시작

### 환경

```bash
conda activate py311_pt
```

py311_pt 에는 torch / transformers / accelerate / bitsandbytes / trl(1.5.1) / peft / datasets / sacrebleu / rouge-score 가 이미 설치되어 있다.

### 백엔드

```bash
cd backend
uvicorn api.main:app --reload --port 8000
# API docs → http://localhost:8000/docs
```

### 프론트엔드

```bash
cd frontend
npm install
npm run dev
# UI → http://localhost:5173
```

### CLI 사용 예

```bash
cd backend

# 지원 알고리즘 목록
python main.py list-algorithms

# DPO 학습 (CLI 디폴트 preset=balanced)
python main.py train --algorithm dpo --preset balanced --output ./output/dpo-1

# ORPO 학습 (단일 단계, ref 모델 없음)
python main.py train --algorithm orpo --preset balanced --output ./output/orpo-1

# 학습된 어댑터로 대화
python main.py chat --adapter ./output/dpo-1

# CSV 회귀 평가
python main.py eval --adapter ./output/dpo-1 --dataset ./data/test.csv
```

## API 표면

| 라우트 | 메서드 | 비고 |
|---|---|---|
| `/api/health`, `/api/algorithms`, `/api/adapters` | GET | 시스템 정보 / 알고리즘 / 어댑터 목록 |
| `/api/train`, `/api/train/estimate` | POST | 잡 시작 / VRAM 사전 추정 |
| `/api/train/jobs`, `/api/train/jobs/{id}` | GET | 잡 목록 / 단일 상태 |
| `/api/train/jobs/{id}/cancel` | POST | 협조 취소 |
| `/api/train/jobs/{id}/stream` | GET (SSE) | 학습 로그 스트림 |
| `/api/chat/once`, `/api/chat/stream` | POST(/SSE) | 단발 / 토큰 스트리밍 |
| `/api/eval` | POST | CSV(question,answer) → BLEU/ROUGE |

학습 중에는 chat/eval 이 `409 Conflict` 로 거절됨 (`trainer_service.is_busy` 가드).

## VRAM 운용 메모

- 4060 8GB 가용 ~7.6GB (`total * 0.95 - allocated`). UI 디폴트 프리셋은 안전한 `ultra_light`, CLI 디폴트는 `balanced`.
- `balanced` 는 정책 + ref(DPO/KTO 어댑터 트릭) 기준으로 ~7.5GB 추정 → caution/risky 라벨 가능. UI 의 메모리 배지로 사전 확인 권장.
- OOM 발생 시 `--preset ultra_light` 또는 알고리즘을 `orpo` / `simpo` 로 변경 (ref 모델 없음 → 메모리 절감).
- 동시 학습 1건만 가능 (`TrainerService` 가 `asyncio.Lock` 으로 직렬화).
- 학습 중에는 추론/평가 API 가 409 로 거절됨.
- 잡 종료 직후 `_hard_gpu_cleanup` 으로 caching allocator reserved 메모리까지 회수 → 연속 잡 OOM 회피.

## 참고

- 자세한 학습 파라미터는 `backend/core/config.py` 의 `PRESETS` 참고
- VRAM 추정 테이블(실측 peak)은 `backend/core/memory_estimator.py`
- TRL v1.5 ORPO/SimPO 는 `trl.experimental` 네임스페이스에 있음 (`TRL_EXPERIMENTAL_SILENCE=1` 로 경고 침묵)
- 한국어 정렬 평가는 LogicKor (한국어 MT-Bench) 권장 — 별도 스크립트로 추가 예정 (`scripts/eval_logickor.py`)
