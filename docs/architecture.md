# Architecture

> 본 문서는 코드 기준 high-level 설계 노트다. 클래스/시퀀스 다이어그램은 [uml.md](./uml.md) 참고.

## 알고리즘 선택 결정 트리

```
선호도 쌍 데이터 (prompt, chosen, rejected) 있음?
├── 예
│   ├── 메모리 빠듯 + 빠른 실험 → ORPO (ref 없음, SFT 흡수)
│   ├── 품질 중심 + 안정성    → DPO (디폴트, stable)
│   └── DPO 보다 +6.4pt 추구  → SimPO (experimental, length-norm)
└── 아니오 (thumbs up/down)
    └── KTO
```

`core/trainer_factory.py::supported_algorithms()` 가 UI/CLI 가 보는 단일 진실의 원천(SSOT).

## ref 모델 처리 (DPO / KTO)

PEFT 환경에서 TRL 이 지원하는 3가지 방식:

1. **모델 2개 인스턴스 로드** — VRAM 2배. 비추.
2. **`ref_model=None` + LoRA disable 트릭** — 학습 중 어댑터를 disable 한 상태가 자동으로 ref 로 사용됨. **본 프로젝트 디폴트**.
3. **어댑터 2개 + `set_adapter` 스왑** — 어댑터 크기만큼만 오버헤드.

`core/trainer_factory.py::build_trainer` 에서 **DPO 와 KTO 모두** `ref_model=None` 으로 호출.
ORPO / SimPO 는 reference-free 알고리즘이라 애초에 ref 모델이 없다.

## 잡 격리 / GPU 자원 직렬화

| 단계 | 격리 | 비고 |
|---|---|---|
| **현재 MVP (코드 기준)** | `asyncio.Lock` (`_GPU_LOCK`) + 백그라운드 스레드 | `TrainerService` 가 잡 시작 전 `inference_service.unload()` + `_hard_gpu_cleanup()` 호출. 학습 중에는 chat/eval 이 409 반환 |
| Phase 2 | subprocess worker | `python -m jobs.train_worker <job_id>` — CUDA allocator 격리, OOM 이 API 까지 죽이지 않음 |
| Phase 3 | 별도 머신 / 큐 | 다중 사용자/다중 잡 시 |

**현재 MVP 의 OOM 방어** (`api/services/trainer_service.py`):

- 학습 시작 직전: 추론 엔진 unload → `gc.collect()` → `torch.cuda.empty_cache()` → `synchronize()` → `ipc_collect()`
- 학습 종료 직후 (`finally` 블록): 동일한 cleanup + `torch.cuda.reset_peak_memory_stats()`
- 파이프라인 내부 (`core/pipeline.py`): 4-bit bnb 가중치는 cpu() 이동 불가이므로 CUDA 텐서만 골라 CPU 로 옮긴 뒤 `del trainer`/`del model` (caching allocator 가 reserved 메모리를 release 하도록 강제)

**협조 취소 (cooperative cancel)**:
- `routes/train.py` `POST /train/jobs/{id}/cancel` → `TrainerService._cancel_event.set()`
- `core/pipeline.run_training` 이 등록한 `_Cancel` 콜백 (`on_step_end`) 이 `control.should_training_stop = True` 설정
- 다음 step 직후 정상 종료 → 어댑터는 save 됨, 잡 상태는 `cancelled`

## 잡 상태 트래킹 (파일 기반)

`jobs/tracker.py` — SQLite 의존성 회피, 단일 머신/단일 사용자 MVP 에 충분.

```
jobs_data/<job_id>/
├── state.json     # 잡 메타 (status / algorithm / preset / created_at / result / error)
└── events.jsonl   # 학습 진행 이벤트 (started, log{step, logs}, succeeded, ...)
```

- 상태 쓰기는 `tmp + replace` 로 원자적 갱신
- `read_events_since(job_id, offset)` 로 증분 읽기 → SSE 폴링 (0.5초 간격) 으로 프론트에 푸시
- `JOBS_ROOT` 환경변수로 위치 오버라이드 가능

## 메모리 추정 (사전 OOM 방어)

`core/memory_estimator.py` — 1B 4-bit + LoRA(r=16) + paged_adamw_8bit 기준 실측 peak 테이블을 모델 크기 비율로 스케일.

- 학습 시작 전 프론트가 `POST /api/train/estimate` 호출, 응답의 `level` 에 따라:
  - `ok` (≤75%) → 초록 배지
  - `caution` (≤95%) → 노랑
  - `risky` (≤110%) → 주황, `start()` 시 confirm 다이얼로그
  - `infeasible` (>110%) → 빨강, confirm 다이얼로그
- 가용 VRAM 은 `total * 0.95 - allocated` 로 계산 (system / fragmentation 5% 마진)

## 추론 서비스 (어댑터 핫스왑)

`api/services/inference_service.py` — 단일 `InferenceEngine` 인스턴스 + 어댑터 키로 캐싱.

- `ensure(adapter)`: 어댑터가 동일하면 캐시 반환, 다르면 새 엔진 생성 후 atomic 교체 (실패해도 기존 상태 유지)
- `unload()`: 학습 시작 전 호출되어 GPU 메모리 회수
- `InferenceEngine.stream()` 은 `TextIteratorStreamer` + 별도 thread 로 토큰 단위 yield → `routes/chat.py` 가 비동기 펌프 후 SSE 로 전달

## 데이터 흐름

```
HF dataset name  /  로컬 CSV 경로 (.csv 확장자 자동 감지)
   │
   ▼  data_loader._load_raw → _split (train/eval, eval 없으면 5% split)
   │
   ▼  data_loader._format_for(algorithm)
algorithm 별 포맷 변환
   ├── dpo/orpo/simpo/cpo : (prompt, chosen, rejected)
   ├── kto               : chosen→True / rejected→False 로 펼침 (행 2배)
   └── sft               : (prompt, completion = chosen)
   │     ※ chosen/rejected 가 chat-message 리스트면 마지막 turn 의 content 사용
   │
   ▼  data_loader._quality_filter
filtered Dataset
   ├── prompt 길이 ≤ max_prompt_length * 4 (문자 기준 대략적 컷)
   ├── chosen / completion 길이 ≥ min_chosen_length
   ├── rejected 비어있지 않음
   └── chosen.strip() ≠ rejected.strip()
   │
   ▼  core.model_setup.load_for_training
정책 모델 = 4bit NF4 base + LoRA(r=16, q/k/v/o + gate/up/down)
prepare_model_for_kbit_training + use_cache=False
   │
   ▼  trainer_factory.build_trainer
TRL trainer (SFT / DPO / KTO / ORPO / SimPO=CPO+loss_type)
   │
   ▼  trainer.train()  (+ TrainerCallback: progress + cancel)
output_dir/
   ├── adapter_config.json, adapter_model.safetensors  (LoRA 가중치만 ~수십 MB)
   └── config_snapshot.json  (실행 시점 config 전체 — 재현성)
```

## API 표면 (FastAPI)

| 라우트 | 메서드 | 용도 |
|---|---|---|
| `/api/health` | GET | CUDA / VRAM 가용량 |
| `/api/algorithms` | GET | `supported_algorithms()` 반환 (UI 드롭다운) |
| `/api/adapters?root=./output` | GET | 학습된 LoRA 어댑터 목록 (adapter_config.json 스캔) |
| `/api/train` | POST | 잡 시작 (busy → 409) |
| `/api/train/estimate` | POST | VRAM 추정 |
| `/api/train/jobs` | GET | 잡 목록 |
| `/api/train/jobs/{id}` | GET | 단일 잡 상태 |
| `/api/train/jobs/{id}/cancel` | POST | 협조 취소 요청 |
| `/api/train/jobs/{id}/stream` | GET (SSE) | 로그 스트림 — `end` 이벤트로 자동 종료 |
| `/api/chat/once` | POST | 단발 응답 |
| `/api/chat/stream` | POST (SSE) | 토큰 단위 스트림 |
| `/api/eval` | POST | CSV(question,answer) → BLEU/ROUGE |

학습 중에는 chat/eval 이 모두 409 (`trainer_service.is_busy` 가드).

## 평가 전략

| 단계 | 지표 | 도구 |
|---|---|---|
| 학습 중 (자동) | `rewards/chosen`, `rewards/rejected`, `reward_accuracy`, `kl` | TRL 자동 logging (SSE 로 프론트 전달) |
| 회귀 검사 | corpus BLEU, ROUGE-1/2/L | `core/eval_metrics.py` + `/api/eval` + `EvalPage` |
| 본격 정렬 평가 (TODO) | LogicKor 6개 카테고리, MT-Bench-Korean | `scripts/eval_logickor.py` (예정) |

BLEU/ROUGE 는 정렬 효과 자체보다 **기존 능력이 무너지지 않았는지** 확인용 회귀 지표.
정렬의 본 효과는 학습 중 `reward_accuracy` / KL 로 본다.
