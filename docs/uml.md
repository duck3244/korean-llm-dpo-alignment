# UML

본 문서는 현재 코드(backend + frontend) 기준의 구조/상호작용 다이어그램이다.
모든 다이어그램은 GitHub-flavored Mermaid 로 작성되어 PyCharm / GitHub / VSCode 에서 렌더링된다.

---

## 1. 컴포넌트 다이어그램 (시스템 전체)

```mermaid
flowchart LR
  subgraph Browser["브라우저"]
    UI["React + Vite\n:5173"]
  end

  subgraph FE["frontend/src"]
    App["App.tsx\n(react-router)"]
    Train["pages/TrainPage.tsx"]
    Chat["pages/ChatPage.tsx"]
    Eval["pages/EvalPage.tsx"]
    APIlib["lib/api.ts"]
    SSE["lib/sse.ts"]
  end

  subgraph BE["backend (FastAPI :8000)"]
    Main["api/main.py\n(uvicorn entry)"]
    RTrain["routes/train.py"]
    RChat["routes/chat.py"]
    RHealth["routes/health.py"]
    REval["routes/eval.py"]
    STrainer["services/trainer_service.py\n(singleton)"]
    SInfer["services/inference_service.py\n(singleton)"]
  end

  subgraph Core["backend/core"]
    Pipeline["pipeline.run_training"]
    TF["trainer_factory.build_trainer"]
    MS["model_setup\n(base + LoRA)"]
    DL["data_loader"]
    IE["inference_engine\n(per-process)"]
    ME["memory_estimator"]
    EM["eval_metrics\n(BLEU/ROUGE)"]
    Prompts["prompts"]
    Cfg["config\n(ModelCfg/LoRACfg/HP/Algo)"]
  end

  subgraph Jobs["backend/jobs"]
    Tracker["tracker\n(state.json + events.jsonl)"]
    JobsData[("jobs_data/<id>/")]
  end

  subgraph Storage["로컬 저장소"]
    Output[("output/<run>/\nadapter_config.json\nadapter_model.safetensors\nconfig_snapshot.json")]
    Logs[("logs/app.log")]
    HFCache[("HF cache\n(datasets + base model)")]
  end

  UI --> App
  App --> Train & Chat & Eval
  Train & Chat & Eval --> APIlib
  Train & Chat --> SSE
  APIlib -. "/api 프록시" .-> Main
  SSE  -. "SSE 스트림" .-> Main

  Main --> RTrain & RChat & REval & RHealth
  RTrain --> STrainer
  RTrain --> ME
  RChat --> SInfer
  RChat --> STrainer
  REval --> SInfer
  REval --> EM
  RHealth --> TF

  STrainer --> Pipeline
  STrainer --> SInfer
  STrainer --> Tracker
  RTrain --> Tracker
  SInfer --> IE

  Pipeline --> DL & MS & TF
  IE --> MS & Prompts
  Pipeline --> Cfg
  TF --> Cfg
  MS --> Cfg

  Pipeline --> Output
  Tracker --> JobsData
  Main --> Logs
  DL --> HFCache
  MS --> HFCache
```

---

## 2. 클래스 / 모듈 다이어그램 (backend)

```mermaid
classDiagram
  class ModelConfig {
    +base_model: str
    +max_length: int
    +torch_dtype: torch.dtype
    +load_in_4bit: bool
    +bnb_4bit_quant_type: str
    +attn_implementation: str
  }
  class LoRAConfig {
    +r: int
    +lora_alpha: int
    +lora_dropout: float
    +target_modules: List~str~
    +task_type: str
  }
  class DatasetConfig {
    +hf_dataset: str
    +prompt_column / chosen_column / rejected_column
    +min_chosen_length: int
    +max_prompt_length: int
  }
  class TrainingHyperparams {
    +output_dir / num_train_epochs / lr / optim
    +gradient_accumulation_steps
    +bf16 / gradient_checkpointing
    +save_strategy / eval_strategy
  }
  class AlgorithmSpecific {
    +dpo_beta / dpo_loss_type
    +orpo_beta
    +kto_beta / kto_desirable_weight / kto_undesirable_weight
    +simpo_beta / simpo_gamma_beta_ratio
  }

  class TrainResult {
    +output_dir: str
    +algorithm: str
    +final_loss: float
    +global_step: int
    +train_samples: int
    +eval_samples: Optional~int~
    +duration_seconds: float
    +vram_peak_gb: float
  }

  class Pipeline {
    <<module: core.pipeline>>
    +run_training(...)
  }
  class TrainerFactory {
    <<module: core.trainer_factory>>
    +build_trainer(algorithm, model, tokenizer, ...)
    +supported_algorithms()
  }
  class ModelSetup {
    <<module: core.model_setup>>
    +load_tokenizer(cfg)
    +load_base_model(cfg)
    +attach_lora(model, lora_cfg)
    +load_for_training(model_cfg, lora_cfg)
    +load_for_inference(model_cfg, adapter)
    +vram_snapshot()
  }
  class DataLoader {
    <<module: core.data_loader>>
    +load_preference_dataset(cfg, algorithm)
  }
  class MemoryEstimator {
    <<module: core.memory_estimator>>
    +estimate(algorithm, preset, base_model, available_gb)
  }
  class EvalMetrics {
    <<module: core.eval_metrics>>
    +compute_corpus_bleu(...)
    +compute_rouge(...)
    +aggregate_rouge(...)
  }

  class InferenceEngine {
    -cfg: ModelConfig
    -adapter_path: str
    -model
    -tokenizer
    -_lock: threading.Lock
    +load()
    +unload()
    +generate(msg, ...) str
    +stream(msg, ...) Iterator~str~
  }

  class TrainerService {
    <<singleton: trainer_service>>
    -_current_thread
    -_current_job_id
    -_cancel_event: threading.Event
    +start_job(...)
    +cancel(job_id) bool
    +get(job_id)
    +list_all()
    +is_busy: bool
  }
  class InferenceService {
    <<singleton: inference_service>>
    -_engine: InferenceEngine
    -_adapter: str
    -_lock: threading.Lock
    +ensure(adapter) InferenceEngine
    +unload()
  }
  class JobTracker {
    <<module: jobs.tracker>>
    +create_job(...)
    +update_status(job_id, status, ...)
    +append_event(job_id, ev)
    +get_job(job_id)
    +list_jobs()
    +read_events_since(job_id, offset)
  }

  TrainerService --> Pipeline : run_training()
  TrainerService --> InferenceService : unload() before train
  TrainerService --> JobTracker : create / update / append
  InferenceService --> InferenceEngine : owns
  InferenceEngine --> ModelSetup : load_for_inference()
  Pipeline --> ModelSetup : load_for_training()
  Pipeline --> DataLoader : load_preference_dataset()
  Pipeline --> TrainerFactory : build_trainer()
  Pipeline --> TrainResult : returns
  TrainerFactory ..> AlgorithmSpecific
  TrainerFactory ..> TrainingHyperparams
  ModelSetup ..> ModelConfig
  ModelSetup ..> LoRAConfig
  DataLoader ..> DatasetConfig
```

---

## 3. API 라우트 맵 (FastAPI)

```mermaid
flowchart TB
  Root["/"] --> Docs["GET /  →  {service, docs}"]
  API["/api"]
  API --> H1["GET /health"]
  API --> H2["GET /algorithms"]
  API --> H3["GET /adapters?root=./output"]

  API --> T1["POST /train  (start)"]
  API --> T2["POST /train/estimate"]
  API --> T3["GET  /train/jobs"]
  API --> T4["GET  /train/jobs/{id}"]
  API --> T5["POST /train/jobs/{id}/cancel"]
  API --> T6["GET  /train/jobs/{id}/stream  (SSE)"]

  API --> C1["POST /chat/once"]
  API --> C2["POST /chat/stream  (SSE)"]

  API --> E1["POST /eval"]

  T1 -.busy → 409.-> Lock["_GPU_LOCK (asyncio.Lock)"]
  C1 & C2 & E1 -.busy → 409.-> Lock
```

---

## 4. 학습 잡 시퀀스 (Train: 시작 → SSE → 완료/취소)

```mermaid
sequenceDiagram
  autonumber
  participant UI as TrainPage (browser)
  participant FE as lib/api + lib/sse
  participant R  as routes/train.py
  participant TS as TrainerService
  participant IS as InferenceService
  participant TR as jobs.tracker
  participant TH as train thread
  participant P  as core.pipeline.run_training

  UI->>FE: estimateMemory() (algorithm/preset 변경 시)
  FE->>R: POST /api/train/estimate
  R-->>FE: MemoryEstimate (level: ok/caution/risky/infeasible)
  FE-->>UI: MemoryBadge 표시

  UI->>FE: startTrain()
  FE->>R: POST /api/train
  R->>TS: is_busy?
  alt busy
    R-->>FE: 409 Conflict
  else free
    R->>TS: start_job(...)
    TS->>IS: unload()  (GPU 메모리 회수)
    TS->>TR: create_job() → job_id
    TS-->>R: job_id
    R-->>FE: TrainJobInfo

    Note over TS: _GPU_LOCK.acquire()<br/>(asyncio.Lock)
    TS-)TH: Thread(target=_train).start()

    UI->>FE: streamGet(/api/train/jobs/{id}/stream)
    FE->>R: GET /api/train/jobs/{id}/stream

    loop training
      TH->>P: run_training(progress_callback, cancel_event)
      P-)TR: append_event({log, step, ...})
      R-)FE: SSE event: log
      FE-)UI: setLogs([...])
    end

    alt cancel 요청
      UI->>FE: cancelJob(id)
      FE->>R: POST /api/train/jobs/{id}/cancel
      R->>TS: cancel(id) → _cancel_event.set()
      P->>P: TrainerCallback.on_step_end → control.should_training_stop
      TH->>TR: update_status("cancelled")
    else 정상 종료
      TH->>TR: update_status("succeeded", result=TrainResult)
    end

    TH->>TH: hard_gpu_cleanup("post-train")
    TH-)TS: done.set()
    Note over TS: _GPU_LOCK.release()

    R-)FE: SSE event: end
    FE-)UI: refresh()
  end
```

---

## 5. 추론 (Chat: 어댑터 핫스왑 + 토큰 스트리밍)

```mermaid
sequenceDiagram
  autonumber
  participant UI as ChatPage
  participant FE as lib/sse
  participant R  as routes/chat.py
  participant TS as TrainerService
  participant IS as InferenceService
  participant IE as InferenceEngine
  participant M  as Hugging Face model

  UI->>FE: send(message, adapter)
  FE->>R: POST /api/chat/stream (SSE)
  R->>TS: is_busy?
  alt training in progress
    R-->>FE: 409 Conflict
  else free
    R->>IS: ensure(adapter)
    alt 다른 어댑터로 교체 / 첫 로드
      IS->>IE: new InferenceEngine(ModelConfig, adapter)
      IE->>M: load_for_inference()  (base + PEFT.from_pretrained)
      IS-->>R: engine
    else 동일 어댑터
      IS-->>R: cached engine
    end

    R->>IE: stream(message, system_prompt, ...)
    IE->>M: model.generate(streamer=TextIteratorStreamer)
    loop 토큰 단위
      M-)IE: token
      IE-)R: yield token
      R-)FE: SSE event: token {text}
      FE-)UI: aiBuf 누적 → setMsgs(...)
    end
    R-)FE: SSE event: end
  end
```

---

## 6. 데이터 파이프라인 (알고리즘 별 포맷)

```mermaid
flowchart TB
  Src["DatasetConfig.hf_dataset\n(HF name 또는 *.csv 경로)"]
  Src --> Load["data_loader._load_raw\nload_dataset(...)"]
  Load --> Split["_split (train/eval)"]
  Split --> Fmt{algorithm}

  Fmt -->|sft| F_SFT["{prompt, completion=chosen}"]
  Fmt -->|dpo / orpo / simpo / cpo| F_PREF["{prompt, chosen, rejected}"]
  Fmt -->|kto| F_KTO["chosen → label=True\nrejected → label=False\n→ {prompt, completion, label}"]

  F_SFT --> QF["_quality_filter\n• prompt 길이 < max_prompt_length*4\n• completion / chosen ≥ min_chosen_length\n• rejected 비어있지 않음\n• chosen ≠ rejected"]
  F_PREF --> QF
  F_KTO --> QF

  QF --> Out["Dataset (train, eval?)"]
  Out --> TF["trainer_factory.build_trainer"]

  TF -->|sft| SFT[SFTTrainer]
  TF -->|dpo| DPO["DPOTrainer\nref_model=None\n(LoRA disable 트릭)"]
  TF -->|kto| KTO["KTOTrainer\nref_model=None"]
  TF -->|orpo| ORPO["ORPOTrainer\n(trl.experimental.orpo)\nreference-free"]
  TF -->|simpo| SIMPO["CPOTrainer\nloss_type='simpo'\n(trl.experimental.cpo)"]
```

---

## 7. 잡 상태 머신

```mermaid
stateDiagram-v2
  [*] --> queued: create_job()
  queued --> running: update_status("running")\n→ trainer.train() 시작
  running --> succeeded: train_out 정상 반환
  running --> failed: exception (OOM 등)
  running --> cancelled: _cancel_event.set()\n→ on_step_end
  queued --> cancelled: 곧바로 cancel 요청

  succeeded --> [*]
  failed --> [*]
  cancelled --> [*]

  note right of running
    이벤트는 events.jsonl 에 append
    상태는 state.json (atomic write via .tmp + replace)
  end note
```

---

## 8. GPU 자원 직렬화

```mermaid
flowchart LR
  subgraph Lock["asyncio.Lock = _GPU_LOCK"]
    direction TB
    Acq["start_job() → acquire"]
    Rel["thread done → release"]
  end

  StartTrain["POST /train"] --> Acq
  CheckChat["POST /chat/*"] -->|is_busy → 409| Lock
  CheckEval["POST /eval"] -->|is_busy → 409| Lock
  CheckStart2["POST /train (concurrent)"] -->|is_busy → 409| Lock

  Acq --> Pre["inference_service.unload()\n+ hard_gpu_cleanup('pre-train')"]
  Pre --> Run["run_training()"]
  Run --> Post["hard_gpu_cleanup('post-train')\n+ torch.cuda.reset_peak_memory_stats()"]
  Post --> Rel
```

---

## 9. 프론트엔드 라우팅 / 상태

```mermaid
flowchart TB
  Main["main.tsx\nReact 18 createRoot\n+ BrowserRouter"]
  Main --> App
  App --> Nav["nav: 학습 · 대화 · 평가"]
  App --> Routes{Routes}
  Routes -->|/train| TP["TrainPage\n- algorithm/preset/dataset/output\n- estimate(VRAM badge)\n- job list + cancel\n- SSE log stream"]
  Routes -->|/chat| CP["ChatPage\n- adapter path 입력\n- SSE token stream\n- 메시지 누적 (aiBuf)"]
  Routes -->|/eval| EP["EvalPage\n- adapter 드롭다운 (/api/adapters)\n- BLEU/ROUGE 결과 테이블"]

  TP & CP & EP --> APIlib["lib/api.ts\nfetch /api/..."]
  TP & CP --> SSElib["lib/sse.ts\nReadableStream parser"]
  APIlib & SSElib -. proxy .-> BE["FastAPI :8000"]
```
