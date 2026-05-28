"""파일 기반 학습 잡 상태 트래커.

전체 상태를 jobs/<job_id>/{state.json, events.jsonl} 에 저장한다.
SQLite 의존성을 피하고 단일 머신 + 단일 사용자 MVP 에 충분한 단순 트래커.
"""

from __future__ import annotations

import json
import os
import threading
import time
import uuid
from pathlib import Path
from typing import Dict, List, Optional

_LOCK = threading.Lock()


def _jobs_root() -> Path:
    root = Path(os.environ.get("JOBS_ROOT", Path(__file__).resolve().parent.parent / "jobs_data"))
    root.mkdir(parents=True, exist_ok=True)
    return root


def create_job(algorithm: str, preset: str, dataset: str, output_dir: str) -> str:
    job_id = uuid.uuid4().hex[:12]
    job_dir = _jobs_root() / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    state = {
        "id": job_id,
        "status": "queued",
        "algorithm": algorithm,
        "preset": preset,
        "dataset": dataset,
        "output_dir": output_dir,
        "created_at": time.time(),
        "started_at": None,
        "finished_at": None,
        "error": None,
        "result": None,
    }
    _write_state(job_id, state)
    return job_id


def update_status(job_id: str, status: str, **fields) -> None:
    with _LOCK:
        s = _read_state(job_id)
        s["status"] = status
        s.update(fields)
        if status == "running" and not s.get("started_at"):
            s["started_at"] = time.time()
        if status in {"succeeded", "failed", "cancelled"} and not s.get("finished_at"):
            s["finished_at"] = time.time()
        _write_state(job_id, s)


def append_event(job_id: str, event: Dict) -> None:
    path = _jobs_root() / job_id / "events.jsonl"
    event = {"ts": time.time(), **event}
    with _LOCK:
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(event, ensure_ascii=False) + "\n")


def get_job(job_id: str) -> Optional[Dict]:
    try:
        return _read_state(job_id)
    except FileNotFoundError:
        return None


def list_jobs() -> List[Dict]:
    out = []
    for d in sorted(_jobs_root().iterdir(), reverse=True):
        if (d / "state.json").exists():
            out.append(_read_state(d.name))
    return out


def read_events_since(job_id: str, offset: int = 0) -> List[Dict]:
    path = _jobs_root() / job_id / "events.jsonl"
    if not path.exists():
        return []
    events = []
    with path.open(encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i < offset:
                continue
            line = line.strip()
            if line:
                events.append(json.loads(line))
    return events


def _read_state(job_id: str) -> Dict:
    path = _jobs_root() / job_id / "state.json"
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def _write_state(job_id: str, state: Dict) -> None:
    path = _jobs_root() / job_id / "state.json"
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)
    tmp.replace(path)
