"""FastAPI 엔트리포인트.

실행:
    cd backend
    uvicorn api.main:app --reload --port 8000
"""

from __future__ import annotations

import logging
import warnings
from logging.handlers import RotatingFileHandler
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from core.config import env_setup

env_setup()  # CUDA / 토크나이저 / TRL_EXPERIMENTAL_SILENCE 1회만
warnings.filterwarnings("ignore", category=UserWarning, module="trl.generation")

from api.routes import chat as chat_router  # noqa: E402
from api.routes import eval as eval_router  # noqa: E402
from api.routes import health as health_router  # noqa: E402
from api.routes import train as train_router  # noqa: E402


def _configure_logging():
    fmt = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
    logs = Path(__file__).resolve().parent.parent / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    for h in list(root.handlers):
        root.removeHandler(h)
    ch = logging.StreamHandler(); ch.setFormatter(logging.Formatter(fmt))
    fh = RotatingFileHandler(logs / "app.log", maxBytes=10 * 1024 * 1024, backupCount=5, encoding="utf-8")
    fh.setFormatter(logging.Formatter(fmt))
    root.addHandler(ch); root.addHandler(fh)


_configure_logging()

app = FastAPI(title="korean-llm-dpo-alignment", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health_router.router, prefix="/api")
app.include_router(train_router.router, prefix="/api")
app.include_router(chat_router.router, prefix="/api")
app.include_router(eval_router.router, prefix="/api")


@app.get("/")
def root():
    return {"service": "korean-llm-dpo-alignment", "docs": "/docs"}
