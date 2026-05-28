"""ORPO 비교 학습 실행. ultra_light + max_length=384 (8GB OOM 회피)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.config import env_setup
from core.pipeline import run_training


def main():
    env_setup()
    result = run_training(
        algorithm="orpo",
        output_dir="./output/orpo-1epoch-ggachi",
        preset="ultra_light",
        hp_overrides={
            "max_length": 384,
            "learning_rate": 8e-6,
            "warmup_ratio": 0.1,
        },
        algo_overrides={"orpo_beta": 0.05},
        progress_callback=lambda ev: print(json.dumps(ev, ensure_ascii=False)),
    )
    print("=== done ===")
    print(json.dumps(result.__dict__, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
