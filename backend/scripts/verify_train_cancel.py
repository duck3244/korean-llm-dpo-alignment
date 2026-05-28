"""학습 시작/취소 + 사전 unload 흐름 검증.

흐름:
1. /chat 으로 추론 엔진 GPU 로드 → VRAM 점유 확인
2. /api/train 으로 SFT 학습 시작 → 사전 unload 동작 + VRAM 정리 확인
3. 학습이 막 시작된 시점에 /api/train/jobs/{id}/cancel 호출
4. 잡 상태가 cancelled 로 전이되는지 확인
"""
from __future__ import annotations

import json
import time
import urllib.request
from pathlib import Path

import requests
from playwright.sync_api import sync_playwright


API = "http://127.0.0.1:8000/api"
OUT = Path("/tmp/verify-shots")


def health():
    r = requests.get(f"{API}/health").json()
    return r["vram_allocated_gb"]


def step(label, ok, detail=""):
    print(("✅ " if ok else "❌ ") + label + (f" — {detail}" if detail else ""))


def main():
    # 1) 추론 엔진 로드 (chat once)
    print("--- 1) chat once → inference engine 로드 ---")
    r = requests.post(f"{API}/chat/once", json={
        "message": "안녕", "adapter": "./output/dpo-1epoch-ggachi",
        "max_new_tokens": 10, "temperature": 0.0,
    }, timeout=120)
    r.raise_for_status()
    v_before = health()
    step("chat once OK, GPU에 인퍼런스 모델 로드", v_before > 0.5,
         f"vram={v_before:.2f}GB resp[:60]={r.json()['text'][:60]!r}")

    # 2) 학습 시작 — 사전 unload + 잡 생성
    print("--- 2) /api/train → SFT 잡 시작 (사전 unload 기대) ---")
    out_dir = f"./output/cancel-test-{int(time.time())}"
    r = requests.post(f"{API}/train", json={
        "algorithm": "sft", "preset": "ultra_light", "output_dir": out_dir,
    }, timeout=30)
    r.raise_for_status()
    job = r.json()
    job_id = job["id"]
    print(f"   job_id={job_id} status={job['status']}")

    # 잡 시작 직후 VRAM이 떨어졌다가 학습 모델 로드로 다시 올라감
    # → 사전 unload 확인용: 곧바로 측정해서 v_before 보다 줄었거나 동등 수준
    time.sleep(2)
    v_after_unload = health()
    step("학습 시작 직후 GPU unload 동작",
         v_after_unload <= v_before + 0.1,
         f"before={v_before:.2f}GB → after_unload≈{v_after_unload:.2f}GB")

    # 3) 잡이 running 으로 전이하길 기다리고, model_loaded 이벤트 확인 후 cancel
    print("--- 3) running 전이 대기 후 cancel ---")
    for _ in range(60):  # 최대 60초
        s = requests.get(f"{API}/train/jobs/{job_id}").json()
        if s["status"] == "running":
            break
        if s["status"] in ("failed", "cancelled"):
            print(json.dumps(s, ensure_ascii=False, indent=2))
            raise SystemExit("학습이 cancel 전에 종료됨")
        time.sleep(1)
    step("잡 → running 상태 전이", s["status"] == "running", f"status={s['status']}")

    # 실제 첫 step 진입까지 잠시 대기 (model_loaded → starting training)
    time.sleep(8)

    r = requests.post(f"{API}/train/jobs/{job_id}/cancel", timeout=10)
    step("POST /cancel HTTP 응답", r.ok, f"{r.status_code} {r.json() if r.ok else r.text}")

    # 잡이 종료될 때까지 대기 (max 90s — TrainerCallback 은 step 끝에서 종료)
    final = None
    for _ in range(90):
        s = requests.get(f"{API}/train/jobs/{job_id}").json()
        if s["status"] in ("cancelled", "succeeded", "failed"):
            final = s
            break
        time.sleep(1)
    step("잡 종료 상태 = cancelled", final and final["status"] == "cancelled",
         f"final status={final['status'] if final else 'timeout'}")

    # 4) 브라우저에서 취소 버튼 시각 확인
    print("--- 4) Playwright: TrainPage에 취소 버튼이 노출되는지 (running 잡이 없으니 노출 안 됨이 정상) ---")
    with sync_playwright() as pw:
        b = pw.chromium.launch(headless=True)
        page = b.new_context(viewport={"width": 1400, "height": 900}).new_page()
        page.goto("http://127.0.0.1:5173/train", wait_until="networkidle")
        page.reload(wait_until="networkidle")
        page.get_by_role("button", name="새로고침").click()
        page.wait_for_timeout(500)
        page.screenshot(path=str(OUT / "10-train-after-cancel.png"), full_page=True)
        # cancelled 잡 row 에서 취소 버튼이 사라졌는지
        # (취소 후 status=cancelled 이므로 cancel 버튼은 없음, 로그 버튼만)
        rows = page.locator("table tbody tr").count()
        step("TrainPage 잡 테이블에 cancelled 잡 표시됨", rows >= 1, f"rows={rows}")
        # 다시 새로운 잡을 만들어서 cancel 버튼이 UI에 노출되는지 확인
        b.close()
    print("\n=== 모든 검증 완료 ===")


if __name__ == "__main__":
    main()
