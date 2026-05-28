"""두 잡 연속 시작 시 GPU 메모리 누수 회피 검증.

시나리오:
  chat once → train1 start → cancel → GPU 정리 확인 → train2 start → cancel
  → 잔여 메모리 누수 없음을 확인.
"""
from __future__ import annotations

import time

import requests

API = "http://127.0.0.1:8000/api"


def gpu_used_mb():
    import subprocess
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        check=True, capture_output=True, text=True)
    return int(out.stdout.strip())


def step(label, ok, detail=""):
    print(("✅ " if ok else "❌ ") + label + (f" — {detail}" if detail else ""))


def wait_running(job_id, timeout=60):
    for _ in range(timeout):
        s = requests.get(f"{API}/train/jobs/{job_id}").json()
        if s["status"] == "running":
            return s
        if s["status"] in ("failed", "cancelled"):
            return s
        time.sleep(1)
    return s


def wait_terminal(job_id, timeout=120):
    for _ in range(timeout):
        s = requests.get(f"{API}/train/jobs/{job_id}").json()
        if s["status"] in ("succeeded", "failed", "cancelled"):
            return s
        time.sleep(1)
    return s


def main():
    print(f"=== baseline GPU: {gpu_used_mb()} MiB ===\n")

    # 1) chat one
    print("--- 1) chat once → inference engine 로드 ---")
    r = requests.post(f"{API}/chat/once", json={
        "message": "안녕", "adapter": "./output/dpo-1epoch-ggachi",
        "max_new_tokens": 10, "temperature": 0.0,
    }, timeout=120)
    r.raise_for_status()
    g1 = gpu_used_mb()
    step("inference 로드 후 GPU 점유", g1 > 1000, f"{g1} MiB")

    # 2) train1 시작 (DPO ultra_light)
    print("\n--- 2) train1 시작 (DPO ultra_light) ---")
    out_dir = f"./output/oom-test1-{int(time.time())}"
    r = requests.post(f"{API}/train", json={
        "algorithm": "dpo", "preset": "ultra_light", "output_dir": out_dir,
    }, timeout=30)
    r.raise_for_status()
    job1 = r.json()["id"]
    print(f"   job1={job1}")
    # 잠깐 기다려서 사전 unload 확인
    time.sleep(2)
    g_after_unload = gpu_used_mb()
    step("학습 시작 직후 inference unload 동작", g_after_unload < g1,
         f"{g1} MiB → {g_after_unload} MiB")

    s = wait_running(job1)
    step("train1 running 전이", s["status"] == "running", f"status={s['status']}")
    time.sleep(8)  # 첫 step 진입 대기
    g_train1 = gpu_used_mb()
    print(f"   train1 학습 중 GPU: {g_train1} MiB")

    # 3) cancel train1
    print("\n--- 3) train1 cancel ---")
    r = requests.post(f"{API}/train/jobs/{job1}/cancel", timeout=10)
    step("cancel 응답", r.ok, f"{r.status_code}")
    final1 = wait_terminal(job1)
    step("train1 cancelled", final1["status"] == "cancelled",
         f"status={final1['status']}")
    time.sleep(3)  # post-train cleanup이 일어날 시간
    g_after_train1 = gpu_used_mb()
    # 학습 끝나면 GPU가 baseline 가까이 떨어져야
    step("train1 종료 후 GPU 메모리 회수",
         g_after_train1 < g_train1 - 2000,  # train중 대비 최소 2GB 감소
         f"{g_train1} MiB → {g_after_train1} MiB")

    # 4) train2 시작 — 같은 조건. 이전 잔여 메모리가 없으면 OOM 안 나야
    print("\n--- 4) train2 시작 — train1 잔여 없으면 OOM 안 나야 함 ---")
    out_dir2 = f"./output/oom-test2-{int(time.time())}"
    r = requests.post(f"{API}/train", json={
        "algorithm": "dpo", "preset": "ultra_light", "output_dir": out_dir2,
    }, timeout=30)
    r.raise_for_status()
    job2 = r.json()["id"]
    print(f"   job2={job2}")
    s2 = wait_running(job2)
    step("train2 running 전이", s2["status"] == "running", f"status={s2['status']}")
    time.sleep(12)  # 첫 step 잘 통과하는지 보려고 더 기다림
    s2b = requests.get(f"{API}/train/jobs/{job2}").json()
    step("train2 첫 step 통과 (OOM 없음)",
         s2b["status"] == "running",
         f"status={s2b['status']} err={(s2b.get('error') or '')[:80]!r}")
    g_train2 = gpu_used_mb()
    print(f"   train2 학습 중 GPU: {g_train2} MiB")

    # 5) train2 cancel
    print("\n--- 5) train2 cancel ---")
    requests.post(f"{API}/train/jobs/{job2}/cancel", timeout=10)
    final2 = wait_terminal(job2)
    step("train2 cancelled", final2["status"] == "cancelled",
         f"status={final2['status']}")
    time.sleep(3)
    g_end = gpu_used_mb()
    step("최종 GPU 메모리 회수", g_end < g_train2 - 2000,
         f"{g_train2} MiB → {g_end} MiB")

    print(f"\n=== 최종 GPU: {g_end} MiB (baseline 대비 +{g_end - 758} MiB) ===")


if __name__ == "__main__":
    main()
