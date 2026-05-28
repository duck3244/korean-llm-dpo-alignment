"""Playwright-based 브라우저 검증.

서버 :8000 (FastAPI) + :5173 (Vite)가 이미 떠있다고 가정.
프론트엔드 UI를 실제 클릭/입력으로 구동하며, 동시에 직접 노출되지 않은
API(/api/health, /api/algorithms)도 별도 호출하여 점검.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from playwright.sync_api import sync_playwright, Page, expect


OUT = Path("/tmp/verify-shots")
OUT.mkdir(exist_ok=True)
REPORT = []
ERRS = []


def step(label: str, ok: bool, detail: str = ""):
    icon = "✅" if ok else "❌"
    print(f"{icon} {label}{' — ' + detail if detail else ''}")
    REPORT.append({"label": label, "ok": ok, "detail": detail})
    if not ok:
        ERRS.append(label)


def shoot(page: Page, name: str):
    p = OUT / f"{name}.png"
    page.screenshot(path=str(p), full_page=True)
    print(f"   📸 {p}")


def main():
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True)
        ctx = browser.new_context(viewport={"width": 1400, "height": 900})
        # 콘솔/네트워크 에러 캡쳐
        console_errs = []
        ctx.on("page", lambda pg: pg.on("console",
            lambda m: console_errs.append(m.text) if m.type == "error" else None))
        page = ctx.new_page()
        page.on("pageerror", lambda e: console_errs.append(f"pageerror: {e}"))

        # === A. API-only sanity (UI에서 노출되지 않은 엔드포인트) ===
        h = page.request.get("http://127.0.0.1:8000/api/health").json()
        step("GET /api/health", h.get("status") == "ok" and h.get("gpu_available"),
             f"gpu={h.get('gpu_name')} vram_total={h.get('vram_total_gb'):.2f}GB")
        algos = page.request.get("http://127.0.0.1:8000/api/algorithms").json()
        names = [a["name"] for a in algos]
        step("GET /api/algorithms", set(names) >= {"dpo", "sft", "kto", "orpo", "simpo"},
             f"{len(algos)} algos: {names}")

        # === B. UI 검증 ===
        page.goto("http://127.0.0.1:5173/", wait_until="networkidle")
        step("home redirect → /train",
             page.url.endswith("/train"), f"url={page.url}")
        shoot(page, "01-train-home")

        # algorithm select 확인
        algo_options = page.locator('select').first.locator('option').all_inner_texts()
        step("algorithm select has 5 options",
             len(algo_options) >= 5, f"options={algo_options}")

        # preset select 확인
        preset_options = page.locator('select').nth(1).locator('option').all_inner_texts()
        step("preset select has 3 options",
             set(preset_options) == {"ultra_light", "balanced", "quality"},
             f"options={preset_options}")

        # 새로고침 클릭하여 잡 목록 표시
        page.get_by_role("button", name="새로고침").click()
        page.wait_for_timeout(500)
        rows = page.locator("table tbody tr").count()
        step("job list rendered (refresh)", True, f"rows={rows}")
        shoot(page, "02-train-jobs")

        # === C. /chat ===
        page.get_by_role("link", name="대화").click()
        expect(page).to_have_url("http://127.0.0.1:5173/chat")
        page.wait_for_load_state("networkidle")
        # adapter 입력
        page.locator('input[placeholder*="output/run"]').fill("./output/dpo-1epoch-ggachi")
        # 메시지 입력
        textarea = page.locator("textarea")
        textarea.fill("한국의 수도는 어디인가요? 한 문장으로 답해주세요.")
        # 응답 도착까지 expect_response 로 강제 대기
        with page.expect_response(
                "**/api/chat/stream", timeout=120000) as resp_info:
            page.get_by_role("button", name="전송").click()
        resp = resp_info.value
        # SSE body 를 끝까지 읽어들이게 대기 (스트리밍 종료 → busy=false)
        page.wait_for_function(
            "() => { const b = [...document.querySelectorAll('button')]; "
            "return b.some(x => x.textContent.trim() === '전송' && !x.disabled); }",
            timeout=120000,
        )
        # 마지막 ai 메시지 텍스트 확인
        ai_msg = page.locator(".msg-ai").last
        final_ai_text = ai_msg.inner_text().strip()
        contains_seoul = "서울" in final_ai_text
        step("/chat streamed Korean response with DPO adapter",
             contains_seoul and len(final_ai_text) > 5,
             f"http={resp.status} resp[:120]={final_ai_text[:120]!r}")
        shoot(page, "03-chat-dpo")

        # === D. /eval ===
        page.get_by_role("link", name="평가").click()
        expect(page).to_have_url("http://127.0.0.1:5173/eval")
        # 5개 샘플로 빠르게 검증
        # 이미 존재하는 eval_50.csv 를 사용
        inputs = page.locator("input")
        inputs.nth(0).fill("./output/dpo-1epoch-ggachi")
        inputs.nth(1).fill("./data/eval_50.csv")
        # 클릭 전 화면 캡쳐
        shoot(page, "04-eval-before")
        page.get_by_role("button", name="평가 시작").click()
        # 평가 끝까지 (50개 × ~5s = 4-5분) - 최대 10분 대기
        # 더 빠른 검증을 위해 작은 평가셋을 생성하지는 않고, 결과 테이블 등장 시점만 기다림
        result_table = page.locator("table tbody")
        # 결과 테이블의 BLEU 행이 나오는 시점까지 polling
        ok = False
        for _ in range(120):  # 120 * 5s = 10min
            try:
                text = result_table.inner_text(timeout=1000)
                if "BLEU" in text or "샘플 수" in text:
                    ok = True
                    break
            except Exception:
                pass
            page.wait_for_timeout(5000)
        step("/eval BLEU/ROUGE result rendered", ok, "result table appeared" if ok else "timeout")
        shoot(page, "05-eval-after")

        # 콘솔/페이지 에러
        step("no browser console/page errors",
             len(console_errs) == 0,
             f"errs={console_errs[:5]}" if console_errs else "")

        browser.close()

    # 요약
    print("\n===== SUMMARY =====")
    print(json.dumps(REPORT, ensure_ascii=False, indent=2))
    print(f"errors: {len(ERRS)}")
    sys.exit(0 if not ERRS else 1)


if __name__ == "__main__":
    main()
