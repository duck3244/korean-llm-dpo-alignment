"""엣지 케이스 probe — 잘못된 입력, base 모델 폴백, 노출되지 않은 정보."""
from __future__ import annotations

import sys
from pathlib import Path

from playwright.sync_api import sync_playwright, expect

OUT = Path("/tmp/verify-shots")
PROBES = []


def probe(label: str, ok: bool, detail: str = ""):
    icon = "🔍✅" if ok else "🔍❌"
    print(f"{icon} {label}{' — ' + detail if detail else ''}")
    PROBES.append({"label": label, "ok": ok, "detail": detail})


def main():
    with sync_playwright() as pw:
        b = pw.chromium.launch(headless=True)
        ctx = b.new_context(viewport={"width": 1400, "height": 900})
        page = ctx.new_page()

        # === Probe 1: GPU 상태 UI 노출 여부 ===
        page.goto("http://127.0.0.1:5173/", wait_until="networkidle")
        html = page.content()
        gpu_in_ui = "GPU" in html or "vram" in html.lower() or "NVIDIA" in html
        probe("GPU/VRAM 상태가 UI에 표시되는가?",
              gpu_in_ui,
              "표시됨" if gpu_in_ui else "API /api/health에만 노출, UI 없음 (개선 여지)")

        # === Probe 2: /chat with empty adapter → base 모델 ===
        page.get_by_role("link", name="대화").click()
        expect(page).to_have_url("http://127.0.0.1:5173/chat")
        page.wait_for_load_state("networkidle")
        # adapter 비움
        page.locator('input[placeholder*="output/run"]').fill("")
        page.locator("textarea").fill("2+2는?")
        with page.expect_response("**/api/chat/stream", timeout=120000) as r_info:
            page.get_by_role("button", name="전송").click()
        r = r_info.value
        page.wait_for_function(
            "() => [...document.querySelectorAll('button')]"
            ".some(x => x.textContent.trim() === '전송' && !x.disabled)",
            timeout=120000,
        )
        ai = page.locator(".msg-ai").last.inner_text().strip()
        probe("/chat 빈 어댑터 → base 모델 응답",
              r.status == 200 and len(ai) > 1 and ai != "…",
              f"http={r.status} resp[:80]={ai[:80]!r}")
        page.screenshot(path=str(OUT / "06-probe-chat-base.png"), full_page=True)

        # === Probe 3: /eval with bogus adapter → 에러 UI ===
        page.get_by_role("link", name="평가").click()
        expect(page).to_have_url("http://127.0.0.1:5173/eval")
        page.wait_for_load_state("networkidle")
        inputs = page.locator("input")
        inputs.nth(0).fill("./output/does-not-exist")
        inputs.nth(1).fill("./data/eval_50.csv")
        with page.expect_response("**/api/eval", timeout=60000) as r_info:
            page.get_by_role("button", name="평가 시작").click()
        r = r_info.value
        # 에러 메시지 노출까지 대기
        try:
            page.wait_for_selector("pre", timeout=10000)
            err_text = page.locator("pre").last.inner_text().strip()
        except Exception:
            err_text = ""
        probe("/eval 잘못된 어댑터 경로 → 에러 메시지 노출",
              r.status >= 400 and len(err_text) > 0,
              f"http={r.status} err[:120]={err_text[:120]!r}")
        page.screenshot(path=str(OUT / "07-probe-eval-bad-adapter.png"), full_page=True)

        # === Probe 4: /train 잘못된 dataset 경로 → 에러 표시 (실제 학습은 시작) ===
        # 트레이너는 잘못된 데이터셋에서 빠르게 실패해야 함. 너무 위험하므로 skip.

        # === Probe 5: backend root ===
        r2 = page.request.get("http://127.0.0.1:8000/")
        d = r2.json()
        probe("backend root / 응답", r2.ok and d.get("service") == "korean-llm-dpo-alignment",
              f"{d}")

        # === Probe 6: API docs (/docs) 노출 ===
        r3 = page.request.get("http://127.0.0.1:8000/docs")
        probe("FastAPI /docs swagger 페이지 노출", r3.ok and "swagger" in r3.text().lower(),
              f"http={r3.status}")

        b.close()

    print("\n===== PROBES =====")
    sys.exit(0 if all(p["ok"] for p in PROBES if p["label"] != "GPU/VRAM 상태가 UI에 표시되는가?") else 1)


if __name__ == "__main__":
    main()
