"""EvalPage 어댑터 드롭다운 동작 검증."""
from __future__ import annotations

from pathlib import Path

from playwright.sync_api import expect, sync_playwright

OUT = Path("/tmp/verify-shots")


def main():
    with sync_playwright() as pw:
        b = pw.chromium.launch(headless=True)
        ctx = b.new_context(viewport={"width": 1400, "height": 900})
        page = ctx.new_page()
        # Vite HMR이 EvalPage 갱신을 적용했는지를 위해 강제 새로고침
        page.goto("http://127.0.0.1:5173/eval", wait_until="networkidle")
        page.reload(wait_until="networkidle")

        # /api/adapters 응답 대기
        page.wait_for_function(
            "() => document.querySelectorAll('select option').length >= 3", timeout=10000)

        # select option 목록 확인 ("— 선택 —" + 2 adapters)
        select = page.locator("select")
        opts = select.locator("option").all_inner_texts()
        print("select options:", opts)
        assert any("dpo-1epoch-ggachi" in o for o in opts), "dpo adapter missing in select"
        assert any("sft-1epoch-ggachi" in o for o in opts), "sft adapter missing in select"

        # datalist 확인
        dl_count = page.locator("datalist#adapter-list option").count()
        print("datalist option count:", dl_count)
        assert dl_count >= 2

        # select 으로 dpo 선택 → input에 path 자동 채움
        select.select_option("./output/dpo-1epoch-ggachi")
        # 한 번 더 이벤트가 React state까지 flush 되도록
        page.wait_for_timeout(200)
        input_val = page.locator('input[placeholder*="dpo-1epoch"]').input_value()
        print("input value after select:", input_val)
        assert input_val == "./output/dpo-1epoch-ggachi"

        # 직접 입력도 가능한지 (datalist autocomplete 자유 입력)
        inp = page.locator('input[placeholder*="dpo-1epoch"]')
        inp.fill("./output/custom-path")
        page.wait_for_timeout(100)
        assert inp.input_value() == "./output/custom-path"
        # select은 매칭 옵션 없으면 "— 선택 —"로 표시
        sel_val = select.input_value()
        print("select value after manual input:", sel_val)
        assert sel_val == "", f"expected select reset, got {sel_val!r}"

        # 새로고침 버튼
        page.get_by_role("button", name="새로고침").click()
        page.wait_for_timeout(500)

        # 다시 dpo 선택 후 실제 평가 시작 (작은 평가 X — 캐시 hit 이라 빠름)
        select.select_option("./output/dpo-1epoch-ggachi")
        page.locator('input[value*="eval_sample.csv"]').fill("./data/eval_50.csv")
        page.screenshot(path=str(OUT / "08-eval-dropdown.png"), full_page=True)

        # 평가 시작 (DPO 결과는 캐시되어 있으므로 동일 결과 기대, 시간 ~4-5분)
        with page.expect_response("**/api/eval", timeout=600000) as r_info:
            page.get_by_role("button", name="평가 시작").click()
        r = r_info.value
        # 결과 테이블 등장 대기
        page.wait_for_selector("table tbody", timeout=10000)
        result_text = page.locator("table tbody").inner_text()
        print("eval response status:", r.status)
        print("result:", result_text)
        assert r.status == 200
        assert "5.5" in result_text  # BLEU 5.57 → "5.5x" 매칭

        page.screenshot(path=str(OUT / "09-eval-dropdown-result.png"), full_page=True)
        b.close()
    print("\n✅ 모든 검증 통과")


if __name__ == "__main__":
    main()
