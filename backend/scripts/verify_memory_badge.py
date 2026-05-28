"""TrainPage 메모리 경고 배지 브라우저 검증."""
from __future__ import annotations

from pathlib import Path
from playwright.sync_api import sync_playwright, expect

OUT = Path("/tmp/verify-shots")


def main():
    with sync_playwright() as pw:
        b = pw.chromium.launch(headless=True)
        page = b.new_context(viewport={"width": 1400, "height": 900}).new_page()
        page.goto("http://127.0.0.1:5173/train", wait_until="networkidle")
        page.reload(wait_until="networkidle")

        # 기본값: dpo + ultra_light → ok
        page.wait_for_selector("text=예상 VRAM", timeout=10000)
        badge_text = page.locator("text=예상 VRAM").first.locator("..").inner_text()
        print("--- default badge (dpo + ultra_light) ---")
        print(badge_text)
        assert "여유 있음" in badge_text or "ok" in badge_text.lower() or "4.4 GB" in badge_text

        page.screenshot(path=str(OUT / "11-mem-badge-ok.png"), full_page=True)

        # preset balanced 로 변경 → risky
        selects = page.locator("select")
        selects.nth(1).select_option("balanced")
        page.wait_for_timeout(1000)  # estimate fetch
        # 배지 전체 텍스트 (메시지까지 포함)
        badge_text2 = page.locator("text=예상 VRAM").locator("xpath=ancestor::div[contains(@style,'border-radius')][1]").inner_text()
        print("\n--- after preset=balanced (dpo + balanced) ---")
        print(badge_text2)
        assert "7.5 GB" in badge_text2 and ("위험" in badge_text2 or "OOM" in badge_text2)
        page.screenshot(path=str(OUT / "12-mem-badge-risky.png"), full_page=True)

        # algorithm sft 로 변경 → ok
        selects.nth(0).select_option("sft")
        page.wait_for_timeout(1000)
        badge_text3 = page.locator("text=예상 VRAM").locator("xpath=ancestor::div[contains(@style,'border-radius')][1]").inner_text()
        print("\n--- after algorithm=sft + balanced ---")
        print(badge_text3)
        assert "여유" in badge_text3
        page.screenshot(path=str(OUT / "13-mem-badge-sft.png"), full_page=True)

        b.close()
    print("\n✅ 모든 검증 통과")


if __name__ == "__main__":
    main()
