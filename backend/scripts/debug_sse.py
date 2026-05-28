"""브라우저 환경에서 SSE fetch+ReadableStream 동작을 직접 검사."""
from playwright.sync_api import sync_playwright


JS = r"""
async () => {
  const t0 = performance.now();
  const r = await fetch("/api/chat/stream", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      message: "한국의 수도는?",
      adapter: "./output/dpo-1epoch-ggachi",
      max_new_tokens: 30,
      temperature: 0.0,
    }),
  });
  if (!r.ok || !r.body) {
    return { ok: false, status: r.status, body: await r.text() };
  }
  const reader = r.body.getReader();
  const dec = new TextDecoder();
  let chunks = 0;
  let bytes = 0;
  let raw = "";
  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    chunks++;
    bytes += value.byteLength;
    raw += dec.decode(value, { stream: true });
    if (performance.now() - t0 > 30000) {
      return { ok: false, error: "client timeout 30s", chunks, bytes, raw_tail: raw.slice(-300) };
    }
  }
  return { ok: true, ms: performance.now() - t0, chunks, bytes, raw };
}
"""


def main():
    with sync_playwright() as pw:
        b = pw.chromium.launch(headless=True)
        ctx = b.new_context()
        page = ctx.new_page()
        page.goto("http://127.0.0.1:5173/chat", wait_until="networkidle")
        result = page.evaluate(JS)
        b.close()
    print(result)


if __name__ == "__main__":
    main()
