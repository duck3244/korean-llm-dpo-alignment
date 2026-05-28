// SSE helpers via fetch + ReadableStream (EventSource 는 POST 와 헤더가 안 되므로 직접 구현).

export async function streamSSE(
  url: string,
  init: RequestInit,
  onEvent: (event: string, data: string) => void,
  signal?: AbortSignal,
): Promise<void> {
  const r = await fetch(url, { ...init, signal });
  if (!r.ok || !r.body) throw new Error(`${r.status}: ${await r.text()}`);

  const reader = r.body.getReader();
  const dec = new TextDecoder();
  let buf = "";
  // EventStream 스펙: 블록 구분자는 \n\n, \r\n\r\n, \r\r 모두 허용 (sse-starlette 는 CRLF 사용).
  const blockRe = /\r\n\r\n|\n\n|\r\r/;

  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buf += dec.decode(value, { stream: true });
    let m: RegExpExecArray | null;
    while ((m = blockRe.exec(buf)) !== null) {
      const block = buf.slice(0, m.index);
      buf = buf.slice(m.index + m[0].length);
      let event = "message", data = "";
      for (const line of block.split(/\r\n|\n|\r/)) {
        if (line.startsWith("event:")) event = line.slice(6).trim();
        else if (line.startsWith("data:")) data += line.slice(5).trim();
      }
      if (data) onEvent(event, data);
    }
  }
}

export function streamGet(
  url: string,
  onEvent: (event: string, data: string) => void,
  signal?: AbortSignal,
): Promise<void> {
  return streamSSE(url, { method: "GET" }, onEvent, signal);
}
