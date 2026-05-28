import { useRef, useState } from "react";
import { streamSSE } from "../lib/sse";

type Msg = { role: "user" | "ai"; text: string };

export default function ChatPage() {
  const [adapter, setAdapter] = useState("");
  const [msgs, setMsgs] = useState<Msg[]>([]);
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);
  const aiBuf = useRef("");

  async function send() {
    if (!input.trim() || busy) return;
    const user = input.trim();
    setInput("");
    setMsgs(m => [...m, { role: "user", text: user }, { role: "ai", text: "" }]);
    aiBuf.current = "";
    setBusy(true);
    try {
      await streamSSE("/api/chat/stream",
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            message: user,
            adapter: adapter || undefined,
            max_new_tokens: 512,
            temperature: 0.7,
          }),
        },
        (event, data) => {
          if (event === "token") {
            const { text } = JSON.parse(data);
            aiBuf.current += text;
            setMsgs(m => {
              const copy = [...m];
              copy[copy.length - 1] = { role: "ai", text: aiBuf.current };
              return copy;
            });
          }
        }
      );
    } catch (e: any) {
      setMsgs(m => [...m, { role: "ai", text: `❌ ${e.message}` }]);
    } finally {
      setBusy(false);
    }
  }

  function onKey(e: React.KeyboardEvent<HTMLTextAreaElement>) {
    if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
      e.preventDefault();
      send();
    }
  }

  return (
    <>
      <div className="card">
        <div className="row">
          <div style={{ flex: 1 }}>
            <div className="label">어댑터 경로 (비우면 베이스 모델)</div>
            <input style={{ width: "100%" }} value={adapter} onChange={e => setAdapter(e.target.value)}
              placeholder="예: ./output/run-1234567890" />
          </div>
        </div>
      </div>

      <div className="card">
        <div className="chat">
          {msgs.length === 0 && <div style={{ color: "#a0aec0", textAlign: "center" }}>대화를 시작해보세요.</div>}
          {msgs.map((m, i) => (
            <div key={i} className={m.role === "user" ? "msg-user" : "msg-ai"}>{m.text || "…"}</div>
          ))}
        </div>
        <div className="row" style={{ marginTop: 12 }}>
          <textarea style={{ flex: 1 }} rows={2} value={input}
            onChange={e => setInput(e.target.value)} onKeyDown={onKey}
            placeholder="메시지 입력 (Enter 전송, Shift+Enter 줄바꿈)" />
          <button onClick={send} disabled={busy}>{busy ? "응답중…" : "전송"}</button>
        </div>
      </div>
    </>
  );
}
