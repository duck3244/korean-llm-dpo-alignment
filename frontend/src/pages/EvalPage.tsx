import { useEffect, useState } from "react";
import { api, type AdapterInfo } from "../lib/api";

export default function EvalPage() {
  const [adapter, setAdapter] = useState("");
  const [datasetPath, setDatasetPath] = useState("./data/eval_sample.csv");
  const [result, setResult] = useState<any>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [adapters, setAdapters] = useState<AdapterInfo[]>([]);

  useEffect(() => { refreshAdapters(); }, []);

  async function refreshAdapters() {
    try { setAdapters(await api.adapters()); } catch {}
  }

  async function run() {
    setBusy(true); setError(null); setResult(null);
    try {
      const r = await api.runEval({ adapter, dataset_path: datasetPath, max_new_tokens: 256 });
      setResult(r);
    } catch (e: any) { setError(e.message); }
    finally { setBusy(false); }
  }

  function labelFor(a: AdapterInfo): string {
    const algo = a.algorithm ? `[${a.algorithm}] ` : "";
    const size = a.size_mb ? ` (${a.size_mb} MB)` : "";
    return `${algo}${a.name}${size}`;
  }

  return (
    <div className="card">
      <h2>회귀 평가 (BLEU / ROUGE)</h2>
      <p style={{ color: "#a0aec0", fontSize: 13 }}>
        CSV 형식: <code>question,answer</code>. DPO 정렬 효과 자체는 학습 중 reward_accuracy 로 측정됨.
        여기서는 기존 응답 품질이 무너지지 않았는지 회귀 검사.
      </p>
      <div className="row" style={{ marginTop: 12, alignItems: "flex-end" }}>
        <div style={{ flex: 1 }}>
          <div className="label">
            어댑터 경로
            <span style={{ color: "#a0aec0", fontSize: 11, marginLeft: 6 }}>
              (목록에서 선택하거나 직접 입력)
            </span>
            <button
              onClick={refreshAdapters}
              style={{ marginLeft: 8, fontSize: 11, padding: "2px 8px" }}
              title="output/ 디렉토리 재스캔"
            >새로고침</button>
          </div>
          <div className="row" style={{ gap: 6 }}>
            <select
              value={adapters.find(a => a.path === adapter) ? adapter : ""}
              onChange={e => setAdapter(e.target.value)}
              style={{ minWidth: 220 }}
            >
              <option value="">— 선택 —</option>
              {adapters.map(a => (
                <option key={a.path} value={a.path}>{labelFor(a)}</option>
              ))}
            </select>
            <input
              style={{ flex: 1 }}
              value={adapter}
              onChange={e => setAdapter(e.target.value)}
              placeholder="예: ./output/dpo-1epoch-ggachi"
              list="adapter-list"
            />
            <datalist id="adapter-list">
              {adapters.map(a => <option key={a.path} value={a.path}>{labelFor(a)}</option>)}
            </datalist>
          </div>
        </div>
        <div style={{ flex: 1 }}>
          <div className="label">데이터셋 CSV 경로</div>
          <input style={{ width: "100%" }} value={datasetPath} onChange={e => setDatasetPath(e.target.value)} />
        </div>
        <button onClick={run} disabled={busy || !adapter}>{busy ? "평가중…" : "평가 시작"}</button>
      </div>

      {error && <pre style={{ color: "#f56565", marginTop: 16 }}>{error}</pre>}
      {result && (
        <table style={{ marginTop: 16, fontSize: 14 }}>
          <tbody>
            <tr><td>샘플 수</td><td><strong>{result.n}</strong></td></tr>
            <tr><td>BLEU</td><td><strong>{result.bleu.toFixed(2)}</strong></td></tr>
            <tr><td>ROUGE-1</td><td><strong>{result.rouge1.toFixed(4)}</strong></td></tr>
            <tr><td>ROUGE-2</td><td><strong>{result.rouge2.toFixed(4)}</strong></td></tr>
            <tr><td>ROUGE-L</td><td><strong>{result.rougeL.toFixed(4)}</strong></td></tr>
          </tbody>
        </table>
      )}
    </div>
  );
}
