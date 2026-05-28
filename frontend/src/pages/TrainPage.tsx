import { useEffect, useRef, useState } from "react";
import { api, type Algorithm, type MemoryEstimate, type Preset, type TrainJobInfo } from "../lib/api";
import { streamGet } from "../lib/sse";

export default function TrainPage() {
  const [algorithm, setAlgorithm] = useState<Algorithm>("dpo");
  const [preset, setPreset] = useState<Preset>("ultra_light");
  const [dataset, setDataset] = useState("maywell/ko_Ultrafeedback_binarized_10k");
  const [outputDir, setOutputDir] = useState("./output/run-" + Date.now());
  const [jobs, setJobs] = useState<TrainJobInfo[]>([]);
  const [activeId, setActiveId] = useState<string | null>(null);
  const [logs, setLogs] = useState<string[]>([]);
  const [starting, setStarting] = useState(false);
  const [estimate, setEstimate] = useState<MemoryEstimate | null>(null);
  const abortRef = useRef<AbortController | null>(null);

  useEffect(() => { refresh(); }, []);

  // algorithm / preset 바뀔 때마다 memory 추정 재요청 (debounce 없음 — 호출 가벼움)
  useEffect(() => {
    let cancelled = false;
    api.estimateMemory({ algorithm, preset, output_dir: outputDir, dataset })
      .then(e => { if (!cancelled) setEstimate(e); })
      .catch(() => { if (!cancelled) setEstimate(null); });
    return () => { cancelled = true; };
  }, [algorithm, preset]);

  async function refresh() {
    try { setJobs(await api.listJobs()); } catch {}
  }

  async function start() {
    // OOM 위험 / 실행 불가 추정 시 confirm
    if (estimate && (estimate.level === "risky" || estimate.level === "infeasible")) {
      const ok = confirm(
        `메모리 위험: ${estimate.message}\n\n그래도 학습을 시작하시겠습니까?`
      );
      if (!ok) return;
    }
    setStarting(true);
    try {
      const j = await api.startTrain({ algorithm, preset, dataset, output_dir: outputDir });
      setActiveId(j.id);
      setLogs([]);
      streamLogs(j.id);
      refresh();
    } catch (e: any) {
      setLogs(l => [...l, `❌ ${e.message}`]);
    } finally {
      setStarting(false);
    }
  }

  async function cancel(jobId: string) {
    if (!confirm(`잡 ${jobId} 학습을 취소합니다. 다음 step 직후 정상 종료됩니다.`)) return;
    try {
      await api.cancelJob(jobId);
      setLogs(l => [...l, `⏹ cancel requested for ${jobId}`]);
      refresh();
    } catch (e: any) {
      setLogs(l => [...l, `❌ cancel failed: ${e.message}`]);
    }
  }

  function streamLogs(jobId: string) {
    abortRef.current?.abort();
    const ac = new AbortController();
    abortRef.current = ac;
    streamGet(`/api/train/jobs/${jobId}/stream`, (event, data) => {
      setLogs(prev => [...prev, `[${event}] ${data}`]);
      if (event === "end") refresh();
    }, ac.signal).catch(() => {});
  }

  return (
    <>
      <div className="card">
        <h2>학습 시작</h2>
        <div className="row" style={{ gap: 16, marginTop: 12 }}>
          <div>
            <div className="label">알고리즘</div>
            <select value={algorithm} onChange={e => setAlgorithm(e.target.value as Algorithm)}>
              <option value="dpo">DPO (stable, 디폴트)</option>
              <option value="kto">KTO (stable)</option>
              <option value="sft">SFT (warm-up)</option>
              <option value="orpo">ORPO (experimental)</option>
              <option value="simpo">SimPO (experimental)</option>
            </select>
          </div>
          <div>
            <div className="label">프리셋</div>
            <select value={preset} onChange={e => setPreset(e.target.value as Preset)}>
              <option value="ultra_light">ultra_light</option>
              <option value="balanced">balanced</option>
              <option value="quality">quality</option>
            </select>
          </div>
          <div style={{ flex: 1, minWidth: 280 }}>
            <div className="label">데이터셋 (HF 또는 CSV)</div>
            <input style={{ width: "100%" }} value={dataset} onChange={e => setDataset(e.target.value)} />
          </div>
          <div style={{ flex: 1, minWidth: 280 }}>
            <div className="label">출력 경로</div>
            <input style={{ width: "100%" }} value={outputDir} onChange={e => setOutputDir(e.target.value)} />
          </div>
          <button onClick={start} disabled={starting}>학습 시작</button>
        </div>
        {estimate && <MemoryBadge est={estimate} />}
      </div>

      <div className="card">
        <div className="row" style={{ justifyContent: "space-between" }}>
          <h3>잡 목록</h3>
          <button onClick={refresh}>새로고침</button>
        </div>
        <table style={{ width: "100%", marginTop: 8, fontSize: 13 }}>
          <thead>
            <tr style={{ textAlign: "left", color: "#a0aec0" }}>
              <th>ID</th><th>알고리즘</th><th>프리셋</th><th>상태</th><th>출력</th><th></th>
            </tr>
          </thead>
          <tbody>
            {jobs.map(j => (
              <tr key={j.id} style={{ borderTop: "1px solid #2d3748" }}>
                <td>{j.id}</td>
                <td>{j.algorithm}</td>
                <td>{j.preset}</td>
                <td><span style={{ color: statusColor(j.status) }}>{j.status}</span></td>
                <td style={{ fontFamily: "monospace", fontSize: 11 }}>{j.output_dir}</td>
                <td style={{ whiteSpace: "nowrap" }}>
                  <button onClick={() => { setActiveId(j.id); setLogs([]); streamLogs(j.id); }}>로그</button>
                  {(j.status === "queued" || j.status === "running") && (
                    <button
                      onClick={() => cancel(j.id)}
                      style={{ marginLeft: 6, background: "#742a2a", borderColor: "#742a2a" }}
                    >취소</button>
                  )}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      {activeId && (
        <div className="card">
          <h3>로그 — {activeId}</h3>
          <pre className="log">{logs.join("\n")}</pre>
        </div>
      )}
    </>
  );
}

function MemoryBadge({ est }: { est: MemoryEstimate }) {
  const colors: Record<MemoryEstimate["level"], { bg: string; fg: string; border: string }> = {
    ok:          { bg: "#22543d", fg: "#c6f6d5", border: "#48bb78" },
    caution:     { bg: "#744210", fg: "#fefcbf", border: "#ecc94b" },
    risky:       { bg: "#7b341e", fg: "#fed7aa", border: "#ed8936" },
    infeasible:  { bg: "#742a2a", fg: "#fed7d7", border: "#f56565" },
  };
  const c = colors[est.level];
  const pct = Math.round(est.utilization * 100);
  return (
    <div style={{
      marginTop: 12, padding: "10px 14px", borderRadius: 6,
      background: c.bg, color: c.fg, border: `1px solid ${c.border}`,
      fontSize: 13, lineHeight: 1.5,
    }}>
      <div style={{ display: "flex", gap: 16, alignItems: "center", flexWrap: "wrap" }}>
        <strong>예상 VRAM</strong>
        <span>{est.estimated_peak_gb} GB / 가용 {est.available_gb} GB ({pct}%)</span>
        <span style={{ color: c.fg, opacity: 0.85 }}>headroom {est.headroom_gb} GB</span>
      </div>
      <div style={{ marginTop: 4 }}>{est.message}</div>
    </div>
  );
}

function statusColor(s: string): string {
  return s === "succeeded" ? "#48bb78"
       : s === "failed"    ? "#f56565"
       : s === "running"   ? "#ecc94b"
       : s === "cancelled" ? "#ed8936"
       :                     "#a0aec0";
}
