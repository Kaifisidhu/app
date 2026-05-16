import React, { useEffect, useMemo, useRef, useState } from "react";
import axios from "axios";
import ReactMarkdown from "react-markdown";
import remarkMath from "remark-math";
import rehypeKatex from "rehype-katex";
import "katex/dist/katex.min.css";

const BACKEND_URL = process.env.REACT_APP_BACKEND_URL;
const API = `${BACKEND_URL}/api`;

export default function ProofPanel({ log }) {
  const [size, setSize] = useState(50);
  const [steps, setSteps] = useState(300);
  const [running, setRunning] = useState(false);
  const [proof, setProof] = useState(null);
  const [history, setHistory] = useState([]); // [{id, compute_time_sec, ...}]
  const [whitepaper, setWhitepaper] = useState("");
  const svgRef = useRef(null);

  useEffect(() => {
    axios.get(`${API}/benchmark`).then((r) => setHistory(r.data.benchmarks || []));
    axios.get(`${API}/whitepaper`).then((r) => setWhitepaper(r.data.markdown || ""));
  }, []);

  const runBenchmark = async () => {
    setRunning(true);
    log?.({ k: now(), t: "status", msg: `▶ Running empirical proof (${size}×${size}, ${steps} steps)…` });
    try {
      const r = await axios.post(`${API}/benchmark/run`, {
        target_size: size,
        time_steps: steps,
      });
      setProof(r.data);
      const list = await axios.get(`${API}/benchmark`);
      setHistory(list.data.benchmarks || []);
      const f = r.data.final;
      log?.({
        k: now(),
        t: "ok",
        msg: `✓ Pareto proof ${r.data.id} · ${r.data.compute_time_sec}s · L2_final=${f.Yield_Error_L2} · Manhattan=${f.Manhattan_Complexity}`,
      });
    } catch (e) {
      log?.({ k: now(), t: "err", msg: e.response?.data?.detail || e.message });
    } finally {
      setRunning(false);
    }
  };

  const loadHistory = async (id) => {
    const r = await axios.get(`${API}/benchmark/${id}`);
    setProof({ ...r.data, final: r.data.rows[r.data.rows.length - 1] });
  };

  const downloadCsv = () => {
    if (!proof) return;
    window.open(`${API}/benchmark/${proof.id}/csv`, "_blank");
  };

  const rows = proof?.rows || [];
  const stats = useMemo(() => {
    if (!rows.length) return null;
    const l2 = rows.map((r) => r.Yield_Error_L2);
    const mh = rows.map((r) => r.Manhattan_Complexity);
    return {
      l2_first: l2[0],
      l2_last: l2[l2.length - 1],
      l2_reduction: l2[0] > 0 ? (l2[0] / l2[l2.length - 1]).toFixed(2) : "—",
      mh_final: mh[mh.length - 1],
      mh_max: Math.max(...mh),
    };
  }, [rows]);

  return (
    <div className="flex flex-col gap-2 p-2 flex-1 min-h-0 overflow-auto" data-testid="proof-panel">
      {/* CONTROLS */}
      <div className="ax-panel">
        <div className="ax-panel-head">
          <span>
            <span className="dot" />
            EMPIRICAL PROOF — KRONOS PARETO FRONTIER
          </span>
          <span className="mono" style={{ color: "var(--ax-text-mute)" }}>
            POST /api/benchmark/run
          </span>
        </div>
        <div className="p-3 flex items-end gap-3 flex-wrap">
          <div className="ax-field">
            <label>Target Size (N×N)</label>
            <input
              className="ax-input mono"
              type="number"
              min="20"
              max="80"
              value={size}
              onChange={(e) => setSize(Number(e.target.value))}
              disabled={running}
              data-testid="proof-size"
            />
          </div>
          <div className="ax-field">
            <label>Time Steps</label>
            <input
              className="ax-input mono"
              type="number"
              min="50"
              max="600"
              step="10"
              value={steps}
              onChange={(e) => setSteps(Number(e.target.value))}
              disabled={running}
              data-testid="proof-steps"
            />
          </div>
          <button
            className="ax-tool primary"
            onClick={runBenchmark}
            disabled={running}
            data-testid="proof-run-btn"
          >
            {running ? "◌ RUNNING…" : "▶ EXECUTE EMPIRICAL PROOF"}
          </button>
          <button
            className="ax-tool cyan"
            onClick={downloadCsv}
            disabled={!proof}
            data-testid="proof-download-btn"
          >
            ↓ DOWNLOAD axon_pareto_proof.csv
          </button>
        </div>
      </div>

      {/* CHARTS + STATS */}
      <div className="flex gap-2 flex-wrap">
        <div className="ax-panel flex-1 min-w-[420px]">
          <div className="ax-panel-head">
            <span>
              <span className="dot cyan" />
              PARETO FRONTIER · L2 vs MANHATTAN
            </span>
            <span className="mono" style={{ color: "var(--ax-text-mute)" }}>
              color = τ(t) = (t/T)²
            </span>
          </div>
          <div className="p-3">
            <ParetoChart rows={rows} svgRef={svgRef} />
          </div>
        </div>

        <div className="ax-panel flex-1 min-w-[420px]">
          <div className="ax-panel-head">
            <span>
              <span className="dot" />
              CONVERGENCE TRAJECTORY
            </span>
          </div>
          <div className="p-3">
            <TrajectoryChart rows={rows} />
          </div>
        </div>

        <div className="ax-panel" style={{ width: 280 }}>
          <div className="ax-panel-head">
            <span>
              <span className="dot green" />
              PROOF METRICS
            </span>
          </div>
          <div className="p-3 mono text-[11px] flex flex-col gap-2">
            <StatRow label="ID" value={proof?.id ?? "—"} color="var(--ax-cyan)" />
            <StatRow label="DEVICE" value={proof?.device?.toUpperCase() ?? "—"} />
            <StatRow
              label="COMPUTE"
              value={proof ? `${proof.compute_time_sec}s` : "—"}
              color="var(--ax-cyan)"
            />
            <StatRow label="STEPS" value={proof?.time_steps ?? "—"} />
            <StatRow
              label="L2 INITIAL"
              value={stats?.l2_first?.toFixed?.(6) ?? "—"}
            />
            <StatRow
              label="L2 FINAL"
              value={stats?.l2_last?.toFixed?.(6) ?? "—"}
              color="var(--ax-amber)"
            />
            <StatRow
              label="L2 REDUCTION"
              value={stats ? `${stats.l2_reduction}×` : "—"}
              color="var(--ax-green)"
            />
            <StatRow
              label="MANHATTAN MAX"
              value={stats?.mh_max?.toFixed?.(2) ?? "—"}
            />
            <StatRow
              label="MANHATTAN FINAL"
              value={stats?.mh_final?.toFixed?.(2) ?? "—"}
              color="var(--ax-red)"
            />
          </div>
        </div>
      </div>

      {/* HISTORY */}
      <div className="ax-panel">
        <div className="ax-panel-head">
          <span>
            <span className="dot" />
            PROOF ARCHIVE
          </span>
          <span className="mono" style={{ color: "var(--ax-text-mute)" }}>
            {history.length} runs persisted
          </span>
        </div>
        <div style={{ maxHeight: 160, overflow: "auto" }}>
          <table className="ax-table">
            <thead>
              <tr>
                <th>ID</th>
                <th>DEVICE</th>
                <th>SIZE</th>
                <th>STEPS</th>
                <th>COMPUTE</th>
                <th>CREATED</th>
                <th></th>
              </tr>
            </thead>
            <tbody>
              {history.length === 0 && (
                <tr>
                  <td colSpan="7" style={{ textAlign: "center", padding: 16, color: "var(--ax-text-mute)" }}>
                    No proofs yet — click EXECUTE to generate one.
                  </td>
                </tr>
              )}
              {history.map((h) => (
                <tr
                  key={h.id}
                  className={proof?.id === h.id ? "selected" : ""}
                  onClick={() => loadHistory(h.id)}
                  style={{ cursor: "pointer" }}
                  data-testid={`proof-row-${h.id}`}
                >
                  <td style={{ color: "var(--ax-cyan)" }}>{h.id}</td>
                  <td>{h.device}</td>
                  <td>
                    {h.target_size?.[0]}×{h.target_size?.[1]}
                  </td>
                  <td>{h.time_steps}</td>
                  <td>{h.compute_time_sec}s</td>
                  <td>{new Date(h.created_at).toLocaleTimeString()}</td>
                  <td>
                    <a
                      className="ax-tool cyan"
                      style={{ height: 22, padding: "0 8px", textDecoration: "none" }}
                      href={`${API}/benchmark/${h.id}/csv`}
                      target="_blank"
                      rel="noreferrer"
                      onClick={(e) => e.stopPropagation()}
                      data-testid={`proof-csv-${h.id}`}
                    >
                      ↓ CSV
                    </a>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* WHITEPAPER */}
      <div className="ax-panel">
        <div className="ax-panel-head">
          <span>
            <span className="dot cyan" />
            FORMAL MATHEMATICAL PROOFS — WHITE PAPER
          </span>
          <span className="mono" style={{ color: "var(--ax-text-mute)" }}>
            KaTeX rendered · /app/AXON-LIT/WHITEPAPER.md
          </span>
        </div>
        <div
          className="px-4 py-3 axon-whitepaper"
          style={{
            background: "#080c12",
            maxHeight: 560,
            overflow: "auto",
            color: "var(--ax-text)",
          }}
          data-testid="whitepaper-md"
        >
          {whitepaper ? (
            <ReactMarkdown remarkPlugins={[remarkMath]} rehypePlugins={[rehypeKatex]}>
              {whitepaper}
            </ReactMarkdown>
          ) : (
            <div className="mono" style={{ color: "var(--ax-text-mute)" }}>
              Loading whitepaper…
            </div>
          )}
        </div>
      </div>
    </div>
  );
}

function now() {
  return new Date().toLocaleTimeString(undefined, { hour12: false });
}

function StatRow({ label, value, color }) {
  return (
    <div className="flex items-center justify-between">
      <span style={{ color: "var(--ax-text-mute)", letterSpacing: "0.1em" }}>{label}</span>
      <span style={{ color: color || "var(--ax-text)" }}>{value}</span>
    </div>
  );
}

function ParetoChart({ rows, svgRef }) {
  if (!rows.length) {
    return (
      <div
        className="ax-frame"
        style={{ height: 220, display: "flex", alignItems: "center", justifyContent: "center" }}
      >
        <span className="corner tl" /><span className="corner tr" /><span className="corner bl" /><span className="corner br" />
        <span className="mono text-[11px]" style={{ color: "var(--ax-text-mute)" }}>
          NO PROOF DATA — RUN BENCHMARK
        </span>
      </div>
    );
  }
  const W = 520;
  const H = 220;
  const pad = 28;
  const xs = rows.map((r) => r.Manhattan_Complexity);
  const ys = rows.map((r) => r.Yield_Error_L2);
  const xMax = Math.max(...xs, 1e-9);
  const yMax = Math.max(...ys, 1e-9);
  const yMin = Math.min(...ys, 0);
  const sx = (x) => pad + ((W - pad * 2) * x) / xMax;
  const sy = (y) => H - pad - ((H - pad * 2) * (y - yMin)) / (yMax - yMin + 1e-9);

  return (
    <svg
      ref={svgRef}
      width="100%"
      viewBox={`0 0 ${W} ${H}`}
      style={{ background: "#07090d", border: "1px solid var(--ax-border)" }}
    >
      {/* axes */}
      <line x1={pad} y1={H - pad} x2={W - pad} y2={H - pad} stroke="rgba(140,160,180,0.3)" strokeWidth="1" />
      <line x1={pad} y1={pad} x2={pad} y2={H - pad} stroke="rgba(140,160,180,0.3)" strokeWidth="1" />
      <text x={W / 2} y={H - 6} textAnchor="middle" fontFamily="JetBrains Mono" fontSize="9" fill="rgba(140,160,180,0.7)">
        MANHATTAN COMPLEXITY →
      </text>
      <text x={10} y={H / 2} fontFamily="JetBrains Mono" fontSize="9" fill="rgba(140,160,180,0.7)" transform={`rotate(-90 10 ${H / 2})`}>
        ← L2 YIELD ERROR
      </text>
      {/* path */}
      <polyline
        fill="none"
        stroke="rgba(56,214,255,0.35)"
        strokeWidth="1.2"
        points={rows.map((r) => `${sx(r.Manhattan_Complexity)},${sy(r.Yield_Error_L2)}`).join(" ")}
      />
      {/* dots colored by τ */}
      {rows.map((r, i) => {
        const tau = r.Kronos_Dilation;
        const cR = Math.floor(56 + (255 - 56) * tau);
        const cG = Math.floor(214 - (214 - 176) * tau);
        const cB = Math.floor(255 * (1 - tau) + 32 * tau);
        return (
          <circle
            key={i}
            cx={sx(r.Manhattan_Complexity)}
            cy={sy(r.Yield_Error_L2)}
            r={3}
            fill={`rgb(${cR},${cG},${cB})`}
            stroke="#0b0f14"
            strokeWidth="0.5"
          />
        );
      })}
      {/* final marker */}
      {(() => {
        const last = rows[rows.length - 1];
        return (
          <circle
            cx={sx(last.Manhattan_Complexity)}
            cy={sy(last.Yield_Error_L2)}
            r={5}
            fill="none"
            stroke="var(--ax-amber)"
            strokeWidth="1.5"
          />
        );
      })()}
    </svg>
  );
}

function TrajectoryChart({ rows }) {
  if (!rows.length) {
    return (
      <div
        className="ax-frame"
        style={{ height: 220, display: "flex", alignItems: "center", justifyContent: "center" }}
      >
        <span className="corner tl" /><span className="corner tr" /><span className="corner bl" /><span className="corner br" />
        <span className="mono text-[11px]" style={{ color: "var(--ax-text-mute)" }}>
          AWAITING TRAJECTORY DATA
        </span>
      </div>
    );
  }
  const W = 520;
  const H = 220;
  const pad = 28;
  const l2Max = Math.max(...rows.map((r) => r.Yield_Error_L2), 1e-9);
  const mhMax = Math.max(...rows.map((r) => r.Manhattan_Complexity), 1e-9);
  const N = rows.length;
  const sx = (i) => pad + ((W - pad * 2) * i) / Math.max(N - 1, 1);
  const sy1 = (v) => H - pad - ((H - pad * 2) * v) / l2Max;
  const sy2 = (v) => H - pad - ((H - pad * 2) * v) / mhMax;

  return (
    <svg
      width="100%"
      viewBox={`0 0 ${W} ${H}`}
      style={{ background: "#07090d", border: "1px solid var(--ax-border)" }}
    >
      <line x1={pad} y1={H - pad} x2={W - pad} y2={H - pad} stroke="rgba(140,160,180,0.3)" />
      <line x1={pad} y1={pad} x2={pad} y2={H - pad} stroke="rgba(140,160,180,0.3)" />
      <polyline
        fill="none"
        stroke="var(--ax-amber)"
        strokeWidth="1.4"
        points={rows.map((r, i) => `${sx(i)},${sy1(r.Yield_Error_L2)}`).join(" ")}
      />
      <polyline
        fill="none"
        stroke="var(--ax-red)"
        strokeWidth="1.4"
        points={rows.map((r, i) => `${sx(i)},${sy2(r.Manhattan_Complexity)}`).join(" ")}
      />
      <text x={pad + 6} y={pad + 12} fontFamily="JetBrains Mono" fontSize="9" fill="var(--ax-amber)">
        ● L2 YIELD (norm)
      </text>
      <text x={pad + 6} y={pad + 24} fontFamily="JetBrains Mono" fontSize="9" fill="var(--ax-red)">
        ● MANHATTAN (norm)
      </text>
      <text x={W / 2} y={H - 6} textAnchor="middle" fontFamily="JetBrains Mono" fontSize="9" fill="rgba(140,160,180,0.7)">
        ITERATION t →
      </text>
    </svg>
  );
}
