import React, { useEffect, useState } from "react";
import axios from "axios";

const BACKEND_URL = process.env.REACT_APP_BACKEND_URL;
const API = `${BACKEND_URL}/api`;

export default function SimilarMasksPanel({ targetLayout, onWarmStart }) {
  const [matches, setMatches] = useState([]);
  const [health, setHealth] = useState(null);
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    axios.get(`${API}/qdrant/health`).then((r) => setHealth(r.data));
  }, []);

  const search = async () => {
    if (!targetLayout || !targetLayout.length) return;
    setLoading(true);
    try {
      const r = await axios.post(`${API}/qdrant/search`, {
        target_layout: targetLayout,
        top_k: 5,
      });
      setMatches(r.data.matches || []);
      const h = await axios.get(`${API}/qdrant/health`);
      setHealth(h.data);
    } catch (e) {
      setMatches([]);
    } finally {
      setLoading(false);
    }
  };

  const isDegraded = health && health.status !== "ok";
  const dotClass =
    health?.status === "ok"
      ? "green"
      : health?.status === "unconfigured"
      ? "red"
      : "red";

  return (
    <div className="ax-panel" data-testid="similar-masks-panel">
      <div className="ax-panel-head">
        <span>
          <span className={`dot ${dotClass}`} />
          QDRANT · SIMILAR PRIOR SOLUTIONS
        </span>
        <span className="mono" style={{ color: "var(--ax-text-mute)", fontSize: 10 }}>
          {health?.point_count ?? 0} vectors · cos · 256-d
        </span>
      </div>
      <div className="p-3 flex flex-col gap-2">
        {isDegraded && (
          <div
            className="mono text-[10px] px-2 py-1 rounded"
            style={{
              color: "var(--ax-red)",
              background: "rgba(255,90,74,0.08)",
              border: "1px solid rgba(255,90,74,0.3)",
            }}
            data-testid="qdrant-degraded"
          >
            VECTOR STORE {health?.status?.toUpperCase()} — recall disabled.
            {health?.error && (
              <div style={{ color: "var(--ax-text-mute)", marginTop: 2 }}>
                {String(health.error).slice(0, 80)}
              </div>
            )}
          </div>
        )}
        <button
          className="ax-tool cyan"
          onClick={search}
          disabled={loading || isDegraded}
          data-testid="qdrant-search-btn"
        >
          {loading ? "◌ SEARCHING…" : "↻ RECALL TOP-5 SIMILAR MASKS"}
        </button>

        {matches.length === 0 && !loading && !isDegraded && (
          <div
            className="mono text-[10px]"
            style={{ color: "var(--ax-text-mute)", padding: "8px 2px" }}
          >
            Click recall after submitting at least one job to see the K-nearest
            past solutions ranked by cosine similarity.
          </div>
        )}

        {matches.map((m, i) => {
          const noMatch = m.score < 0.2;
          return (
          <div
            key={m.vector_id}
            className="px-2 py-2 rounded mono text-[11px]"
            style={{
              background: "#0a0f15",
              border: `1px solid ${noMatch ? "rgba(140,160,180,0.25)" : "var(--ax-border)"}`,
              display: "flex",
              flexDirection: "column",
              gap: 4,
              opacity: noMatch ? 0.6 : 1,
            }}
            data-testid={`match-${i}`}
          >
            <div className="flex items-center justify-between">
              <span style={{ color: "var(--ax-cyan)" }}>
                {(m.job_id || m.vector_id).replace("job_axon_", "…")}
              </span>
              <span
                style={{
                  color: noMatch ? "var(--ax-text-mute)" : "var(--ax-amber)",
                  letterSpacing: "0.08em",
                }}
                data-testid={`match-${i}-score`}
              >
                {noMatch ? "NO MATCH" : `sim ${(m.score * 100).toFixed(1)}%`}
              </span>
            </div>
            <div className="flex justify-between" style={{ color: "var(--ax-text-mute)" }}>
              <span>
                L2{" "}
                <span style={{ color: "var(--ax-amber-2)" }}>
                  {m.l2_yield_loss?.toFixed?.(5) ?? "—"}
                </span>
              </span>
              <span>
                ϕ{" "}
                <span style={{ color: "var(--ax-red)" }}>
                  {m.manhattan_penalty?.toFixed?.(2) ?? "—"}
                </span>
              </span>
              <span>{m.compute_time_sec ? `${m.compute_time_sec}s` : "—"}</span>
            </div>
            <div style={{ color: "var(--ax-text-mute)", fontSize: 10 }}>
              {m.grid ? `${m.grid[0]}×${m.grid[1]}` : "—"} ·{" "}
              {m.created_at ? new Date(m.created_at).toLocaleString() : "—"}
            </div>
            {onWarmStart && !noMatch && (
              <button
                className="ax-tool"
                style={{ height: 22, padding: "0 8px", alignSelf: "flex-start" }}
                onClick={() => onWarmStart(m)}
                data-testid={`warmstart-${i}`}
              >
                ⤴ WARM-START FROM THIS
              </button>
            )}
          </div>
          );
        })}
      </div>
    </div>
  );
}
