import React, { useEffect, useState } from "react";
import axios from "axios";

const BACKEND_URL = process.env.REACT_APP_BACKEND_URL;
const API = `${BACKEND_URL}/api`;

export default function CognitionPanel({ log }) {
  const [state, setState] = useState(null);
  const [busy, setBusy] = useState(false);

  const refresh = async () => {
    try {
      const r = await axios.get(`${API}/cognition/state`);
      setState(r.data);
    } catch {}
  };

  useEffect(() => {
    refresh();
    const t = setInterval(refresh, 4000);
    return () => clearInterval(t);
  }, []);

  const retrain = async () => {
    setBusy(true);
    try {
      await axios.post(`${API}/cognition/retrain`);
      log?.({
        k: new Date().toLocaleTimeString(undefined, { hour12: false }),
        t: "status",
        msg: "▶ Cognition retrain queued",
      });
    } catch (e) {
      log?.({
        k: new Date().toLocaleTimeString(undefined, { hour12: false }),
        t: "err",
        msg: e.response?.data?.detail || e.message,
      });
    } finally {
      setBusy(false);
      setTimeout(refresh, 1000);
    }
  };

  const toggle = async () => {
    if (!state) return;
    const r = await axios.post(`${API}/cognition/toggle`, { enabled: !state.enabled });
    log?.({
      k: new Date().toLocaleTimeString(undefined, { hour12: false }),
      t: "status",
      msg: `Cognition warm-start ${r.data.enabled ? "ENABLED" : "DISABLED"}`,
    });
    refresh();
  };

  const reset = async () => {
    if (!window.confirm("Wipe cognition weights & history?")) return;
    await axios.post(`${API}/cognition/reset`);
    log?.({
      k: new Date().toLocaleTimeString(undefined, { hour12: false }),
      t: "status",
      msg: "Cognition reset — learning curve from zero.",
    });
    refresh();
  };

  if (!state) {
    return (
      <div className="p-3 mono text-[11px]" style={{ color: "var(--ax-text-mute)" }}>
        Loading cognition state…
      </div>
    );
  }

  const hist = state.train_history || [];
  const lastTrain = hist[hist.length - 1] || null;
  const samples = state.warmstart_samples || [];

  return (
    <div className="flex flex-col gap-2 p-2 flex-1 min-h-0 overflow-auto" data-testid="cognition-panel">
      <div className="ax-panel">
        <div className="ax-panel-head">
          <span>
            <span className={`dot ${state.enabled ? "green" : "red"}`} />
            AXON-COGNITION — CONTINUAL LEARNING PRIOR
          </span>
          <span className="mono" style={{ color: "var(--ax-text-mute)" }}>
            TinyMaskCNN · {state.n_params.toLocaleString()} params · {state.canonical_size}×
            {state.canonical_size} canonical
          </span>
        </div>
        <div className="p-3 flex items-center gap-3 flex-wrap">
          <button
            className="ax-tool primary"
            onClick={retrain}
            disabled={busy || state.training || state.corpus_size < state.min_corpus_to_train}
            data-testid="cognition-retrain-btn"
          >
            {state.training ? "◌ TRAINING…" : busy ? "◌ QUEUEING…" : "▶ RETRAIN NOW"}
          </button>
          <button
            className={`ax-tool ${state.enabled ? "cyan" : ""}`}
            onClick={toggle}
            data-testid="cognition-toggle-btn"
          >
            {state.enabled ? "⏸ DISABLE WARM-START" : "▶ ENABLE WARM-START"}
          </button>
          <button className="ax-tool" onClick={reset} data-testid="cognition-reset-btn">
            ↻ RESET WEIGHTS
          </button>
          <div className="flex-1" />
          <div className="mono text-[11px]" style={{ color: "var(--ax-text-mute)" }}>
            CORPUS{" "}
            <span style={{ color: "var(--ax-cyan)" }} data-testid="cognition-corpus">
              {state.corpus_size}
            </span>{" "}
            · TRAINED-ON{" "}
            <span style={{ color: "var(--ax-amber)" }}>{state.trained_corpus_size}</span>
            {state.corpus_size > state.trained_corpus_size && (
              <>
                {" "}
                · <span style={{ color: "var(--ax-amber)" }}>+
                {state.corpus_size - state.trained_corpus_size}
                </span>{" "}
                pending
              </>
            )}
          </div>
        </div>
      </div>

      <div className="flex gap-2 flex-wrap">
        <div className="ax-panel flex-1 min-w-[420px]">
          <div className="ax-panel-head">
            <span>
              <span className="dot" />
              LATEST TRAINING — LOSS CURVE
            </span>
            <span className="mono" style={{ color: "var(--ax-text-mute)" }}>
              {lastTrain ? `${lastTrain.epochs} epochs · ${lastTrain.corpus} samples` : "—"}
            </span>
          </div>
          <div className="p-3">
            <LossChart curve={lastTrain?.loss_curve || []} />
          </div>
        </div>

        <div className="ax-panel flex-1 min-w-[420px]">
          <div className="ax-panel-head">
            <span>
              <span className="dot cyan" />
              WARM-START QUALITY OVER TIME (lower = smarter)
            </span>
            <span className="mono" style={{ color: "var(--ax-text-mute)" }}>
              {samples.length} samples
            </span>
          </div>
          <div className="p-3">
            <SamplesChart samples={samples} />
          </div>
        </div>

        <div className="ax-panel" style={{ width: 280 }}>
          <div className="ax-panel-head">
            <span>
              <span className="dot green" />
              MODEL STATUS
            </span>
          </div>
          <div className="p-3 mono text-[11px] flex flex-col gap-2" data-testid="cognition-status">
            <Row label="ENABLED" value={state.enabled ? "YES" : "NO"} color={state.enabled ? "var(--ax-green)" : "var(--ax-red)"} />
            <Row label="TRAINING" value={state.training ? "YES" : "IDLE"} />
            <Row label="LAST TRAIN" value={state.last_trained_at ? new Date(state.last_trained_at).toLocaleString() : "—"} />
            <Row label="WEIGHTS" value={state.weights_present ? "PRESENT" : "NONE"} />
            <Row label="AUTO-RETRAIN EVERY" value={`+${state.retrain_every_n_jobs} jobs`} />
            <Row label="EPOCHS / RUN" value={state.epochs_per_retrain} />
            {lastTrain && (
              <>
                <Row
                  label="FINAL LOSS"
                  value={lastTrain.final_loss.toExponential(2)}
                  color="var(--ax-amber)"
                />
                <Row
                  label="LOSS REDUCTION"
                  value={`${(lastTrain.first_loss / lastTrain.final_loss).toFixed(1)}×`}
                  color="var(--ax-green)"
                />
              </>
            )}
          </div>
        </div>
      </div>

      <div className="ax-panel">
        <div className="ax-panel-head">
          <span>
            <span className="dot" />
            TRAINING ARCHIVE
          </span>
          <span className="mono" style={{ color: "var(--ax-text-mute)" }}>
            last {hist.length} sessions
          </span>
        </div>
        <div style={{ maxHeight: 200, overflow: "auto" }}>
          <table className="ax-table">
            <thead>
              <tr>
                <th>TIMESTAMP</th>
                <th>CORPUS</th>
                <th>EPOCHS</th>
                <th>FIRST LOSS</th>
                <th>FINAL LOSS</th>
                <th>REDUCTION</th>
              </tr>
            </thead>
            <tbody>
              {hist.length === 0 && (
                <tr>
                  <td colSpan="6" style={{ textAlign: "center", padding: 16, color: "var(--ax-text-mute)" }}>
                    No training sessions yet. Submit ≥{state.min_corpus_to_train} jobs and click RETRAIN NOW.
                  </td>
                </tr>
              )}
              {hist
                .slice()
                .reverse()
                .map((h, i) => (
                  <tr key={i}>
                    <td>{new Date(h.ts).toLocaleString()}</td>
                    <td>{h.corpus}</td>
                    <td>{h.epochs}</td>
                    <td>{h.first_loss?.toExponential?.(2) ?? h.first_loss}</td>
                    <td style={{ color: "var(--ax-amber)" }}>
                      {h.final_loss?.toExponential?.(2) ?? h.final_loss}
                    </td>
                    <td style={{ color: "var(--ax-green)" }}>
                      {(h.first_loss / h.final_loss).toFixed(1)}×
                    </td>
                  </tr>
                ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}

function Row({ label, value, color }) {
  return (
    <div className="flex items-center justify-between">
      <span style={{ color: "var(--ax-text-mute)", letterSpacing: "0.1em" }}>{label}</span>
      <span style={{ color: color || "var(--ax-text)" }}>{value}</span>
    </div>
  );
}

function LossChart({ curve }) {
  if (!curve.length) {
    return (
      <div
        className="ax-frame"
        style={{ height: 220, display: "flex", alignItems: "center", justifyContent: "center" }}
      >
        <span className="corner tl" /><span className="corner tr" /><span className="corner bl" /><span className="corner br" />
        <span className="mono text-[11px]" style={{ color: "var(--ax-text-mute)" }}>
          NO TRAINING YET
        </span>
      </div>
    );
  }
  const W = 520, H = 220, pad = 28;
  const maxV = Math.max(...curve);
  const minV = Math.min(...curve);
  const sx = (i) => pad + ((W - pad * 2) * i) / Math.max(curve.length - 1, 1);
  const sy = (v) => H - pad - ((H - pad * 2) * (v - minV)) / (maxV - minV + 1e-9);
  return (
    <svg width="100%" viewBox={`0 0 ${W} ${H}`} style={{ background: "#07090d", border: "1px solid var(--ax-border)" }}>
      <line x1={pad} y1={H - pad} x2={W - pad} y2={H - pad} stroke="rgba(140,160,180,0.3)" />
      <line x1={pad} y1={pad} x2={pad} y2={H - pad} stroke="rgba(140,160,180,0.3)" />
      <polyline
        fill="none"
        stroke="var(--ax-amber)"
        strokeWidth="1.4"
        points={curve.map((v, i) => `${sx(i)},${sy(v)}`).join(" ")}
      />
      <text x={W / 2} y={H - 6} textAnchor="middle" fontFamily="JetBrains Mono" fontSize="9" fill="rgba(140,160,180,0.7)">
        EPOCH t →
      </text>
      <text x={pad + 6} y={pad + 12} fontFamily="JetBrains Mono" fontSize="9" fill="var(--ax-amber)">
        ● MSE LOSS
      </text>
    </svg>
  );
}

function SamplesChart({ samples }) {
  if (!samples.length) {
    return (
      <div
        className="ax-frame"
        style={{ height: 220, display: "flex", alignItems: "center", justifyContent: "center" }}
      >
        <span className="corner tl" /><span className="corner tr" /><span className="corner bl" /><span className="corner br" />
        <span className="mono text-[11px]" style={{ color: "var(--ax-text-mute)" }}>
          AWAITING WARM-STARTED JOBS — TRAIN MODEL FIRST
        </span>
      </div>
    );
  }
  const W = 520, H = 220, pad = 28;
  const qs = samples.map((s) => s.q);
  const maxV = Math.max(...qs);
  const minV = Math.min(...qs);
  const sx = (i) => pad + ((W - pad * 2) * i) / Math.max(samples.length - 1, 1);
  const sy = (v) => H - pad - ((H - pad * 2) * (v - minV)) / (maxV - minV + 1e-9);
  // moving average
  const win = Math.max(3, Math.floor(samples.length / 8));
  const ma = qs.map((_, i) => {
    const a = Math.max(0, i - win);
    const slice = qs.slice(a, i + 1);
    return slice.reduce((s, v) => s + v, 0) / slice.length;
  });
  return (
    <svg width="100%" viewBox={`0 0 ${W} ${H}`} style={{ background: "#07090d", border: "1px solid var(--ax-border)" }}>
      <line x1={pad} y1={H - pad} x2={W - pad} y2={H - pad} stroke="rgba(140,160,180,0.3)" />
      <line x1={pad} y1={pad} x2={pad} y2={H - pad} stroke="rgba(140,160,180,0.3)" />
      {qs.map((v, i) => (
        <circle key={i} cx={sx(i)} cy={sy(v)} r="2.2" fill="rgba(56,214,255,0.65)" />
      ))}
      <polyline
        fill="none"
        stroke="var(--ax-amber)"
        strokeWidth="1.5"
        points={ma.map((v, i) => `${sx(i)},${sy(v)}`).join(" ")}
      />
      <text x={W / 2} y={H - 6} textAnchor="middle" fontFamily="JetBrains Mono" fontSize="9" fill="rgba(140,160,180,0.7)">
        JOB INDEX (chronological) →
      </text>
      <text x={pad + 6} y={pad + 12} fontFamily="JetBrains Mono" fontSize="9" fill="rgba(56,214,255,0.8)">
        ● WARM-START MSE
      </text>
      <text x={pad + 6} y={pad + 24} fontFamily="JetBrains Mono" fontSize="9" fill="var(--ax-amber)">
        ● MOVING AVG
      </text>
    </svg>
  );
}
