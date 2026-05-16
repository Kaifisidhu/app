import React, { useState } from "react";

export default function OraclePanel({ oracle, onUpdate, onReset }) {
  const [text, setText] = useState("0.05, 0.15, 0.50, 0.20, 0.10");
  const [last, setLast] = useState(null);

  const submit = async () => {
    const dist = text.split(",").map((s) => Number(s.trim())).filter((v) => Number.isFinite(v));
    if (dist.length === 0) return;
    const res = await onUpdate(dist);
    setLast(res?.record || null);
  };

  if (!oracle) return null;
  const entropy = (oracle.entropy_bits || 0).toFixed(3);
  const prior = oracle.prior || [];

  return (
    <div className="ax-panel" data-testid="oracle-panel">
      <div className="ax-panel-head">
        <span>
          <span className="dot cyan" />
          INFORMATION ORACLE — KL DIVERGENCE
        </span>
        <span className="mono" style={{ color: "var(--ax-text-mute)" }}>
          H = {entropy} bits
        </span>
      </div>
      <div className="p-3 flex flex-col gap-3">
        <div>
          <div className="ax-field mb-2">
            <label>Current Litho Priors P(x)</label>
          </div>
          <div className="flex items-end gap-1 h-16">
            {prior.map((p, i) => (
              <div key={i} className="flex-1 flex flex-col items-center gap-1">
                <div
                  className="w-full"
                  style={{
                    height: `${Math.max(2, p * 100)}%`,
                    background: "linear-gradient(180deg, var(--ax-cyan), rgba(56,214,255,0.2))",
                    border: "1px solid rgba(56,214,255,0.4)",
                  }}
                />
                <span className="mono text-[10px]" style={{ color: "var(--ax-text-mute)" }}>
                  {p.toFixed(2)}
                </span>
              </div>
            ))}
          </div>
        </div>

        <div className="ax-field">
          <label>Incoming Metric Distribution (5 bins, comma-sep)</label>
          <input
            className="ax-input mono"
            value={text}
            onChange={(e) => setText(e.target.value)}
            data-testid="oracle-input"
          />
        </div>

        <div className="flex gap-2">
          <button className="ax-tool cyan" onClick={submit} data-testid="oracle-submit-btn">
            ▶ MEASURE INFO GAIN
          </button>
          <button className="ax-tool" onClick={onReset} data-testid="oracle-reset-btn">
            ↻ RESET
          </button>
        </div>

        {last && (
          <div
            className="mono text-[11px] p-2 rounded"
            style={{
              background: "#07090d",
              border: "1px solid var(--ax-border)",
              color: "var(--ax-text-dim)",
            }}
            data-testid="oracle-result"
          >
            <div>
              KL(P||Q) ={" "}
              <span style={{ color: "var(--ax-amber)" }}>{last.info_gain.toFixed(4)}</span> nats
            </div>
            <div>
              Decision:{" "}
              <span style={{ color: last.accepted ? "var(--ax-green)" : "var(--ax-text-mute)" }}>
                {last.accepted ? "PRIORS UPDATED" : "REDUNDANT — IGNORED"}
              </span>
            </div>
            <div>H(after) = {last.entropy_after.toFixed(3)} bits</div>
          </div>
        )}
      </div>
    </div>
  );
}
