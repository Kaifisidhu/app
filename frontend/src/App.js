import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import axios from "axios";
import "@/App.css";
import GridCanvas from "@/components/GridCanvas";
import ParamsPanel from "@/components/ParamsPanel";
import OraclePanel from "@/components/OraclePanel";
import JobTable from "@/components/JobTable";
import ProofPanel from "@/components/ProofPanel";
import SimilarMasksPanel from "@/components/SimilarMasksPanel";
import CognitionPanel from "@/components/CognitionPanel";

const BACKEND_URL = process.env.REACT_APP_BACKEND_URL;
const API = `${BACKEND_URL}/api`;
const WS_BASE = BACKEND_URL.replace(/^http/, "ws");

const DEFAULT_PARAMS = {
  rows: 20,
  cols: 30,
  wavelength_nm: 13.5,
  dose_mj: 30.0,
  time_steps: 120,
  lr_yield: 0.05,
  lr_manhattan: 0.01,
};

const blankGrid = (rows, cols) =>
  Array.from({ length: rows }, () => Array.from({ length: cols }, () => 0));

function ts() {
  return new Date().toLocaleTimeString(undefined, { hour12: false });
}

export default function App() {
  const [params, setParams] = useState(DEFAULT_PARAMS);
  const [target, setTarget] = useState(() => blankGrid(DEFAULT_PARAMS.rows, DEFAULT_PARAMS.cols));
  const [tool, setTool] = useState("draw"); // draw | erase
  const [zoom, setZoom] = useState(1);
  const [view, setView] = useState("mask"); // mask | wafer | heat
  const [presets, setPresets] = useState([]);
  const [jobs, setJobs] = useState([]);
  const [selectedJobId, setSelectedJobId] = useState(null);
  const [selectedJob, setSelectedJob] = useState(null);
  const [stream, setStream] = useState([]);
  const [oracle, setOracle] = useState(null);
  const [sysInfo, setSysInfo] = useState(null);
  const [workspace, setWorkspace] = useState("workbench"); // workbench | proof | cognition
  const wsRef = useRef(null);
  const streamRef = useRef(null);

  // resize target when rows/cols change
  useEffect(() => {
    setTarget((prev) => {
      const next = blankGrid(params.rows, params.cols);
      for (let r = 0; r < Math.min(prev.length, params.rows); r++) {
        for (let c = 0; c < Math.min(prev[0]?.length || 0, params.cols); c++) {
          next[r][c] = prev[r][c];
        }
      }
      return next;
    });
  }, [params.rows, params.cols]);

  useEffect(() => {
    axios.get(`${API}/presets`).then((r) => setPresets(r.data.presets || []));
    axios.get(`${API}/oracle/state`).then((r) => setOracle(r.data));
    axios.get(`${API}/system/info`).then((r) => setSysInfo(r.data));
    refreshJobs();
    const t = setInterval(refreshJobs, 4000);
    const s = setInterval(() => axios.get(`${API}/system/info`).then((r) => setSysInfo(r.data)), 5000);
    return () => {
      clearInterval(t);
      clearInterval(s);
    };
  }, []);

  useEffect(() => {
    if (streamRef.current) streamRef.current.scrollTop = streamRef.current.scrollHeight;
  }, [stream]);

  const refreshJobs = async () => {
    try {
      const r = await axios.get(`${API}/jobs?limit=80`);
      setJobs(r.data.jobs || []);
    } catch (e) {
      /* ignore */
    }
  };

  const log = useCallback((entry) => {
    setStream((s) => [...s.slice(-400), entry]);
  }, []);

  const loadPreset = (preset) => {
    setParams((p) => ({ ...p, rows: preset.layout.length, cols: preset.layout[0].length }));
    setTimeout(() => setTarget(preset.layout.map((r) => r.slice())), 0);
    log({ k: ts(), t: "preset", msg: `Loaded preset: ${preset.label}` });
  };

  const clearTarget = () => setTarget(blankGrid(params.rows, params.cols));

  const invertTarget = () =>
    setTarget((g) => g.map((row) => row.map((v) => (v > 0.5 ? 0 : 1))));

  const runOptimization = async () => {
    const body = {
      target_layout: target,
      wavelength_nm: params.wavelength_nm,
      dose_mj: params.dose_mj,
      time_steps: params.time_steps,
      lr_yield: params.lr_yield,
      lr_manhattan: params.lr_manhattan,
      name: `mask_${new Date().toISOString().slice(11, 19)}`,
    };
    try {
      const r = await axios.post(`${API}/jobs/submit`, body);
      log({ k: ts(), t: "submit", msg: `Job queued: ${r.data.job_id} (${r.data.grid[0]}×${r.data.grid[1]})` });
      setSelectedJobId(r.data.job_id);
      openTelemetry(r.data.job_id);
      refreshJobs();
    } catch (e) {
      log({ k: ts(), t: "err", msg: e.response?.data?.detail || e.message });
    }
  };

  const openTelemetry = (jobId) => {
    if (wsRef.current) {
      try { wsRef.current.close(); } catch (e) {}
    }
    const ws = new WebSocket(`${WS_BASE}/api/jobs/${jobId}/ws`);
    wsRef.current = ws;
    ws.onmessage = (ev) => {
      const msg = JSON.parse(ev.data);
      if (msg.type === "step") {
        log({
          k: ts(),
          t: "step",
          msg: `t=${String(msg.step).padStart(3, "0")}/${msg.total_steps}  L2=${msg.l2_yield_loss.toFixed(5)}  ϕ=${msg.manhattan_penalty.toFixed(4)}  τ=${msg.kronos_dilation.toFixed(3)}`,
        });
      } else if (msg.type === "status") {
        log({ k: ts(), t: "status", msg: `▶ ${msg.status}` });
      } else if (msg.type === "complete") {
        log({
          k: ts(),
          t: "ok",
          msg: `✓ Nash Equilibrium reached in ${msg.compute_time_sec}s · L2=${msg.l2_yield_loss} · Manhattan=${msg.manhattan_penalty}`,
        });
        refreshJobs();
        loadJobDetail(jobId);
      } else if (msg.type === "aborted") {
        log({ k: ts(), t: "err", msg: `⨯ Job aborted: ${msg.job_id}` });
        try { ws.close(); } catch (e) {}
      } else if (msg.type === "error") {
        log({ k: ts(), t: "err", msg: msg.error });
      }
    };
    ws.onerror = () => log({ k: ts(), t: "err", msg: "telemetry socket error" });
  };

  const loadJobDetail = async (jobId) => {
    if (!jobId) {
      setSelectedJob(null);
      return;
    }
    try {
      const r = await axios.get(`${API}/jobs/${jobId}`);
      setSelectedJob(r.data);
    } catch (e) {
      setSelectedJob(null);
    }
  };

  useEffect(() => {
    loadJobDetail(selectedJobId);
  }, [selectedJobId]);

  const deleteJob = async (jobId) => {
    await axios.delete(`${API}/jobs/${jobId}`);
    if (selectedJobId === jobId) setSelectedJobId(null);
    refreshJobs();
  };

  const clearAllJobs = async () => {
    if (!window.confirm("Purge all jobs from MongoDB?")) return;
    await axios.delete(`${API}/jobs`);
    setSelectedJobId(null);
    setSelectedJob(null);
    refreshJobs();
    log({ k: ts(), t: "status", msg: "All jobs purged." });
  };

  const updateOracle = async (dist) => {
    try {
      const r = await axios.post(`${API}/oracle/update`, { distribution: dist });
      setOracle(r.data.state);
      log({
        k: ts(),
        t: r.data.record.accepted ? "ok" : "status",
        msg: `Oracle: KL=${r.data.record.info_gain.toFixed(4)} · ${
          r.data.record.accepted ? "priors updated" : "redundant"
        }`,
      });
      return r.data;
    } catch (e) {
      log({ k: ts(), t: "err", msg: e.response?.data?.detail || e.message });
    }
  };

  const resetOracle = async () => {
    const r = await axios.post(`${API}/oracle/reset`);
    setOracle(r.data);
    log({ k: ts(), t: "status", msg: "Oracle priors reset." });
  };

  // Decide what to render in the secondary canvas
  const resultGrid = useMemo(() => {
    if (!selectedJob) return null;
    if (view === "wafer") return selectedJob.printed_wafer;
    if (view === "heat") return selectedJob.penalty_map;
    return selectedJob.optimized_mask;
  }, [selectedJob, view]);

  const resultMode = view === "wafer" ? "view-wafer" : view === "heat" ? "view-heat" : "view-mask";

  // Mini chart of L2/Manhattan history
  const hist = selectedJob?.history || [];

  return (
    <div className="App min-h-screen flex flex-col">
      {/* APP BAR */}
      <div className="ax-bar">
        <div className="ax-brand" data-testid="app-brand">
          <div className="reticle" />
          AXON-LIT
          <span className="mono" style={{ color: "var(--ax-text-mute)", marginLeft: 8, fontSize: 11 }}>
            HPC NEXUS · v3.0
          </span>
        </div>
        <div className="ax-divider" />
        <div
          className={`ax-tab ${workspace === "workbench" ? "active" : ""}`}
          onClick={() => setWorkspace("workbench")}
          data-testid="tab-workbench"
        >
          ▣ WORKBENCH
        </div>
        <div
          className={`ax-tab ${workspace === "proof" ? "active" : ""}`}
          onClick={() => setWorkspace("proof")}
          data-testid="tab-proof"
        >
          ∑ PROOF
        </div>
        <div
          className={`ax-tab ${workspace === "cognition" ? "active" : ""}`}
          onClick={() => setWorkspace("cognition")}
          data-testid="tab-cognition"
        >
          ◉ COGNITION
        </div>
        <div className="ax-divider" />
        <div className="ax-menu-item">File</div>
        <div className="ax-menu-item">Edit</div>
        <div className="ax-menu-item">Compute</div>
        <div className="ax-menu-item">Oracle</div>
        <div className="ax-menu-item">View</div>
        <div className="ax-menu-item">Help</div>
        <div className="flex-1" />
        <div className="flex items-center gap-3 mono text-[11px]" style={{ color: "var(--ax-text-mute)" }}>
          <span data-testid="sys-info">
            DEVICE:{" "}
            <span style={{ color: sysInfo?.cuda_available ? "var(--ax-green)" : "var(--ax-amber)" }}>
              {sysInfo ? sysInfo.device.toUpperCase() : "—"}
            </span>
          </span>
          <span>TORCH {sysInfo?.torch_version || "—"}</span>
          <span>
            SLOTS{" "}
            <span style={{ color: "var(--ax-cyan)" }}>
              {sysInfo ? `${sysInfo.active_jobs}/${sysInfo.max_concurrency}` : "—"}
            </span>
          </span>
          <span data-testid="qdrant-indicator">
            QDRANT{" "}
            <span
              style={{
                color:
                  sysInfo?.qdrant?.status === "ok"
                    ? "var(--ax-green)"
                    : sysInfo?.qdrant?.status === "unconfigured"
                    ? "var(--ax-text-mute)"
                    : "var(--ax-red)",
              }}
            >
              {sysInfo?.qdrant?.status?.toUpperCase() || "—"}
            </span>{" "}
            <span style={{ color: "var(--ax-cyan)" }}>
              {sysInfo?.qdrant?.point_count ?? 0}v
            </span>
          </span>
          <span data-testid="cognition-indicator">
            COGN{" "}
            <span
              style={{
                color: sysInfo?.cognition?.trained ? "var(--ax-green)" : "var(--ax-text-mute)",
              }}
            >
              {sysInfo?.cognition?.trained ? "ON" : "OFF"}
            </span>{" "}
            <span style={{ color: "var(--ax-cyan)" }}>
              {sysInfo?.cognition?.trained_corpus_size ?? 0}/{sysInfo?.cognition?.corpus_size ?? 0}
            </span>
          </span>
          <a
            href={`${API}/investor/packet`}
            className="ax-tool cyan"
            style={{ height: 22, padding: "0 10px", textDecoration: "none" }}
            data-testid="investor-packet-btn"
          >
            ↓ INVESTOR PACKET
          </a>
        </div>
      </div>

      {/* TOOLBAR */}
      {workspace === "workbench" && (
      <div className="flex items-center gap-2 px-3 py-2" style={{ borderBottom: "1px solid var(--ax-border)", background: "#0c1218" }}>
        <button
          className={`ax-tool ${tool === "draw" ? "active" : ""}`}
          onClick={() => setTool("draw")}
          data-testid="tool-draw"
        >
          ▣ DRAW
        </button>
        <button
          className={`ax-tool ${tool === "erase" ? "active" : ""}`}
          onClick={() => setTool("erase")}
          data-testid="tool-erase"
        >
          ▢ ERASE
        </button>
        <button className="ax-tool" onClick={clearTarget} data-testid="tool-clear">
          ✕ CLEAR
        </button>
        <button className="ax-tool" onClick={invertTarget} data-testid="tool-invert">
          ⇄ INVERT
        </button>

        <div className="ax-divider" />

        <span className="mono text-[10px]" style={{ color: "var(--ax-text-mute)" }}>
          PRESET
        </span>
        {presets.map((p) => (
          <button
            key={p.id}
            className="ax-tool"
            onClick={() => loadPreset(p)}
            data-testid={`preset-${p.id}`}
          >
            {p.label}
          </button>
        ))}

        <div className="ax-divider" />

        <button className="ax-tool" onClick={() => setZoom((z) => Math.max(0.5, z - 0.1))} data-testid="zoom-out">
          −
        </button>
        <span className="mono text-[11px]" style={{ color: "var(--ax-text-dim)", minWidth: 42, textAlign: "center" }}>
          {Math.round(zoom * 100)}%
        </span>
        <button className="ax-tool" onClick={() => setZoom((z) => Math.min(2.5, z + 0.1))} data-testid="zoom-in">
          +
        </button>

        <div className="flex-1" />

        <button className="ax-tool primary" onClick={runOptimization} data-testid="run-btn">
          ▶ EXECUTE NASH EQUILIBRIUM
        </button>
      </div>
      )}

      {/* MAIN WORKSPACE */}
      {workspace === "proof" ? (
        <ProofPanel log={log} />
      ) : workspace === "cognition" ? (
        <CognitionPanel log={log} />
      ) : (
      <div className="flex flex-1 min-h-0">
        {/* LEFT — LAYERS / TARGET */}
        <div className="flex flex-col gap-2 p-2" style={{ width: 280, borderRight: "1px solid var(--ax-border)" }}>
          <div className="ax-panel">
            <div className="ax-panel-head">
              <span>
                <span className="dot" />
                LAYERS
              </span>
            </div>
            <div className="p-2 flex flex-col gap-1">
              <LayerRow
                color="var(--ax-amber)"
                name="01 · TARGET LAYOUT"
                active
                meta={`${params.rows}×${params.cols}`}
              />
              <LayerRow
                color="var(--ax-amber-2)"
                name="02 · OPTIMIZED MASK"
                muted={!selectedJob?.optimized_mask}
                meta={selectedJob?.optimized_mask ? "READY" : "—"}
                onClick={() => setView("mask")}
                selected={view === "mask"}
              />
              <LayerRow
                color="var(--ax-cyan)"
                name="03 · WAFER PRINT (ψ)"
                muted={!selectedJob?.printed_wafer}
                meta={selectedJob?.printed_wafer ? "READY" : "—"}
                onClick={() => setView("wafer")}
                selected={view === "wafer"}
              />
              <LayerRow
                color="var(--ax-red)"
                name="04 · MANHATTAN PENALTY"
                muted={!selectedJob?.penalty_map}
                meta={selectedJob?.penalty_map ? "READY" : "—"}
                onClick={() => setView("heat")}
                selected={view === "heat"}
              />
            </div>
          </div>

          <OraclePanel oracle={oracle} onUpdate={updateOracle} onReset={resetOracle} />

          <SimilarMasksPanel
            targetLayout={target}
            onWarmStart={(m) => {
              log({
                k: ts(),
                t: "status",
                msg: `Warm-start hint: ${m.job_id} sim=${(m.score * 100).toFixed(1)}% · L2=${m.l2_yield_loss}. Loading its target as new base…`,
              });
              if (m.job_id) {
                axios
                  .get(`${API}/jobs/${m.job_id}`)
                  .then((r) => {
                    if (r.data.target_layout) {
                      const tl = r.data.target_layout;
                      setParams((p) => ({ ...p, rows: tl.length, cols: tl[0].length }));
                      setTimeout(() => setTarget(tl), 0);
                    }
                  })
                  .catch((e) => {
                    log({
                      k: ts(),
                      t: "err",
                      msg: `Warm-start unavailable — source job missing (${e.response?.status || e.message})`,
                    });
                  });
              }
            }}
          />
        </div>

        {/* CENTER — DUAL CANVAS */}
        <div className="flex flex-col flex-1 min-w-0 gap-2 p-2">
          <div className="flex gap-2 flex-1 min-h-0">
            <div className="flex flex-col flex-1 ax-panel min-w-0">
              <div className="ax-panel-head">
                <span>
                  <span className="dot" />
                  TARGET LAYOUT — EDITOR
                </span>
                <span className="mono" style={{ color: "var(--ax-text-mute)" }}>
                  λ={params.wavelength_nm}nm · D={params.dose_mj}mJ
                </span>
              </div>
              <GridCanvas
                data={target}
                mode="edit"
                tool={tool}
                onChange={setTarget}
                zoom={zoom}
                testId="target-canvas"
              />
            </div>

            <div className="flex flex-col flex-1 ax-panel min-w-0">
              <div className="ax-panel-head">
                <span>
                  <span className={`dot ${view === "wafer" ? "cyan" : view === "heat" ? "red" : ""}`} />
                  {view === "wafer"
                    ? "WAFER PRINT (ψ_clean)"
                    : view === "heat"
                    ? "MANHATTAN PENALTY MAP"
                    : "OPTIMIZED ILT MASK"}
                </span>
                <div className="flex gap-1">
                  <button
                    className={`ax-tool ${view === "mask" ? "active" : ""}`}
                    style={{ height: 22, padding: "0 8px" }}
                    onClick={() => setView("mask")}
                    data-testid="view-mask-btn"
                  >
                    MASK
                  </button>
                  <button
                    className={`ax-tool ${view === "wafer" ? "active" : ""}`}
                    style={{ height: 22, padding: "0 8px" }}
                    onClick={() => setView("wafer")}
                    data-testid="view-wafer-btn"
                  >
                    WAFER
                  </button>
                  <button
                    className={`ax-tool ${view === "heat" ? "active" : ""}`}
                    style={{ height: 22, padding: "0 8px" }}
                    onClick={() => setView("heat")}
                    data-testid="view-heat-btn"
                  >
                    PENALTY
                  </button>
                </div>
              </div>
              {resultGrid ? (
                <GridCanvas data={resultGrid} mode={resultMode} zoom={zoom} testId="result-canvas" />
              ) : (
                <div className="ax-frame flex-1 flex items-center justify-center p-3">
                  <span className="corner tl" /><span className="corner tr" /><span className="corner bl" /><span className="corner br" />
                  <div className="text-center mono" style={{ color: "var(--ax-text-mute)" }}>
                    <div style={{ fontSize: 11, letterSpacing: "0.15em" }}>NO SOLUTION LOADED</div>
                    <div style={{ fontSize: 10, marginTop: 6 }}>Submit a job, or select one from the queue below.</div>
                  </div>
                </div>
              )}
            </div>
          </div>

          {/* TELEMETRY + METRICS */}
          <div className="flex gap-2" style={{ height: 220 }}>
            <div className="ax-panel flex flex-col flex-1 min-w-0">
              <div className="ax-panel-head">
                <span>
                  <span className="dot cyan" />
                  KRONOS TELEMETRY STREAM
                </span>
                <span className="mono" style={{ color: "var(--ax-text-mute)" }}>
                  {stream.length} events
                </span>
              </div>
              <div className="ax-stream flex-1" ref={streamRef} data-testid="telemetry-stream">
                {stream.length === 0 && (
                  <div style={{ color: "var(--ax-text-mute)" }}>
                    [idle] Waiting for telemetry... Submit a job to start the live feed.
                  </div>
                )}
                {stream.map((e, i) => (
                  <div key={i}>
                    <span className="ts">[{e.k}]</span>{" "}
                    <span className={e.t === "ok" ? "ok" : e.t === "err" ? "err" : "k"}>{e.t.toUpperCase()}</span>{" "}
                    <span className="v">{e.msg}</span>
                  </div>
                ))}
              </div>
            </div>

            <div className="ax-panel flex flex-col" style={{ width: 360 }}>
              <div className="ax-panel-head">
                <span>
                  <span className="dot green" />
                  CONVERGENCE METRICS
                </span>
              </div>
              <div className="flex-1 p-3 mono text-[11px] flex flex-col gap-2" data-testid="metrics-panel">
                <MetricRow
                  label="L2 YIELD LOSS"
                  value={selectedJob?.l2_yield_loss?.toFixed?.(6) ?? "—"}
                  color="var(--ax-amber)"
                />
                <MetricRow
                  label="MANHATTAN PENALTY"
                  value={selectedJob?.manhattan_penalty?.toFixed?.(4) ?? "—"}
                  color="var(--ax-red)"
                />
                {selectedJob &&
                  selectedJob.manhattan_penalty !== undefined &&
                  selectedJob.manhattan_penalty < 0.01 && (
                    <div
                      className="mono text-[10px] px-2 py-1 rounded"
                      data-testid="manhattan-hint"
                      style={{
                        color: "var(--ax-amber-2)",
                        background: "rgba(255,176,32,0.06)",
                        border: "1px solid rgba(255,176,32,0.25)",
                        lineHeight: 1.5,
                      }}
                    >
                      <strong style={{ color: "var(--ax-amber)" }}>ⓘ EXPECTED:</strong> Manhattan
                      penalty ramps via τ=(t/T)². At {selectedJob?.params?.time_steps ?? "—"} steps
                      the early-stage value is intentionally near-zero — Player 2 only begins
                      enforcing rectilinear geometry late in the schedule. Increase{" "}
                      <span style={{ color: "var(--ax-cyan)" }}>TIME STEPS</span> for stronger VSB
                      printability.
                    </div>
                  )}
                <MetricRow
                  label="COMPUTE TIME"
                  value={selectedJob?.compute_time_sec ? `${selectedJob.compute_time_sec}s` : "—"}
                  color="var(--ax-cyan)"
                />
                <MetricRow
                  label="GRID"
                  value={selectedJob ? `${selectedJob.params.grid[0]}×${selectedJob.params.grid[1]}` : "—"}
                />
                <MetricRow
                  label="STEPS"
                  value={selectedJob?.params?.time_steps ?? "—"}
                />
                {hist.length > 0 && <HistoryChart history={hist} />}
              </div>
            </div>
          </div>

          {/* JOB QUEUE */}
          <div className="ax-panel flex flex-col" style={{ height: 220 }}>
            <div className="ax-panel-head">
              <span>
                <span className="dot" />
                JOB QUEUE
              </span>
              <div className="flex gap-2">
                <button
                  className="ax-tool"
                  style={{ height: 22, padding: "0 10px" }}
                  onClick={refreshJobs}
                  data-testid="refresh-jobs-btn"
                >
                  ↻ REFRESH
                </button>
                <button
                  className="ax-tool"
                  style={{ height: 22, padding: "0 10px" }}
                  onClick={clearAllJobs}
                  data-testid="purge-jobs-btn"
                >
                  ✕ PURGE
                </button>
              </div>
            </div>
            <JobTable
              jobs={jobs}
              selected={selectedJobId}
              onSelect={setSelectedJobId}
              onDelete={deleteJob}
            />
          </div>
        </div>

        {/* RIGHT — PARAMETERS */}
        <div style={{ width: 320, borderLeft: "1px solid var(--ax-border)" }}>
          <ParamsPanel params={params} setParams={setParams} />
        </div>
      </div>
      )}

      {/* STATUS BAR */}
      <div
        className="flex items-center px-3 py-1 mono text-[10px]"
        style={{ borderTop: "1px solid var(--ax-border)", background: "#0a0e13", color: "var(--ax-text-mute)" }}
      >
        <span>READY</span>
        <div className="ax-divider" />
        <span>TOOL: <span style={{ color: "var(--ax-amber)" }}>{tool.toUpperCase()}</span></span>
        <div className="ax-divider" />
        <span>VIEW: <span style={{ color: "var(--ax-cyan)" }}>{view.toUpperCase()}</span></span>
        <div className="ax-divider" />
        <span>JOBS: {jobs.length}</span>
        <div className="flex-1" />
        <span>AXON-LIT © COSMOLOGICAL GAME THEORY ENGINE</span>
      </div>
    </div>
  );
}

function LayerRow({ color, name, meta, active, muted, selected, onClick }) {
  return (
    <div
      onClick={onClick}
      style={{
        display: "flex",
        alignItems: "center",
        gap: 8,
        padding: "6px 8px",
        borderRadius: 3,
        cursor: onClick ? "pointer" : "default",
        background: selected ? "rgba(255,176,32,0.08)" : "transparent",
        border: selected ? "1px solid rgba(255,176,32,0.3)" : "1px solid transparent",
        opacity: muted ? 0.45 : 1,
      }}
    >
      <span
        style={{
          width: 10,
          height: 10,
          background: color,
          borderRadius: 2,
          boxShadow: active ? `0 0 8px ${color}` : "none",
        }}
      />
      <span className="mono text-[11px]" style={{ flex: 1, color: "var(--ax-text)" }}>
        {name}
      </span>
      <span className="mono text-[10px]" style={{ color: "var(--ax-text-mute)" }}>
        {meta}
      </span>
    </div>
  );
}

function MetricRow({ label, value, color }) {
  return (
    <div className="flex items-center justify-between">
      <span style={{ color: "var(--ax-text-mute)", letterSpacing: "0.1em" }}>{label}</span>
      <span style={{ color: color || "var(--ax-text)" }}>{value}</span>
    </div>
  );
}

function HistoryChart({ history }) {
  const maxL2 = Math.max(...history.map((h) => h.l2_yield_loss), 1e-9);
  const maxMP = Math.max(...history.map((h) => h.manhattan_penalty), 1e-9);
  const W = 320;
  const H = 70;
  const stepX = W / Math.max(history.length - 1, 1);
  const ptsL2 = history.map((h, i) => `${i * stepX},${H - (h.l2_yield_loss / maxL2) * H}`).join(" ");
  const ptsMP = history.map((h, i) => `${i * stepX},${H - (h.manhattan_penalty / maxMP) * H}`).join(" ");
  return (
    <div style={{ marginTop: 6 }}>
      <div className="mono text-[10px]" style={{ color: "var(--ax-text-mute)", letterSpacing: "0.1em", marginBottom: 4 }}>
        NASH EQUILIBRIUM TRAJECTORY
      </div>
      <svg width="100%" viewBox={`0 0 ${W} ${H}`} style={{ background: "#07090d", border: "1px solid var(--ax-border)" }}>
        <polyline fill="none" stroke="var(--ax-amber)" strokeWidth="1.2" points={ptsL2} />
        <polyline fill="none" stroke="var(--ax-red)" strokeWidth="1.2" points={ptsMP} />
      </svg>
      <div className="flex gap-3 mt-1 text-[10px] mono" style={{ color: "var(--ax-text-mute)" }}>
        <span style={{ color: "var(--ax-amber)" }}>● L2 YIELD</span>
        <span style={{ color: "var(--ax-red)" }}>● MANHATTAN</span>
      </div>
    </div>
  );
}
