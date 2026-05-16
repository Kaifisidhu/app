import React, { useEffect, useRef, useState } from "react";

/**
 * GridCanvas
 * Renders / edits a 2D grid (rows x cols) of floats [0,1].
 *
 * mode:
 *  - "edit"       : click + drag to paint with the active tool
 *  - "view-mask"  : shows mask in amber
 *  - "view-wafer" : shows wafer print in cyan
 *  - "view-heat"  : shows penalty map in red→yellow heat
 *
 * tool: "draw" | "erase"
 */
export default function GridCanvas({
  data,
  mode = "edit",
  tool = "draw",
  brushSize = 1,
  onChange,
  showGrid = true,
  showAxes = true,
  zoom = 1,
  testId,
}) {
  const canvasRef = useRef(null);
  const wrapRef = useRef(null);
  const [hover, setHover] = useState(null);
  const [drawing, setDrawing] = useState(false);
  const rows = data?.length || 0;
  const cols = data?.[0]?.length || 0;

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || rows === 0 || cols === 0) return;

    const dpr = window.devicePixelRatio || 1;
    const wrap = wrapRef.current;
    const baseW = Math.min(wrap.clientWidth, wrap.clientHeight * (cols / rows));
    const baseH = baseW * (rows / cols);
    const cssW = Math.max(40, baseW * zoom);
    const cssH = Math.max(40, baseH * zoom);

    canvas.style.width = `${cssW}px`;
    canvas.style.height = `${cssH}px`;
    canvas.width = Math.floor(cssW * dpr);
    canvas.height = Math.floor(cssH * dpr);

    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, cssW, cssH);

    // Background (deep technical drafting)
    ctx.fillStyle = "#06090d";
    ctx.fillRect(0, 0, cssW, cssH);

    const cellW = cssW / cols;
    const cellH = cssH / rows;

    // Cells
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const v = data[r][c] || 0;
        if (v > 0.02) {
          ctx.fillStyle = colorFor(mode, v);
          ctx.fillRect(c * cellW, r * cellH, cellW + 0.5, cellH + 0.5);
        }
      }
    }

    // Drafting grid
    if (showGrid) {
      ctx.strokeStyle = "rgba(255,255,255,0.04)";
      ctx.lineWidth = 1;
      for (let c = 0; c <= cols; c++) {
        ctx.beginPath();
        ctx.moveTo(c * cellW + 0.5, 0);
        ctx.lineTo(c * cellW + 0.5, cssH);
        ctx.stroke();
      }
      for (let r = 0; r <= rows; r++) {
        ctx.beginPath();
        ctx.moveTo(0, r * cellH + 0.5);
        ctx.lineTo(cssW, r * cellH + 0.5);
        ctx.stroke();
      }
      // Major rules every 5
      ctx.strokeStyle = "rgba(56,214,255,0.10)";
      for (let c = 0; c <= cols; c += 5) {
        ctx.beginPath();
        ctx.moveTo(c * cellW + 0.5, 0);
        ctx.lineTo(c * cellW + 0.5, cssH);
        ctx.stroke();
      }
      for (let r = 0; r <= rows; r += 5) {
        ctx.beginPath();
        ctx.moveTo(0, r * cellH + 0.5);
        ctx.lineTo(cssW, r * cellH + 0.5);
        ctx.stroke();
      }
    }

    // Hover crosshair
    if (hover && mode === "edit") {
      const { r, c } = hover;
      ctx.strokeStyle = "rgba(255,176,32,0.7)";
      ctx.lineWidth = 1;
      ctx.strokeRect(c * cellW, r * cellH, cellW, cellH);
      ctx.strokeStyle = "rgba(255,176,32,0.25)";
      ctx.beginPath();
      ctx.moveTo(0, r * cellH + cellH / 2);
      ctx.lineTo(cssW, r * cellH + cellH / 2);
      ctx.moveTo(c * cellW + cellW / 2, 0);
      ctx.lineTo(c * cellW + cellW / 2, cssH);
      ctx.stroke();
    }

    // Axes labels
    if (showAxes && cssW > 80) {
      ctx.fillStyle = "rgba(140,160,180,0.5)";
      ctx.font = "10px JetBrains Mono, monospace";
      ctx.fillText(`${cols} × ${rows} cells`, 8, cssH - 8);
    }
  }, [data, rows, cols, hover, mode, showGrid, showAxes, zoom]);

  const handlePos = (e) => {
    const canvas = canvasRef.current;
    if (!canvas) return null;
    const rect = canvas.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const y = e.clientY - rect.top;
    const c = Math.floor((x / rect.width) * cols);
    const r = Math.floor((y / rect.height) * rows);
    if (r < 0 || r >= rows || c < 0 || c >= cols) return null;
    return { r, c };
  };

  const paint = (r, c) => {
    if (!onChange) return;
    const v = tool === "erase" ? 0 : 1;
    const half = Math.floor(brushSize / 2);
    const next = data.map((row) => row.slice());
    for (let dr = -half; dr <= half; dr++) {
      for (let dc = -half; dc <= half; dc++) {
        const rr = r + dr;
        const cc = c + dc;
        if (rr >= 0 && rr < rows && cc >= 0 && cc < cols) next[rr][cc] = v;
      }
    }
    onChange(next);
  };

  return (
    <div ref={wrapRef} className="ax-frame flex-1 flex items-center justify-center overflow-auto p-3 relative" data-testid={testId}>
      <span className="corner tl" />
      <span className="corner tr" />
      <span className="corner bl" />
      <span className="corner br" />
      <canvas
        ref={canvasRef}
        className={mode === "edit" ? "cursor-crosshair" : ""}
        onMouseMove={(e) => {
          const p = handlePos(e);
          setHover(p);
          if (drawing && p && mode === "edit") paint(p.r, p.c);
        }}
        onMouseLeave={() => {
          setHover(null);
          setDrawing(false);
        }}
        onMouseDown={(e) => {
          if (mode !== "edit") return;
          setDrawing(true);
          const p = handlePos(e);
          if (p) paint(p.r, p.c);
        }}
        onMouseUp={() => setDrawing(false)}
      />
      {hover && (
        <div className="ax-coord">
          X:{String(hover.c).padStart(3, "0")} Y:{String(hover.r).padStart(3, "0")}
          {data?.[hover.r]?.[hover.c] !== undefined &&
            ` | ψ:${Number(data[hover.r][hover.c]).toFixed(3)}`}
        </div>
      )}
      <div className="ax-label-strip">
        <span>
          <strong>MODE</strong> {mode.toUpperCase()}
        </span>
        <span>
          <strong>GRID</strong> {rows}×{cols}
        </span>
        <span>
          <strong>ZOOM</strong> {Math.round(zoom * 100)}%
        </span>
      </div>
    </div>
  );
}

function colorFor(mode, v) {
  const a = Math.min(1, Math.max(0, v));
  if (mode === "view-wafer") {
    // cyan plasma
    const g = Math.floor(140 + 100 * a);
    const b = Math.floor(180 + 75 * a);
    return `rgba(56, ${g}, ${b}, ${0.3 + 0.7 * a})`;
  }
  if (mode === "view-heat") {
    // red/orange penalty heatmap
    const r = Math.floor(180 + 75 * a);
    const g = Math.floor(60 + 140 * (1 - a));
    return `rgba(${r}, ${g}, 40, ${0.25 + 0.7 * a})`;
  }
  // mask + edit → amber
  const r = Math.floor(255 * a);
  const g = Math.floor(176 * a);
  const b = Math.floor(32 * a);
  return `rgba(${r}, ${g}, ${b}, ${0.35 + 0.65 * a})`;
}
