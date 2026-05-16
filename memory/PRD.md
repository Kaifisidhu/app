# AXON-LIT HPC Nexus — Product Requirements Document

## Original Problem Statement
Build a SaaS implementation of the AXON-LIT architecture: a Cosmological Game
Theory engine for sub-2nm Inverse Lithography Technology (ILT). The user
explicitly asked for **all features** (install + test) plus a
**professional AutoCAD/Revit-style dashboard with all options and data visible**.

## Architecture
**Backend** — FastAPI + PyTorch (CPU 2.8.0+cpu) + MongoDB (Motor)
- `backend/axon_math.py` — `AxonLitCore` differentiable manifold
  (cosmological disentanglement + Manhattan penalty + penalty heatmap).
- `backend/axon_kronos.py` — `AxonKronosGameTheory.execute_nash_equilibrium`
  two-player Adam minimax with telemetry callback.
- `backend/axon_oracle.py` — `AxonInformationOracle` Shannon entropy +
  KL divergence prior updater.
- `backend/server.py` — all routes mounted under `/api`:
  - `GET /api/` · `GET /api/system/info` · `GET /api/presets`
  - `POST /api/jobs/submit` · `GET /api/jobs` · `GET /api/jobs/{id}`
  - `DELETE /api/jobs/{id}` · `DELETE /api/jobs`
  - `GET/POST /api/oracle/state|update|reset`
  - `WS /api/jobs/{id}/ws` — live KRONOS telemetry stream
- MongoDB persistence for jobs (id, params, target_layout, mask, wafer,
  penalty_map, history).

**Frontend** — React 19 + Tailwind + custom CAD/IDE theme
- `App.js` — multi-panel workspace (top bar + toolbar + 3-pane workspace
  + telemetry/metrics + job queue + status bar).
- `components/GridCanvas.jsx` — canvas editor / viewer with drafting grid,
  hover crosshair, X/Y coord readout, multi-mode rendering
  (mask amber / wafer cyan / penalty heat / edit).
- `components/ParamsPanel.jsx` — Optics, Grid Geometry, KRONOS scheduler.
- `components/OraclePanel.jsx` — KL divergence widget with bar histogram.
- `components/JobTable.jsx` — sortable job queue.

**Reference Repo** — `/app/AXON-LIT/` contains the original 6 GitHub-ready
files (README, requirements.txt, axon_math, axon_kronos, axon_oracle,
axon_nexus) for the NVIDIA / VC pitch.

## What's Been Implemented (2026-01)
- All 4 pillars wired end-to-end (cosmological disentanglement, Manhattan
  penalty, KRONOS Nash equilibrium scheduler, Information Oracle).
- Real-time WebSocket telemetry per job (status / step / complete / end).
- Professional AutoCAD/Revit-style dashboard: app bar with system telemetry
  (DEVICE / TORCH / SLOTS), toolbar (DRAW / ERASE / CLEAR / INVERT + 4
  foundry presets + zoom), layers panel, dual canvas (target editor ↔ result
  viewer with MASK/WAFER/PENALTY toggle), KRONOS telemetry stream, live
  convergence trajectory SVG chart, convergence metrics, MongoDB-backed job
  queue, Oracle KL panel, status bar.
- 4 industrial preset layouts: SRAM 6T cell, dense via array, line/space
  grating, A10 contact grid.
- 100% test coverage (18/18 backend pytest + full frontend playwright).

## Core Requirements (static)
- All API routes prefixed with `/api` (Kubernetes ingress).
- Frontend uses `REACT_APP_BACKEND_URL`; backend uses `MONGO_URL`/`DB_NAME`.
- CPU-only PyTorch (preview cluster); GPU semaphore caps concurrency at 2.
- Grid size capped at 80×80 (6400 cells) in preview.

## Prioritized Backlog
- **P1** — Manhattan penalty UI hint when value rounds to 0 at very low steps.
- **P1** — Send a WS `{type:'aborted'}` when a job is deleted mid-flight,
  so attached clients close immediately.
- **P2** — Replace `GPU_SEMAPHORE._value` with a public counter.
- **P2** — `asyncio.Lock` around the `ORACLE` singleton if scaled to multi-worker.
- **P2** — Cap telemetry stream array length client-side (currently 400).
- **P3** — GDSII / OASIS export of optimized mask.
- **P3** — Multi-tenant auth (Emergent Google OAuth) for foundry customers.
- **P3** — Cloud preprint scraper that feeds the Oracle automatically.

## Next Action Items
1. Awaiting user feedback on dashboard.
2. Optional: implement P1 items (UX polish on Manhattan/WS abort).
3. Optional: GDSII export so masks are directly consumable by VSB e-beam fabs.
