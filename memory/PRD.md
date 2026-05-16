# AXON-LIT HPC Nexus — Product Requirements Document

## Original Problem Statement
SaaS implementation of the AXON-LIT Cosmological Game Theory engine for
sub-2nm Inverse Lithography Technology (ILT). User asked for:
1. Full SaaS with all features installed + tested.
2. AutoCAD/Revit-style professional dashboard.
3. (Follow-up) Formal mathematical proofs + empirical benchmark
   (`prove_axon.py`) wired into the product for VC / NVIDIA pitch.

## Architecture

### Backend — FastAPI + PyTorch 2.8.0+cpu + MongoDB
- `axon_math.py` — `AxonLitCore` differentiable manifold (cosmological
  disentanglement + Manhattan penalty + heatmap).
- `axon_kronos.py` — `AxonKronosGameTheory.execute_nash_equilibrium`
  two-player Adam minimax with telemetry callback.
- `axon_oracle.py` — `AxonInformationOracle` Shannon entropy + KL divergence
  prior updater.
- `axon_benchmark.py` — `AxonBenchmarkEngine` (cross-target Pareto
  generator; mirror of `prove_axon.py`).
- `server.py` — all routes under `/api`:
  - **Jobs**: `POST /api/jobs/submit`, `GET/DELETE /api/jobs`, `GET/DELETE /api/jobs/{id}`
  - **WS Telemetry**: `WS /api/jobs/{id}/ws` with `{status, step, complete, aborted, end}` events
  - **Oracle**: `GET/POST /api/oracle/state|update|reset`
  - **Presets**: `GET /api/presets` (SRAM 6T, via array, line/space, A10 contact)
  - **Benchmark/Proof**: `POST /api/benchmark/run`, `GET /api/benchmark`,
    `GET /api/benchmark/{id}`, `GET /api/benchmark/{id}/csv`
  - **Whitepaper**: `GET /api/whitepaper`
  - **System**: `GET /api/system/info`

### Frontend — React 19 + Tailwind + custom CAD/IDE theme (JetBrains Mono + IBM Plex Sans)
- **WORKBENCH tab**: top bar + toolbar (DRAW/ERASE/CLEAR/INVERT + 4 presets + zoom),
  layers, dual canvas (target editor ↔ result viewer with MASK/WAFER/PENALTY toggle),
  KRONOS telemetry stream, live SVG convergence trajectory, convergence metrics with
  Manhattan UX hint, MongoDB-backed job queue, Oracle KL panel, status bar.
- **PROOF tab** (new): empirical proof controls (target_size, time_steps,
  EXECUTE + download CSV), live Pareto-frontier scatter (color by τ(t)),
  L2/Manhattan dual-line trajectory, proof metrics card (L2 reduction etc.),
  proof archive table with per-row CSV link, KaTeX-rendered formal whitepaper
  with all 3 proofs (Stochastic Disentanglement, Manhattan Convergence,
  KRONOS Nash Equilibrium).

### Pitch / GitHub artifacts at `/app/AXON-LIT/`
- `README.md`, `requirements.txt`, `axon_math.py`, `axon_kronos.py`,
  `axon_oracle.py`, `axon_nexus.py`
- `prove_axon.py` — headless benchmark CLI
- `WHITEPAPER.md` — formal proofs (KaTeX-renderable in the live UI)
- `axon_pareto_proof.csv` — pre-generated 50×50/300-step Pareto dataset
  (L2 0.231846 → 0.018515 = 12× yield reduction, Manhattan plateau ≈ 21)

## Implementation Timeline
- **Iter 1 (2026-01)** — MVP: 4 pillars wired, WebSocket telemetry, MongoDB
  jobs, CAD-style frontend, 4 presets, Oracle panel.
  - Tests: 18/18 backend + full frontend pass.
- **Iter 2 (2026-01)** — P1 polish:
  - WS `{type:"aborted"}` on mid-flight job delete (no more 60s wait).
  - Inline Manhattan UX hint when penalty < 0.01.
- **Iter 3 (2026-01)** — PROOF pillar:
  - `AxonBenchmarkEngine` + 5 new endpoints + WHITEPAPER serving.
  - New PROOF workspace with Pareto/Trajectory charts, archive,
    CSV download, KaTeX whitepaper rendering.
  - Tests: 27/27 backend + 17/17 frontend acceptance bullets pass.

## Core Requirements (static)
- All API routes prefixed with `/api` (Kubernetes ingress).
- Frontend uses `REACT_APP_BACKEND_URL`; backend uses `MONGO_URL`/`DB_NAME`.
- CPU-only PyTorch (preview cluster); GPU semaphore caps job concurrency at 2.
- Grid size capped at 80×80; benchmark capped at target_size 20-80 and steps 50-600.

## Prioritized Backlog
- **P1** — AXON-Q quantum module (PennyLane/QAOA + cuQuantum hook), as a
  standalone `POST /api/quantum/fracture` endpoint with a QUANTUM workspace
  tab (circuit diagram + measurement histogram). Honest `lightning.qubit`
  fallback on CPU.
- **P1** — Throttle `POST /api/benchmark/run` with a semaphore (parity
  with the job runner).
- **P2** — Cache whitepaper markdown at startup.
- **P2** — Replace `GPU_SEMAPHORE._value` with a public counter.
- **P2** — Frontend AbortController on ProofPanel unmount.
- **P2** — `asyncio.Lock` around the ORACLE singleton.
- **P3** — GDSII / OASIS export of optimized mask.
- **P3** — Multi-tenant Emergent Google OAuth.
- **P3** — Cloud preprint scraper feeding the Oracle.
- **P3** — PDF export of the whitepaper.

## Next Action Items
1. Build AXON-Q quantum pillar (next user-confirmed iteration).
2. Optional: P1 benchmark semaphore.
