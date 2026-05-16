# AXON-LIT HPC Nexus — Product Requirements Document

## Original Problem Statement
SaaS implementation of the AXON-LIT Cosmological Game Theory engine for
sub-2nm Inverse Lithography Technology (ILT). User asked for (cumulatively):
1. Full SaaS with all features installed + tested.
2. AutoCAD/Revit-style professional dashboard.
3. Formal mathematical proofs + empirical benchmark wired into the product.
4. Qdrant Cloud vector DB integration for Mask Similarity Recall.

## Architecture

### Backend — FastAPI + PyTorch 2.8.0+cpu + MongoDB + Qdrant Cloud
- `axon_math.py` — `AxonLitCore` differentiable manifold.
- `axon_kronos.py` — `AxonKronosGameTheory` Nash minimax with telemetry.
- `axon_oracle.py` — `AxonInformationOracle` Shannon entropy + KL divergence.
- `axon_benchmark.py` — `AxonBenchmarkEngine` (cross-target Pareto generator).
- `axon_qdrant.py` — `AxonQdrant` async wrapper: deterministic 256-d embedding
  (16×16 bilinear, centered + L2-norm), idempotent collection creation
  (cosine, 256-d), upsert/search/delete, graceful 503 on cluster failure.
- `server.py` — all routes under `/api`:
  - **Jobs**: submit / list / get / delete / purge
  - **WS Telemetry**: `WS /api/jobs/{id}/ws` with `{status, step, complete, aborted, end}`
  - **Oracle**: state / update / reset
  - **Presets**: 4 foundry layouts (SRAM 6T, via array, line/space, A10 contact)
  - **Benchmark/Proof**: run / list / get / csv
  - **Whitepaper**: `GET /api/whitepaper`
  - **Qdrant**: `GET /api/qdrant/health`, `POST /api/qdrant/search`, `POST /api/qdrant/reindex`
  - **Investor Packet**: `GET /api/investor/packet` → zip with whitepaper +
    pareto CSV + latest job snapshot + manifest
  - **System**: `GET /api/system/info` (now includes qdrant status & point count)

### Frontend — React 19 + Tailwind + custom CAD/IDE theme
- **App bar:** Device / Torch / Slots / **Qdrant indicator (status + vector count)** /
  **↓ Investor Packet** download button.
- **WORKBENCH tab:** dual canvas + KRONOS telemetry + convergence metrics +
  Oracle panel + **Similar Prior Solutions panel (Qdrant recall + warm-start)** +
  job queue + status bar.
- **PROOF tab:** Pareto-frontier scatter + L2/Manhattan trajectory + proof
  metrics + proof archive + KaTeX-rendered whitepaper.

### Pitch / GitHub artifacts at `/app/AXON-LIT/`
- `README.md`, `requirements.txt`, `axon_math.py`, `axon_kronos.py`,
  `axon_oracle.py`, `axon_nexus.py`
- `prove_axon.py` — headless benchmark CLI
- `WHITEPAPER.md` — formal proofs
- `axon_pareto_proof.csv` — pre-generated 50×50/300-step dataset

## Implementation Timeline
- **Iter 1** — MVP: 4 pillars + CAD UI + WS telemetry. 18/18 backend ✅
- **Iter 2** — P1 polish: WS aborted-signal + Manhattan UX hint. ✅
- **Iter 3** — PROOF pillar (benchmark API + whitepaper + KaTeX). 27/27 ✅
- **Iter 4 (current)** — Qdrant Cloud integration:
  - `axon_qdrant.py` with deterministic 256-d cosine embeddings.
  - Auto-upsert on every COMPLETED job; auto-delete on job delete.
  - `POST /api/qdrant/search` + Similar Prior Solutions panel with warm-start.
  - Qdrant health indicator + `GET /api/investor/packet` zip.
  - Bugs found+fixed mid-iteration: bulk purge orphan vectors (collection
    drop+recreate), warm-start 404 React overlay (axios .catch).
  - 38/38 backend + 5/5 acceptance bullets ✅

## Core Requirements (static)
- All API routes prefixed with `/api`.
- Frontend uses `REACT_APP_BACKEND_URL`; backend uses MongoDB + Qdrant Cloud
  via `QDRANT_URL`/`QDRANT_API_KEY`/`QDRANT_COLLECTION` env vars.
- CPU-only PyTorch (preview cluster); GPU semaphore caps job concurrency at 2.
- Grid size capped at 80×80; benchmark target_size 20-80 / steps 50-600.
- Qdrant collection: 256-d, cosine distance, point IDs = UUIDv5(job_id).
- Embedding: 16×16 bilinear resample → flatten → center → L2-normalise.

## Prioritized Backlog
- **P1** — AXON-Q quantum module (PennyLane QAOA + cuQuantum). Awaiting
  user green-light on plan.
- **P2** — Clamp/label "NO MATCH" for matches with cosine < 0.2 in the UI.
- **P2** — `POST /api/qdrant/reindex` should batch (100 points/upsert) and
  return 202 for >1k jobs.
- **P2** — Cache whitepaper / readme / prove_axon.py in memory for
  `/api/investor/packet`.
- **P2** — Throttle `POST /api/benchmark/run` via semaphore.
- **P2** — Frontend AbortController on ProofPanel unmount.
- **P3** — Multi-tenant Emergent Google OAuth.
- **P3** — GDSII / OASIS mask export.
- **P3** — Cloud preprint scraper feeding the Oracle automatically.
- **P3** — `score_threshold` parameter on `/api/qdrant/search`.

## Next Action Items
1. AXON-Q quantum pillar (next user-confirmed iteration).
2. Optional P2 polish from the iter-4 review comments.
