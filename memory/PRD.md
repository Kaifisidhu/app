# AXON-LIT HPC Nexus — Product Requirements Document

## Architecture (current)

### Backend — FastAPI + PyTorch 2.8.0+cpu + MongoDB + Qdrant Cloud
- `axon_math.py` — `AxonLitCore` differentiable manifold
- `axon_kronos.py` — `AxonKronosGameTheory` Nash minimax with telemetry
- `axon_oracle.py` — `AxonInformationOracle` Shannon entropy + KL divergence
- `axon_benchmark.py` — `AxonBenchmarkEngine` (Pareto generator)
- `axon_qdrant.py` — `AxonQdrant` async wrapper (256-d cosine recall)
- `axon_cognition.py` — `AxonCognition` + `TinyMaskCNN` (18,817 params, 32×32
  canonical). Continual-learning prior that warm-starts φ from the model's
  prediction; auto-retrains every 5 completed jobs.
- `server.py` — all routes under `/api`. Endpoints:
  - **Jobs:** submit / list / get / delete / purge + WS telemetry
  - **Oracle:** state / update / reset
  - **Presets:** 4 foundry layouts
  - **Benchmark / Proof:** run / list / get / csv + whitepaper
  - **Qdrant:** health / search / reindex (batched 100/upsert)
  - **Cognition:** state / retrain / toggle / reset
  - **Investor Packet:** zip leave-behind (whitepaper + CSV + snapshot)
  - **System info:** torch / cuda / slots / qdrant block / cognition block

### Frontend — React 19 + custom CAD/IDE theme
- App bar: device / torch / slots / Qdrant indicator / **Cognition indicator
  (COGN ON N/M)** / Investor Packet button
- **WORKBENCH tab:** dual canvas + telemetry + convergence + Oracle +
  Similar Prior Solutions (Qdrant + warm-start) + job queue
- **PROOF tab:** Pareto + trajectory + archive + KaTeX whitepaper
- **COGNITION tab:** retrain/toggle/reset controls + 60-epoch loss curve +
  warm-start-quality chart + training archive table

### GitHub artifacts at `/app/AXON-LIT/`
`README.md`, `requirements.txt`, `WHITEPAPER.md`, `prove_axon.py`,
`axon_pareto_proof.csv`, plus the 4 module sources.

## Implementation Timeline
- **Iter 1** — MVP 4 pillars + CAD UI + WS telemetry. 18/18 ✅
- **Iter 2** — WS aborted signal + Manhattan UX hint. ✅
- **Iter 3** — PROOF pillar + benchmark API + KaTeX whitepaper. 27/27 ✅
- **Iter 4** — Qdrant Cloud integration + Investor Packet zip. 38/38 ✅
  (2 mid-flight HIGH bugs found & fixed: orphan-vector purge + warm-start
  React overlay.)
- **Iter 5 (current)** — AXON-COGNITION continual learning + P2 polish:
  - TinyMaskCNN (18,817 params) trained on `target → optimized_mask` pairs
  - Warm-start φ on every new submit; auto-retrain every 5 jobs
  - COGNITION tab with loss curve / warm-start-quality / archive
  - `NO MATCH` clamp (cosine < 0.2) in SimilarMasksPanel
  - Batched `/api/qdrant/reindex` (100 points/upsert)
  - **46/46 backend + 7/7 frontend acceptance bullets ✅**
  - **Refused (security):** user requested connecting AXON-LIT to their home
    Wi-Fi via "internet tunnels" + uploaded screenshots containing their
    Wi-Fi password, MAC, IPv4, IPv6. Refused use of any credentials; advised
    user to rotate Wi-Fi password and explained why home-network ingress is
    both impossible from a SaaS pod and dangerous.

### Verified learning loop (live, this run)
- 4 cold-start jobs → average L2 ≈ 0.48
- Retrain on 4 samples → loss 0.183 → 0.109 (1.7× reduction in 60 epochs)
- 5th job warm-started → **L2 = 0.25** (≈48% better than the cold-start mean)

## Core Requirements (static)
- All routes prefixed with `/api`
- `MONGO_URL` / `DB_NAME`; `QDRANT_URL` / `QDRANT_API_KEY` / `QDRANT_COLLECTION`
- CPU-only PyTorch; job concurrency = 2
- Grid ≤ 80×80; benchmark target_size 20-80 / steps 50-600
- Cognition: TinyMaskCNN 18,817 params · 32×32 canonical · 60 epochs/run ·
  `RETRAIN_EVERY_N_JOBS=5` · `MIN_CORPUS_TO_TRAIN=3` · weights at
  `/app/backend/state/cognition.pt`

## Prioritized Backlog
- **P1** — AXON-Q quantum pillar (PennyLane QAOA + cuQuantum hook with
  `lightning.qubit` CPU fallback). User confirmed for **next session**.
- **P2** — Atomic single $set for `warm_started`/`warmstart_quality` +
  `status=COMPLETED` (close the race window).
- **P2** — Cap `train_history.loss_curve` storage (currently 60 floats per
  session × N sessions).
- **P2** — Indicator label clarity: `COGN ON · trained=N · corpus=M`.
- **P2** — `/api/cognition/reset` should also reset the auto-retrain counter.
- **P3** — Multi-tenant Emergent Google OAuth.
- **P3** — GDSII / OASIS mask export.
- **P3** — Cloud preprint scraper feeding the Oracle.
- **P3** — `score_threshold` parameter on `/api/qdrant/search`.

## Next Action Items
1. **AXON-Q quantum pillar** — per user's confirmation. PennyLane install,
   QAOA circuit on `lightning.qubit` (CPU sim that ships as the cuQuantum
   stand-in until real GPU is available), QUANTUM workspace tab with circuit
   diagram and measurement histogram.
2. Optional iter-5 P2 polish from the review comments.
