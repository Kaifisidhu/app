"""AXON-LIT HPC Nexus - FastAPI server.

All routes are mounted under /api so the Kubernetes ingress
correctly routes them to the backend container.
"""
from __future__ import annotations

import asyncio
import logging
import os
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
from dotenv import load_dotenv
from fastapi import (
    APIRouter,
    BackgroundTasks,
    FastAPI,
    HTTPException,
    Response,
    WebSocket,
    WebSocketDisconnect,
)
from motor.motor_asyncio import AsyncIOMotorClient
from pydantic import BaseModel, ConfigDict, Field
from starlette.middleware.cors import CORSMiddleware

from axon_benchmark import AxonBenchmarkEngine
from axon_kronos import AxonKronosGameTheory
from axon_math import AxonLitCore
from axon_oracle import AxonInformationOracle
from axon_qdrant import AxonQdrant

# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------
ROOT_DIR = Path(__file__).parent
load_dotenv(ROOT_DIR / ".env")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger("axon_nexus")

mongo_url = os.environ["MONGO_URL"]
mongo_client = AsyncIOMotorClient(mongo_url)
db = mongo_client[os.environ["DB_NAME"]]

app = FastAPI(title="AXON-LIT HPC Nexus", version="3.0.0")
api = APIRouter(prefix="/api")

# In-memory transport for WebSocket telemetry per job
TELEMETRY_QUEUES: Dict[str, "asyncio.Queue[dict]"] = {}
GPU_SEMAPHORE = asyncio.Semaphore(2)
ORACLE = AxonInformationOracle()
QDRANT = AxonQdrant()


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------
class OptimizationRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")
    target_layout: List[List[float]] = Field(
        ..., description="2D target wafer pattern (rows x cols, values in [0,1])."
    )
    wavelength_nm: float = 13.5
    dose_mj: float = 30.0
    time_steps: int = Field(default=200, ge=10, le=1000)
    lr_yield: float = Field(default=0.05, gt=0, le=1.0)
    lr_manhattan: float = Field(default=0.01, gt=0, le=1.0)
    name: Optional[str] = None


class OracleUpdate(BaseModel):
    distribution: List[float]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def tensor_to_grid(t: torch.Tensor) -> List[List[float]]:
    arr = t.squeeze().detach().cpu().numpy()
    if arr.ndim == 1:
        arr = arr[None, :]
    return [[float(v) for v in row] for row in arr]


async def push_telemetry(job_id: str, payload: dict):
    q = TELEMETRY_QUEUES.get(job_id)
    if q is not None:
        await q.put(payload)


# ---------------------------------------------------------------------------
# Optimization runner
# ---------------------------------------------------------------------------
async def run_optimization(job_id: str, request: OptimizationRequest):
    loop = asyncio.get_running_loop()
    async with GPU_SEMAPHORE:
        await db.jobs.update_one(
            {"id": job_id},
            {"$set": {"status": "PROCESSING", "started_at": datetime.now(timezone.utc).isoformat()}},
        )
        await push_telemetry(job_id, {"type": "status", "status": "PROCESSING"})

        try:
            target = request.target_layout
            L, W = len(target), len(target[0])
            engine = AxonLitCore(
                grid_size=(L, W),
                wavelength=request.wavelength_nm,
                dose=request.dose_mj,
            )
            kronos = AxonKronosGameTheory(
                target,
                engine,
                kronos_time_steps=request.time_steps,
                lr_yield=request.lr_yield,
                lr_manhattan=request.lr_manhattan,
            )

            start = time.time()

            def on_step(step: int, snap: dict):
                # Schedule telemetry from the worker thread back into the event loop
                asyncio.run_coroutine_threadsafe(
                    push_telemetry(job_id, {"type": "step", **snap}), loop
                )

            result = await loop.run_in_executor(
                None, lambda: kronos.execute_nash_equilibrium(on_step=on_step, report_every=5)
            )

            elapsed = round(time.time() - start, 3)

            doc_update = {
                "status": "COMPLETED",
                "compute_time_sec": elapsed,
                "l2_yield_loss": round(result["l2_yield_loss"], 6),
                "manhattan_penalty": round(result["manhattan_penalty"], 6),
                "optimized_mask": tensor_to_grid(result["mask"]),
                "printed_wafer": tensor_to_grid(result["wafer"]),
                "penalty_map": tensor_to_grid(result["penalty_map"]),
                "history": result["history"],
                "completed_at": datetime.now(timezone.utc).isoformat(),
            }
            await db.jobs.update_one({"id": job_id}, {"$set": doc_update})

            # Best-effort Qdrant upsert (degrades gracefully if cluster offline)
            try:
                full = await db.jobs.find_one({"id": job_id}, {"_id": 0})
                if full:
                    await QDRANT.upsert_job(full)
            except Exception as qexc:  # pragma: no cover
                logger.warning("Qdrant upsert error for %s: %s", job_id, qexc)

            await push_telemetry(
                job_id,
                {
                    "type": "complete",
                    "compute_time_sec": elapsed,
                    "l2_yield_loss": doc_update["l2_yield_loss"],
                    "manhattan_penalty": doc_update["manhattan_penalty"],
                },
            )
            logger.info("Job %s complete in %.3fs", job_id, elapsed)

        except Exception as exc:  # pragma: no cover
            logger.exception("Job %s failed", job_id)
            await db.jobs.update_one(
                {"id": job_id},
                {"$set": {"status": "FAILED", "error": str(exc)}},
            )
            await push_telemetry(job_id, {"type": "error", "error": str(exc)})
        finally:
            await push_telemetry(job_id, {"type": "end"})


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@api.get("/")
async def root():
    return {"service": "AXON-LIT HPC Nexus", "version": "3.0.0"}


@api.get("/system/info")
async def system_info():
    qh = await QDRANT.health()
    return {
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "active_jobs": GPU_SEMAPHORE._value,  # remaining slots
        "max_concurrency": 2,
        "active_websockets": len(TELEMETRY_QUEUES),
        "qdrant": {
            "status": qh.get("status"),
            "collection": qh.get("collection"),
            "point_count": qh.get("point_count", 0),
        },
    }


@api.get("/presets")
async def presets():
    """Reference target layouts used by foundries for benchmarking."""

    def to_grid(arr):
        return [[float(v) for v in row] for row in arr]

    sram_cell = np.zeros((20, 30))
    sram_cell[4:8, 4:14] = 1
    sram_cell[12:16, 4:14] = 1
    sram_cell[4:16, 18:22] = 1
    sram_cell[4:16, 24:28] = 1

    via_array = np.zeros((20, 20))
    for r in range(2, 20, 4):
        for c in range(2, 20, 4):
            via_array[r : r + 2, c : c + 2] = 1

    line_space = np.zeros((20, 30))
    for c in range(0, 30, 4):
        line_space[2:18, c : c + 2] = 1

    contact_grid = np.zeros((16, 24))
    contact_grid[3:5, 3:5] = 1
    contact_grid[3:5, 11:13] = 1
    contact_grid[3:5, 19:21] = 1
    contact_grid[11:13, 3:5] = 1
    contact_grid[11:13, 11:13] = 1
    contact_grid[11:13, 19:21] = 1

    return {
        "presets": [
            {"id": "sram_6t", "label": "SRAM 6T Cell (A14)", "layout": to_grid(sram_cell)},
            {"id": "via_array", "label": "Dense Via Array", "layout": to_grid(via_array)},
            {"id": "line_space", "label": "Line/Space Grating", "layout": to_grid(line_space)},
            {"id": "contact_grid", "label": "Contact Grid (A10)", "layout": to_grid(contact_grid)},
        ]
    }


@api.post("/jobs/submit")
async def submit_job(request: OptimizationRequest, background_tasks: BackgroundTasks):
    if not request.target_layout or not request.target_layout[0]:
        raise HTTPException(400, "target_layout must be a non-empty 2D matrix")

    L = len(request.target_layout)
    W = len(request.target_layout[0])
    if any(len(row) != W for row in request.target_layout):
        raise HTTPException(400, "target_layout rows have inconsistent lengths")
    if L * W > 80 * 80:
        raise HTTPException(400, "Grid too large for preview cluster (max 6400 cells)")

    job_id = f"job_axon_{uuid.uuid4().hex[:12]}"
    doc = {
        "id": job_id,
        "name": request.name or job_id,
        "status": "QUEUED",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "params": {
            "wavelength_nm": request.wavelength_nm,
            "dose_mj": request.dose_mj,
            "time_steps": request.time_steps,
            "lr_yield": request.lr_yield,
            "lr_manhattan": request.lr_manhattan,
            "grid": [L, W],
        },
        "target_layout": request.target_layout,
    }
    await db.jobs.insert_one(doc.copy())
    TELEMETRY_QUEUES[job_id] = asyncio.Queue(maxsize=1024)

    background_tasks.add_task(run_optimization, job_id, request)
    logger.info("Job %s queued (%dx%d, %d steps)", job_id, L, W, request.time_steps)

    return {"job_id": job_id, "status": "QUEUED", "grid": [L, W]}


@api.get("/jobs")
async def list_jobs(limit: int = 50):
    cursor = (
        db.jobs.find(
            {},
            {
                "_id": 0,
                "optimized_mask": 0,
                "printed_wafer": 0,
                "penalty_map": 0,
                "target_layout": 0,
                "history": 0,
            },
        )
        .sort("created_at", -1)
        .limit(limit)
    )
    return {"jobs": await cursor.to_list(length=limit)}


@api.get("/jobs/{job_id}")
async def get_job(job_id: str):
    doc = await db.jobs.find_one({"id": job_id}, {"_id": 0})
    if not doc:
        raise HTTPException(404, "Job not found")
    return doc


@api.delete("/jobs/{job_id}")
async def delete_job(job_id: str):
    # Notify any attached WebSocket clients before tearing down the queue
    await push_telemetry(job_id, {"type": "aborted", "job_id": job_id})
    await push_telemetry(job_id, {"type": "end"})

    res = await db.jobs.delete_one({"id": job_id})
    TELEMETRY_QUEUES.pop(job_id, None)
    # Best-effort vector removal
    try:
        await QDRANT.delete(job_id)
    except Exception:
        pass
    if res.deleted_count == 0:
        raise HTTPException(404, "Job not found")
    return {"deleted": job_id}


@api.delete("/jobs")
async def clear_jobs():
    # Broadcast abort to every active stream
    for jid in list(TELEMETRY_QUEUES.keys()):
        await push_telemetry(jid, {"type": "aborted", "job_id": jid})
        await push_telemetry(jid, {"type": "end"})

    # Drop the entire Qdrant collection (fastest and atomic) then recreate
    if QDRANT.configured and QDRANT.client is not None:
        try:
            await QDRANT.client.delete_collection(QDRANT.collection)
            await QDRANT._ensure_collection()
        except Exception as exc:
            logger.warning("Qdrant bulk-clear failed: %s", exc)

    res = await db.jobs.delete_many({})
    TELEMETRY_QUEUES.clear()
    return {"deleted": res.deleted_count}


# ---------------------------------------------------------------------------
# Oracle endpoints
# ---------------------------------------------------------------------------
@api.get("/oracle/state")
async def oracle_state():
    return ORACLE.state()


@api.post("/oracle/update")
async def oracle_update(payload: OracleUpdate):
    try:
        record = ORACLE.update_priors(payload.distribution)
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    return {"record": record, "state": ORACLE.state()}


@api.post("/oracle/reset")
async def oracle_reset():
    global ORACLE
    ORACLE = AxonInformationOracle()
    return ORACLE.state()


# ---------------------------------------------------------------------------
# Empirical Benchmark / Pareto Proof
# ---------------------------------------------------------------------------
class BenchmarkRequest(BaseModel):
    target_size: int = Field(default=50, ge=20, le=80)
    time_steps: int = Field(default=300, ge=50, le=600)


@api.post("/benchmark/run")
async def benchmark_run(req: BenchmarkRequest):
    """Run the AxonBenchmarkEngine and persist the Pareto-frontier dataset."""
    loop = asyncio.get_running_loop()
    benchmark_id = f"proof_{uuid.uuid4().hex[:10]}"

    engine = AxonBenchmarkEngine(
        target_size=(req.target_size, req.target_size),
        time_steps=req.time_steps,
    )
    result = await loop.run_in_executor(None, engine.run_proof)

    doc = {
        "id": benchmark_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "device": result["device"],
        "compute_time_sec": result["compute_time_sec"],
        "time_steps": result["time_steps"],
        "target_size": result["target_size"],
        "rows": result["rows"],
    }
    await db.benchmarks.insert_one(doc.copy())
    logger.info(
        "Benchmark %s completed in %.3fs (%d rows)",
        benchmark_id,
        result["compute_time_sec"],
        len(result["rows"]),
    )
    return {
        "id": benchmark_id,
        "device": result["device"],
        "compute_time_sec": result["compute_time_sec"],
        "time_steps": result["time_steps"],
        "target_size": result["target_size"],
        "rows": result["rows"],
        "final": result["rows"][-1] if result["rows"] else None,
    }


@api.get("/benchmark")
async def benchmark_list(limit: int = 20):
    cursor = (
        db.benchmarks.find({}, {"_id": 0, "rows": 0})
        .sort("created_at", -1)
        .limit(limit)
    )
    return {"benchmarks": await cursor.to_list(length=limit)}


@api.get("/benchmark/{benchmark_id}")
async def benchmark_get(benchmark_id: str):
    doc = await db.benchmarks.find_one({"id": benchmark_id}, {"_id": 0})
    if not doc:
        raise HTTPException(404, "Benchmark not found")
    return doc


@api.get("/benchmark/{benchmark_id}/csv")
async def benchmark_csv(benchmark_id: str):
    doc = await db.benchmarks.find_one({"id": benchmark_id}, {"_id": 0})
    if not doc:
        raise HTTPException(404, "Benchmark not found")
    rows = doc.get("rows", [])
    if not rows:
        raise HTTPException(404, "No data")
    headers = list(rows[0].keys())
    lines = [",".join(headers)]
    for r in rows:
        lines.append(",".join(str(r[h]) for h in headers))
    csv_text = "\n".join(lines) + "\n"
    return Response(
        content=csv_text,
        media_type="text/csv",
        headers={
            "Content-Disposition": f'attachment; filename="axon_pareto_proof_{benchmark_id}.csv"'
        },
    )


@api.get("/whitepaper")
async def whitepaper():
    """Serve the formal whitepaper markdown for inline KaTeX rendering."""
    wp = ROOT_DIR.parent / "AXON-LIT" / "WHITEPAPER.md"
    if not wp.exists():
        raise HTTPException(404, "whitepaper not found")
    return {"markdown": wp.read_text(encoding="utf-8")}


# ---------------------------------------------------------------------------
# Qdrant — Mask Similarity Recall
# ---------------------------------------------------------------------------
class SimilaritySearchRequest(BaseModel):
    target_layout: List[List[float]]
    top_k: int = Field(default=5, ge=1, le=25)


@api.get("/qdrant/health")
async def qdrant_health():
    return await QDRANT.health()


@api.post("/qdrant/search")
async def qdrant_search(req: SimilaritySearchRequest):
    if not req.target_layout or not req.target_layout[0]:
        raise HTTPException(400, "target_layout must be a non-empty 2D matrix")
    matches = await QDRANT.search(req.target_layout, top_k=req.top_k)
    return {"matches": matches, "count": len(matches)}


@api.post("/qdrant/reindex")
async def qdrant_reindex():
    """Backfill Qdrant with every completed job currently in MongoDB."""
    if not QDRANT.configured:
        raise HTTPException(503, "Qdrant not configured")
    cursor = db.jobs.find({"status": "COMPLETED"}, {"_id": 0})
    n_ok = 0
    n_fail = 0
    async for doc in cursor:
        pid = await QDRANT.upsert_job(doc)
        if pid:
            n_ok += 1
        else:
            n_fail += 1
    return {"indexed": n_ok, "failed": n_fail}


# ---------------------------------------------------------------------------
# Investor Packet — single-click zip leave-behind for VC / NVIDIA reviewers
# ---------------------------------------------------------------------------
@api.get("/investor/packet")
async def investor_packet():
    """Return a zip with whitepaper + latest CSV proof + latest job snapshot."""
    import io
    import json as _json
    import zipfile

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as z:
        # Whitepaper
        wp_path = ROOT_DIR.parent / "AXON-LIT" / "WHITEPAPER.md"
        if wp_path.exists():
            z.writestr("WHITEPAPER.md", wp_path.read_text(encoding="utf-8"))
        # README
        rd_path = ROOT_DIR.parent / "AXON-LIT" / "README.md"
        if rd_path.exists():
            z.writestr("README.md", rd_path.read_text(encoding="utf-8"))
        # Bench CLI
        bench_path = ROOT_DIR.parent / "AXON-LIT" / "prove_axon.py"
        if bench_path.exists():
            z.writestr("prove_axon.py", bench_path.read_text(encoding="utf-8"))
        # Latest pareto CSV (from MongoDB if any, else fall back to file)
        latest_bm = await db.benchmarks.find_one(
            {}, {"_id": 0}, sort=[("created_at", -1)]
        )
        if latest_bm and latest_bm.get("rows"):
            headers = list(latest_bm["rows"][0].keys())
            lines = [",".join(headers)]
            for r in latest_bm["rows"]:
                lines.append(",".join(str(r[h]) for h in headers))
            z.writestr("axon_pareto_proof.csv", "\n".join(lines) + "\n")
            z.writestr(
                "axon_pareto_proof.meta.json",
                _json.dumps(
                    {
                        "id": latest_bm["id"],
                        "device": latest_bm.get("device"),
                        "compute_time_sec": latest_bm.get("compute_time_sec"),
                        "time_steps": latest_bm.get("time_steps"),
                        "target_size": latest_bm.get("target_size"),
                        "created_at": latest_bm.get("created_at"),
                    },
                    indent=2,
                ),
            )
        else:
            fallback = ROOT_DIR.parent / "AXON-LIT" / "axon_pareto_proof.csv"
            if fallback.exists():
                z.writestr("axon_pareto_proof.csv", fallback.read_text())
        # Latest completed job snapshot
        latest_job = await db.jobs.find_one(
            {"status": "COMPLETED"}, {"_id": 0}, sort=[("completed_at", -1)]
        )
        if latest_job:
            z.writestr(
                "latest_job_snapshot.json",
                _json.dumps(
                    {
                        "id": latest_job["id"],
                        "name": latest_job.get("name"),
                        "params": latest_job.get("params"),
                        "compute_time_sec": latest_job.get("compute_time_sec"),
                        "l2_yield_loss": latest_job.get("l2_yield_loss"),
                        "manhattan_penalty": latest_job.get("manhattan_penalty"),
                        "target_layout": latest_job.get("target_layout"),
                        "optimized_mask": latest_job.get("optimized_mask"),
                        "printed_wafer": latest_job.get("printed_wafer"),
                        "completed_at": latest_job.get("completed_at"),
                    },
                    indent=2,
                ),
            )
        # Manifest
        z.writestr(
            "MANIFEST.txt",
            (
                "AXON-LIT — Investor / NVIDIA Inception Packet\n"
                "============================================\n\n"
                "Contents:\n"
                "  WHITEPAPER.md             — Formal mathematical proofs\n"
                "  README.md                 — Architecture overview\n"
                "  prove_axon.py             — Headless benchmark CLI\n"
                "  axon_pareto_proof.csv     — Empirical Pareto-frontier data\n"
                "  axon_pareto_proof.meta.json — Run metadata\n"
                "  latest_job_snapshot.json  — Last optimized mask (target / mask / wafer)\n\n"
                f"Generated: {datetime.now(timezone.utc).isoformat()}\n"
            ),
        )

    buf.seek(0)
    fname = f"AXON-LIT_pitch_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}.zip"
    return Response(
        content=buf.getvalue(),
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="{fname}"'},
    )


# ---------------------------------------------------------------------------
# WebSocket telemetry
# ---------------------------------------------------------------------------
@app.websocket("/api/jobs/{job_id}/ws")
async def telemetry_socket(websocket: WebSocket, job_id: str):
    await websocket.accept()
    q = TELEMETRY_QUEUES.get(job_id)
    if q is None:
        await websocket.send_json({"type": "error", "error": "unknown_job"})
        await websocket.close()
        return

    try:
        while True:
            try:
                msg = await asyncio.wait_for(q.get(), timeout=60)
            except asyncio.TimeoutError:
                await websocket.send_json({"type": "ping"})
                continue
            await websocket.send_json(msg)
            if msg.get("type") in ("end", "aborted"):
                if msg.get("type") == "aborted":
                    # forward terminal end after abort then exit
                    continue
                break
    except WebSocketDisconnect:
        return
    finally:
        try:
            await websocket.close()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Wire up
# ---------------------------------------------------------------------------
app.include_router(api)

app.add_middleware(
    CORSMiddleware,
    allow_credentials=True,
    allow_origins=os.environ.get("CORS_ORIGINS", "*").split(","),
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("shutdown")
async def shutdown_db_client():
    await QDRANT.close()
    mongo_client.close()


@app.on_event("startup")
async def startup_qdrant():
    if QDRANT.configured:
        await QDRANT.connect()
