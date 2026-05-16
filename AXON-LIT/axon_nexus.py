"""AXON-LIT HPC Nexus — standalone reference server.

For the production SaaS deployment, see /app/backend/server.py which
mounts these routes under /api for Kubernetes ingress routing.
"""
import asyncio
import time
import uuid
from typing import Dict, List

import torch
from fastapi import BackgroundTasks, FastAPI, WebSocket
from pydantic import BaseModel, Field

from axon_kronos import AxonKronosGameTheory
from axon_math import AxonLitCore

app = FastAPI(title="AXON-LIT HPC Nexus", version="3.0.0")

JOBS_DB: Dict[str, dict] = {}
GPU_SEMAPHORE = asyncio.Semaphore(4)


class OptimizationRequest(BaseModel):
    target_layout: List[List[float]] = Field(..., description="2D target wafer pattern.")
    wavelength_nm: float = 13.5
    dose_mj: float = 30.0


async def execute_optimization(job_id: str, request: OptimizationRequest):
    async with GPU_SEMAPHORE:
        try:
            JOBS_DB[job_id]["status"] = "PROCESSING"
            start_time = time.time()

            L, W = len(request.target_layout), len(request.target_layout[0])
            engine = AxonLitCore(grid_size=(L, W), wavelength=request.wavelength_nm, dose=request.dose_mj)
            kronos = AxonKronosGameTheory(request.target_layout, engine)

            result = kronos.execute_nash_equilibrium()

            JOBS_DB[job_id] = {
                "status": "COMPLETED",
                "compute_time_sec": round(time.time() - start_time, 3),
                "l2_yield_loss": round(result["l2_yield_loss"], 6),
                "manhattan_penalty": round(result["manhattan_penalty"], 6),
                "optimized_mask": result["mask"].squeeze().tolist(),
            }
        except Exception as e:
            JOBS_DB[job_id] = {"status": "FAILED", "error": str(e)}


@app.post("/v1/jobs/submit")
async def submit_job(request: OptimizationRequest, background_tasks: BackgroundTasks):
    job_id = f"job_axon_{uuid.uuid4().hex[:12]}"
    JOBS_DB[job_id] = {"status": "QUEUED"}
    background_tasks.add_task(execute_optimization, job_id, request)
    return {"job_id": job_id, "status": "QUEUED"}


@app.get("/v1/jobs/{job_id}")
def get_job(job_id: str):
    return JOBS_DB.get(job_id, {"error": "Not Found"})
