"""AXON-Qdrant — Mask Similarity Recall.

Stores each completed optimization job as a 256-dim vector in Qdrant Cloud
so the dashboard can surface "Similar Prior Solutions" on every new submit.

Embedding strategy
------------------
Deterministic, no external model:
1. Treat the target_layout as a 2-D float matrix (rows × cols).
2. Bilinear-resample to a fixed 16 × 16 = 256-cell grid (preserves geometry
   across different job sizes).
3. Centre + L2-normalise — cosine distance then captures geometric
   similarity directly.
"""
from __future__ import annotations

import logging
import os
from typing import Any, Optional

import numpy as np
import torch
import torch.nn.functional as F
from qdrant_client import AsyncQdrantClient, models

logger = logging.getLogger("axon_qdrant")

EMBED_DIM = 256
EMBED_SIDE = 16
DEFAULT_COLLECTION = "axon_masks"


# ---------------------------------------------------------------------------
# Embedding
# ---------------------------------------------------------------------------
def embed_layout(layout: list[list[float]]) -> list[float]:
    """Deterministic 256-dim embedding of a 2-D float matrix."""
    if not layout or not layout[0]:
        raise ValueError("layout must be a non-empty 2-D matrix")
    arr = torch.tensor(layout, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
    resized = F.interpolate(
        arr, size=(EMBED_SIDE, EMBED_SIDE), mode="bilinear", align_corners=False
    )
    vec = resized.flatten().numpy().astype(np.float32)
    # Centre
    vec = vec - vec.mean()
    # L2 normalise (cosine-ready)
    n = np.linalg.norm(vec)
    if n > 1e-9:
        vec = vec / n
    return vec.tolist()


# ---------------------------------------------------------------------------
# Client wrapper
# ---------------------------------------------------------------------------
class AxonQdrant:
    """Thin idempotent async wrapper around Qdrant Cloud."""

    def __init__(self):
        self.url = os.environ.get("QDRANT_URL")
        self.api_key = os.environ.get("QDRANT_API_KEY")
        self.collection = os.environ.get("QDRANT_COLLECTION", DEFAULT_COLLECTION)
        self.client: Optional[AsyncQdrantClient] = None
        self.last_error: Optional[str] = None

    @property
    def configured(self) -> bool:
        return bool(self.url and self.api_key)

    async def connect(self) -> bool:
        if not self.configured:
            self.last_error = "QDRANT_URL or QDRANT_API_KEY missing"
            return False
        try:
            self.client = AsyncQdrantClient(
                url=self.url, api_key=self.api_key, timeout=10
            )
            await self.client.get_collections()
            await self._ensure_collection()
            self.last_error = None
            logger.info("Connected to Qdrant Cloud (collection=%s)", self.collection)
            return True
        except Exception as exc:  # broad — surface as degraded
            self.client = None
            self.last_error = str(exc)
            logger.warning("Qdrant connect failed: %s", exc)
            return False

    async def close(self):
        if self.client:
            try:
                await self.client.close()
            except Exception:
                pass
            self.client = None

    async def _ensure_collection(self):
        assert self.client is not None
        try:
            exists = await self.client.collection_exists(self.collection)
        except Exception as exc:
            logger.warning("collection_exists failed: %s", exc)
            exists = False
        if exists:
            return
        try:
            await self.client.create_collection(
                collection_name=self.collection,
                vectors_config=models.VectorParams(
                    size=EMBED_DIM, distance=models.Distance.COSINE
                ),
            )
            logger.info("Created Qdrant collection '%s'", self.collection)
        except Exception as exc:
            msg = str(exc)
            if "already exists" in msg.lower():
                return
            raise

    async def health(self) -> dict:
        if not self.configured:
            return {"status": "unconfigured", "configured": False}
        if self.client is None:
            await self.connect()
        if self.client is None:
            return {
                "status": "unavailable",
                "configured": True,
                "error": self.last_error,
            }
        try:
            cols = await self.client.get_collections()
            names = [c.name for c in cols.collections]
            count = 0
            if self.collection in names:
                info = await self.client.count(self.collection, exact=True)
                count = info.count
            return {
                "status": "ok",
                "configured": True,
                "endpoint": self.url,
                "collection": self.collection,
                "collection_present": self.collection in names,
                "point_count": count,
            }
        except Exception as exc:
            return {
                "status": "unavailable",
                "configured": True,
                "error": str(exc),
            }

    async def upsert_job(self, job: dict) -> Optional[str]:
        """Upsert a completed job. Returns vector_id on success, else None."""
        if self.client is None and not await self.connect():
            return None
        try:
            embedding = embed_layout(job["target_layout"])
            payload = {
                "job_id": job["id"],
                "name": job.get("name"),
                "grid": job.get("params", {}).get("grid"),
                "wavelength_nm": job.get("params", {}).get("wavelength_nm"),
                "dose_mj": job.get("params", {}).get("dose_mj"),
                "time_steps": job.get("params", {}).get("time_steps"),
                "l2_yield_loss": job.get("l2_yield_loss"),
                "manhattan_penalty": job.get("manhattan_penalty"),
                "compute_time_sec": job.get("compute_time_sec"),
                "created_at": job.get("created_at"),
            }
            # Qdrant point IDs must be int or UUID — use UUIDv5 derived from job_id
            import uuid as _uuid

            pid = str(_uuid.uuid5(_uuid.NAMESPACE_URL, job["id"]))
            await self.client.upsert(
                collection_name=self.collection,
                points=[models.PointStruct(id=pid, vector=embedding, payload=payload)],
                wait=True,
            )
            logger.info("Upserted vector for job %s (pid=%s)", job["id"], pid)
            return pid
        except Exception as exc:
            logger.warning("Qdrant upsert failed for %s: %s", job.get("id"), exc)
            self.last_error = str(exc)
            return None

    async def search(self, layout: list[list[float]], top_k: int = 5) -> list[dict]:
        if self.client is None and not await self.connect():
            return []
        try:
            query = embed_layout(layout)
            res = await self.client.query_points(
                collection_name=self.collection,
                query=query,
                limit=top_k,
                with_payload=True,
            )
            out = []
            for p in res.points:
                payload: dict[str, Any] = p.payload or {}
                out.append(
                    {
                        "vector_id": str(p.id),
                        "score": round(float(p.score), 6),
                        **payload,
                    }
                )
            return out
        except Exception as exc:
            logger.warning("Qdrant search failed: %s", exc)
            self.last_error = str(exc)
            return []

    async def delete(self, job_id: str) -> bool:
        if self.client is None and not await self.connect():
            return False
        try:
            import uuid as _uuid

            pid = str(_uuid.uuid5(_uuid.NAMESPACE_URL, job_id))
            await self.client.delete(
                collection_name=self.collection,
                points_selector=models.PointIdsList(points=[pid]),
            )
            return True
        except Exception as exc:
            logger.warning("Qdrant delete failed for %s: %s", job_id, exc)
            return False
