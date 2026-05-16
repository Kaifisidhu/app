"""AXON-COGNITION — Continual-Learning prior for the KRONOS scheduler.

A tiny CNN learns the mapping (target_layout → optimized_mask) from every
completed job persisted in MongoDB. On the next submit we warm-start the
level-set φ from the model's prediction, so KRONOS no longer begins from
random noise — it begins from "what the network has seen work before".

The model retrains in the background each time the corpus grows by
`RETRAIN_EVERY_N_JOBS` completed jobs. Over time the dashboard's
"learning curve" panel shows the corpus growing and the warm-start
quality improving — the literal "AXON-LIT gets smarter as it gets more
data" the user asked for.

Pure on-cluster (CPU PyTorch). No external network, no home-IP tunnel,
no inbound listener.
"""
from __future__ import annotations

import logging
import math
import os
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger("axon_cognition")

# ---------------------------------------------------------------------------
# Hyper-parameters
# ---------------------------------------------------------------------------
CANONICAL = 32                # Train at a fixed 32x32 spatial size
EPOCHS_PER_RETRAIN = 60
BATCH_SIZE = 16
LR = 1e-3
RETRAIN_EVERY_N_JOBS = 5      # Auto-retrain every 5 new completed jobs
MIN_CORPUS_TO_TRAIN = 3
STATE_DIR = Path(os.environ.get("AXON_STATE_DIR", "/app/backend/state"))
STATE_DIR.mkdir(parents=True, exist_ok=True)
WEIGHTS_PATH = STATE_DIR / "cognition.pt"


# ---------------------------------------------------------------------------
# Model — TinyMaskCNN (~25k params)
# ---------------------------------------------------------------------------
class TinyMaskCNN(nn.Module):
    """Conv encoder/decoder that maps 1×32×32 target → 1×32×32 predicted mask."""

    def __init__(self):
        super().__init__()
        # Encoder
        self.enc1 = nn.Conv2d(1, 16, 3, padding=1)
        self.enc2 = nn.Conv2d(16, 32, 3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        # Bottleneck
        self.bottleneck = nn.Conv2d(32, 32, 3, padding=1)
        # Decoder
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.dec1 = nn.Conv2d(32, 16, 3, padding=1)
        self.dec2 = nn.Conv2d(16, 1, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = F.relu(self.enc1(x))
        e2 = F.relu(self.enc2(self.pool(e1)))
        b = F.relu(self.bottleneck(self.pool(e2)))
        d1 = F.relu(self.dec1(self.up(b)))
        d2 = self.dec2(self.up(d1))
        return torch.sigmoid(d2)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _to_canonical(grid: list[list[float]]) -> torch.Tensor:
    arr = torch.tensor(grid, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
    return F.interpolate(arr, size=(CANONICAL, CANONICAL), mode="bilinear", align_corners=False)


def _from_canonical(t: torch.Tensor, rows: int, cols: int) -> torch.Tensor:
    return F.interpolate(t, size=(rows, cols), mode="bilinear", align_corners=False)


# ---------------------------------------------------------------------------
# AxonCognition service
# ---------------------------------------------------------------------------
class AxonCognition:
    """Singleton service: load/save/train/predict + auto-retrain bookkeeping."""

    def __init__(self):
        self.model = TinyMaskCNN()
        self.enabled = True
        self.training: bool = False
        self.corpus_size: int = 0
        self.trained_corpus_size: int = 0     # corpus size when last train happened
        self.last_trained_at: Optional[str] = None
        self.train_history: list[dict] = []   # per retrain: {ts, corpus, epochs, final_loss}
        self._lock = threading.Lock()
        self._load()

    @property
    def n_params(self) -> int:
        return sum(p.numel() for p in self.model.parameters())

    def _load(self):
        if WEIGHTS_PATH.exists():
            try:
                state = torch.load(WEIGHTS_PATH, map_location="cpu", weights_only=False)
                self.model.load_state_dict(state["model"])
                self.last_trained_at = state.get("last_trained_at")
                self.train_history = state.get("train_history", [])
                self.trained_corpus_size = state.get("trained_corpus_size", 0)
                logger.info(
                    "Loaded cognition weights: %d-param model, last trained on %d jobs at %s",
                    self.n_params,
                    self.trained_corpus_size,
                    self.last_trained_at,
                )
            except Exception as exc:
                logger.warning("Failed to load cognition weights: %s", exc)

    def _save(self):
        torch.save(
            {
                "model": self.model.state_dict(),
                "last_trained_at": self.last_trained_at,
                "train_history": self.train_history,
                "trained_corpus_size": self.trained_corpus_size,
            },
            WEIGHTS_PATH,
        )

    # ---------------- prediction / warm-start ----------------
    def predict_canonical(self, target: list[list[float]]) -> torch.Tensor:
        self.model.eval()
        with torch.no_grad():
            x = _to_canonical(target)
            y = self.model(x)
        return y  # 1×1×32×32, values in (0,1)

    def warm_start_phi(self, target: list[list[float]], rows: int, cols: int) -> torch.Tensor:
        """Return a φ tensor sized (1,1,rows,cols) that sigmoid(20·φ) ≈ predicted_mask."""
        pred = self.predict_canonical(target)
        pred = _from_canonical(pred, rows, cols)
        # inverse of sigmoid(20·φ): φ = logit(p) / 20, clamped to avoid ±inf
        p = pred.clamp(1e-4, 1 - 1e-4)
        phi = (torch.log(p / (1 - p)) / 20.0)
        return phi

    def estimate_warmstart_quality(
        self, target: list[list[float]], optimized: list[list[float]]
    ) -> float:
        """MSE between current prior prediction and the final mask (lower = better)."""
        self.model.eval()
        with torch.no_grad():
            pred = self.predict_canonical(target)
            opt = _to_canonical(optimized)
            return float(F.mse_loss(pred, opt).item())

    # ---------------- training ----------------
    def train_sync(self, corpus: list[dict]) -> dict:
        """Train on a corpus of dicts with 'target_layout' and 'optimized_mask' keys."""
        with self._lock:
            if self.training:
                return {"trained": False, "reason": "already_training"}
            self.training = True
        try:
            n = len(corpus)
            if n < MIN_CORPUS_TO_TRAIN:
                logger.info("Corpus too small to train (%d < %d)", n, MIN_CORPUS_TO_TRAIN)
                return {"trained": False, "reason": "corpus_too_small", "corpus": n}

            # Build canonical tensors
            xs, ys = [], []
            for doc in corpus:
                tl = doc.get("target_layout")
                om = doc.get("optimized_mask")
                if not tl or not om:
                    continue
                xs.append(_to_canonical(tl))
                ys.append(_to_canonical(om))
            if not xs:
                return {"trained": False, "reason": "no_valid_pairs"}
            X = torch.cat(xs, dim=0)
            Y = torch.cat(ys, dim=0)

            optimizer = torch.optim.Adam(self.model.parameters(), lr=LR)
            losses = []
            self.model.train()
            for epoch in range(EPOCHS_PER_RETRAIN):
                # Simple full-batch (or mini-batch if N is large)
                if X.size(0) > BATCH_SIZE:
                    idx = torch.randperm(X.size(0))[:BATCH_SIZE]
                    xb, yb = X[idx], Y[idx]
                else:
                    xb, yb = X, Y
                optimizer.zero_grad()
                pred = self.model(xb)
                loss = F.mse_loss(pred, yb)
                loss.backward()
                optimizer.step()
                losses.append(round(float(loss.item()), 6))

            final_loss = losses[-1]
            self.last_trained_at = datetime.now(timezone.utc).isoformat()
            self.trained_corpus_size = len(xs)
            record = {
                "ts": self.last_trained_at,
                "corpus": len(xs),
                "epochs": EPOCHS_PER_RETRAIN,
                "final_loss": final_loss,
                "first_loss": losses[0],
                "loss_curve": losses,
            }
            self.train_history.append(record)
            # keep last 50 trainings
            self.train_history = self.train_history[-50:]
            self._save()
            logger.info(
                "Cognition retrained on %d pairs · %d epochs · loss %.5f → %.5f",
                len(xs),
                EPOCHS_PER_RETRAIN,
                losses[0],
                final_loss,
            )
            return {"trained": True, **record}
        finally:
            with self._lock:
                self.training = False

    # ---------------- state ----------------
    def state(self) -> dict:
        return {
            "enabled": self.enabled,
            "training": self.training,
            "n_params": self.n_params,
            "canonical_size": CANONICAL,
            "corpus_size": self.corpus_size,
            "trained_corpus_size": self.trained_corpus_size,
            "last_trained_at": self.last_trained_at,
            "min_corpus_to_train": MIN_CORPUS_TO_TRAIN,
            "retrain_every_n_jobs": RETRAIN_EVERY_N_JOBS,
            "epochs_per_retrain": EPOCHS_PER_RETRAIN,
            "train_history": self.train_history[-20:],
            "weights_path": str(WEIGHTS_PATH),
            "weights_present": WEIGHTS_PATH.exists(),
        }

    def should_retrain(self) -> bool:
        if self.training:
            return False
        if self.corpus_size < MIN_CORPUS_TO_TRAIN:
            return False
        return (self.corpus_size - self.trained_corpus_size) >= RETRAIN_EVERY_N_JOBS
