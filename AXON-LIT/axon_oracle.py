"""AXON-ORACLE: Information-Theoretic prior updater.

Uses Shannon Entropy + KL Divergence (Kullback-Leibler) to decide whether
incoming EUV-chemistry distributions are worth incorporating into the
Litho priors.
"""
from __future__ import annotations

import logging
from typing import List

import numpy as np
import scipy.stats

logger = logging.getLogger(__name__)


class AxonInformationOracle:
    def __init__(self, prior: List[float] | None = None, threshold: float = 0.3):
        self.prior_distribution = np.array(
            prior if prior is not None else [0.1, 0.2, 0.4, 0.2, 0.1],
            dtype=np.float64,
        )
        self._normalize()
        self.threshold = threshold
        self.update_log: list[dict] = []

    def _normalize(self):
        s = self.prior_distribution.sum()
        if s > 0:
            self.prior_distribution = self.prior_distribution / s

    def shannon_entropy(self) -> float:
        return float(scipy.stats.entropy(self.prior_distribution, base=2))

    def evaluate_information_gain(self, new_distribution: np.ndarray) -> float:
        """KL(P_new || P_prior) in nats."""
        return float(scipy.stats.entropy(new_distribution, self.prior_distribution))

    def update_priors(self, new_data: List[float]) -> dict:
        new_dist = np.array(new_data, dtype=np.float64)
        if new_dist.sum() <= 0:
            raise ValueError("Distribution must sum to a positive value.")
        new_dist = new_dist / new_dist.sum()

        if new_dist.shape != self.prior_distribution.shape:
            raise ValueError(
                f"Distribution shape {new_dist.shape} != prior shape "
                f"{self.prior_distribution.shape}"
            )

        info_gain = self.evaluate_information_gain(new_dist)
        accepted = info_gain > self.threshold

        if accepted:
            logger.info("High Information Gain (%.3f). Updating Litho Priors.", info_gain)
            self.prior_distribution = new_dist
        else:
            logger.info("Redundant data (%.3f). Priors maintained.", info_gain)

        record = {
            "info_gain": info_gain,
            "accepted": accepted,
            "entropy_after": self.shannon_entropy(),
            "prior_after": self.prior_distribution.tolist(),
        }
        self.update_log.append(record)
        return record

    def state(self) -> dict:
        return {
            "prior": self.prior_distribution.tolist(),
            "entropy_bits": self.shannon_entropy(),
            "threshold": self.threshold,
            "update_log": self.update_log[-50:],
        }
