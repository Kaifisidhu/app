"""AXON-LIT — Empirical Benchmark Suite (in-tree copy of /app/AXON-LIT/prove_axon.py).

Identical to the canonical GitHub script, exposed to the SaaS so investors
can run it live from the dashboard and download the artifact.
"""
from __future__ import annotations

import time
from typing import Callable, Optional

import torch
import torch.nn.functional as F


class AxonBenchmarkEngine:
    def __init__(self, target_size=(50, 50), time_steps: int = 300):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.target_size = target_size
        self.target = torch.zeros(
            (1, 1, target_size[0], target_size[1]), device=self.device
        )
        self.target[:, :, 20:30, 10:40] = 1.0
        self.target[:, :, 10:40, 20:30] = 1.0

        self.phi = torch.nn.Parameter(torch.randn_like(self.target) * 0.1)
        self.time_steps = time_steps

    def calculate_manhattan(self) -> torch.Tensor:
        dx = self.phi[:, :, :, 1:] - self.phi[:, :, :, :-1]
        dy = self.phi[:, :, 1:, :] - self.phi[:, :, :-1, :]
        dx, dy = F.pad(dx, (0, 1, 0, 0)), F.pad(dy, (0, 0, 0, 1))
        cross = torch.abs(dx * dy)
        mag = torch.sqrt(dx ** 2 + dy ** 2 + 1e-8)
        return torch.sum(cross / (mag + 1e-6))

    def run_proof(self, on_step: Optional[Callable[[int, dict], None]] = None) -> dict:
        opt1 = torch.optim.Adam([self.phi], lr=0.05)
        opt2 = torch.optim.Adam([self.phi], lr=0.01)

        results = []
        start = time.time()

        for t in range(self.time_steps):
            kernel = torch.ones(1, 1, 5, 5, device=self.device) / 25.0
            wafer = F.conv2d(torch.sigmoid(20.0 * self.phi), kernel, padding=2)

            opt1.zero_grad()
            l2_loss = F.mse_loss(wafer, self.target)
            l2_loss.backward()
            opt1.step()

            opt2.zero_grad()
            kronos_time = (t / self.time_steps) ** 2
            man_loss = self.calculate_manhattan() * kronos_time
            man_loss.backward()
            opt2.step()

            if t % 10 == 0:
                row = {
                    "Iteration": t,
                    "Kronos_Dilation": round(kronos_time, 4),
                    "Yield_Error_L2": round(float(l2_loss.item()), 6),
                    "Manhattan_Complexity": round(
                        float(man_loss.item()) / (kronos_time + 1e-5), 4
                    ),
                }
                results.append(row)
                if on_step:
                    on_step(t, row)

        return {
            "rows": results,
            "compute_time_sec": round(time.time() - start, 3),
            "device": str(self.device),
            "time_steps": self.time_steps,
            "target_size": list(self.target_size),
        }
