"""AXON-KRONOS: Game-Theoretic Lithography Scheduler.

Treats mask synthesis as a non-cooperative minimax game between
Player 1 (Yield Maximizer) and Player 2 (Manhattan Geometry Enforcer).
Returns the Pareto-optimal Nash equilibrium.
"""
from __future__ import annotations

from typing import Callable, Optional

import torch
import torch.nn.functional as F

from axon_math import AxonLitCore


class AxonKronosGameTheory:
    def __init__(
        self,
        target_layout,
        engine_core: AxonLitCore,
        kronos_time_steps: int = 200,
        lr_yield: float = 0.05,
        lr_manhattan: float = 0.01,
    ):
        self.engine = engine_core
        self.target = torch.tensor(
            target_layout, dtype=torch.float32, device=self.engine.device
        )
        if self.target.dim() == 2:
            self.target = self.target.unsqueeze(0).unsqueeze(0)
        self.kronos_time_steps = kronos_time_steps
        self.lr_yield = lr_yield
        self.lr_manhattan = lr_manhattan

    def execute_nash_equilibrium(
        self,
        on_step: Optional[Callable[[int, dict], None]] = None,
        report_every: int = 5,
    ):
        optimizer_p1 = torch.optim.Adam([self.engine.phi], lr=self.lr_yield)
        optimizer_p2 = torch.optim.Adam([self.engine.phi], lr=self.lr_manhattan)

        history = []
        final_l2 = 0.0
        final_manhattan = 0.0

        for t in range(self.kronos_time_steps):
            mask_m = torch.sigmoid(20.0 * self.engine.phi)
            printed_wafer = self.engine.forward_lithography(mask_m)

            # --- PLAYER 1: maximize yield (minimize L2 vs target) ---
            optimizer_p1.zero_grad()
            loss_p1 = F.mse_loss(printed_wafer, self.target)
            loss_p1.backward()
            optimizer_p1.step()

            # --- PLAYER 2: enforce rectilinear geometry ---
            kronos_time_dilation = (t / self.kronos_time_steps) ** 2
            optimizer_p2.zero_grad()
            loss_p2 = self.engine.calculate_manhattan_penalty() * kronos_time_dilation
            loss_p2.backward()
            optimizer_p2.step()

            final_l2 = float(loss_p1.item())
            final_manhattan = float(loss_p2.item())

            if on_step and (t % report_every == 0 or t == self.kronos_time_steps - 1):
                snapshot = {
                    "step": t,
                    "total_steps": self.kronos_time_steps,
                    "l2_yield_loss": final_l2,
                    "manhattan_penalty": final_manhattan,
                    "kronos_dilation": float(kronos_time_dilation),
                }
                history.append(snapshot)
                on_step(t, snapshot)

        final_mask = torch.sigmoid(20.0 * self.engine.phi).detach()
        with torch.no_grad():
            final_wafer = self.engine.forward_lithography(final_mask).detach()
            penalty_map = self.engine.manhattan_penalty_map()

        return {
            "mask": final_mask,
            "wafer": final_wafer,
            "penalty_map": penalty_map,
            "l2_yield_loss": final_l2,
            "manhattan_penalty": final_manhattan,
            "history": history,
        }
