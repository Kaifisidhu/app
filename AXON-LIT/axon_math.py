"""AXON-LIT Core: Cosmological Disentanglement + Manhattan Geometric Penalty.

Implements the differentiable PyTorch level-set engine used by the
KRONOS Nash equilibrium scheduler.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class AxonLitCore(nn.Module):
    """AXON-LIT Differentiable Manifold.

    - Cosmological disentanglement separates systematic mask bias from
      irreducible EUV photon shot noise.
    - Manhattan penalty enforces rectilinear (VSB-printable) mask edges.
    """

    def __init__(self, grid_size=(50, 20), wavelength=13.5, dose=30.0, device="cuda"):
        super().__init__()
        self.device = device if torch.cuda.is_available() else "cpu"
        self.L, self.W = grid_size
        self.wavelength = wavelength
        self.dose = dose

        # Physical constants
        self.h = 6.626e-34
        self.c = 3.0e8

        # Level-set phi: the optimizable mask field
        self.phi = nn.Parameter(
            torch.randn(1, 1, self.L, self.W, device=self.device) * 0.1
        )

    def calculate_n_expected(self, absorption: float = 0.20) -> float:
        photon_energy_j = (self.h * self.c) / (self.wavelength * 1e-9)
        return (self.dose * 10.0 * absorption) / (photon_energy_j * 1e18)

    def disentanglement_operator(self, psi_obs: torch.Tensor) -> torch.Tensor:
        """Separate systematic bias from stochastic photon shot noise."""
        weight = torch.ones(1, 1, 3, 3, device=self.device) / 9.0
        psi_smooth = F.conv2d(psi_obs, weight, padding=1)
        systematic_bias = torch.mean(psi_obs) - torch.mean(psi_smooth)
        return psi_smooth + systematic_bias

    def forward_lithography(self, mask: torch.Tensor) -> torch.Tensor:
        """Simulate EUV print: aerial image -> shot noise -> disentangle -> threshold."""
        kernel = torch.ones(1, 1, 5, 5, device=self.device) / 25.0
        aerial_image = F.conv2d(mask, kernel, padding=2)

        n_expected = self.calculate_n_expected()
        stochastic_noise = torch.randn_like(aerial_image) * np.sqrt(max(n_expected, 1e-9))
        psi = (aerial_image * n_expected) + stochastic_noise

        psi_clean = self.disentanglement_operator(psi)
        threshold = n_expected * 0.85
        return torch.sigmoid(10.0 * (psi_clean - threshold))

    def calculate_manhattan_penalty(self) -> torch.Tensor:
        """Cross-gradient penalty forcing boundaries to align with X or Y axes."""
        dx = self.phi[:, :, :, 1:] - self.phi[:, :, :, :-1]
        dy = self.phi[:, :, 1:, :] - self.phi[:, :, :-1, :]

        dx = F.pad(dx, (0, 1, 0, 0))
        dy = F.pad(dy, (0, 0, 0, 1))

        cross_term = torch.abs(dx * dy)
        grad_mag = torch.sqrt(dx ** 2 + dy ** 2 + 1e-8)
        return torch.sum(cross_term / (grad_mag + 1e-6))

    def manhattan_penalty_map(self) -> torch.Tensor:
        """Per-pixel manhattan penalty heatmap (for visualization)."""
        dx = self.phi[:, :, :, 1:] - self.phi[:, :, :, :-1]
        dy = self.phi[:, :, 1:, :] - self.phi[:, :, :-1, :]
        dx = F.pad(dx, (0, 1, 0, 0))
        dy = F.pad(dy, (0, 0, 0, 1))
        cross_term = torch.abs(dx * dy)
        grad_mag = torch.sqrt(dx ** 2 + dy ** 2 + 1e-8)
        return (cross_term / (grad_mag + 1e-6)).detach()
