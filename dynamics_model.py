"""
dynamics_model.py

Probabilistic Ensemble Dynamics Model.

Input:  [state(15) + action(4)] = 19
Output: delta_state(15)  — predicted change in state (mean only, deterministic)

Each ensemble member outputs (mu, log_var). During training log_var is used
in the NLL loss to learn uncertainty. At inference only mu is used (deterministic
prediction as requested).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class ProbabilisticDynamicsNet(nn.Module):
    """Single ensemble member."""

    def __init__(self, state_dim: int, action_dim: int, hidden_size: int = 200):
        super().__init__()
        in_dim  = state_dim + action_dim   # 19
        out_dim = state_dim * 2            # 30  (mu + log_var for each state dim)

        self.net = nn.Sequential(
            nn.Linear(in_dim,      hidden_size), nn.SiLU(),
            nn.Linear(hidden_size, hidden_size), nn.SiLU(),
            nn.Linear(hidden_size, hidden_size), nn.SiLU(),
            nn.Linear(hidden_size, hidden_size), nn.SiLU(),
            nn.Linear(hidden_size, out_dim),
        )

        # Learnable soft bounds for log_var
        self.max_log_var = nn.Parameter(torch.ones(state_dim) *  0.5)
        self.min_log_var = nn.Parameter(torch.ones(state_dim) * -10.0)

        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                nn.init.zeros_(m.bias)

    def forward(self, state: torch.Tensor, action: torch.Tensor):
        x = torch.cat([state, action], dim=-1)
        out = self.net(x)
        mu, log_var = out.chunk(2, dim=-1)
        log_var = self.max_log_var - F.softplus(self.max_log_var - log_var)
        log_var = self.min_log_var + F.softplus(log_var - self.min_log_var)
        return mu, log_var

    def gaussian_nll_loss(self, mu, log_var, target):
        inv_var  = torch.exp(-log_var)
        nll      = (log_var + (target - mu) ** 2 * inv_var).mean()
        bound_reg = 0.01 * (self.max_log_var.sum() - self.min_log_var.sum())
        return nll + bound_reg


class EnsembleDynamicsModel(nn.Module):
    """
    Ensemble of N probabilistic dynamics networks.
    Inference is always deterministic: averages mu across all members.
    """

    def __init__(
        self,
        state_dim:   int,
        action_dim:  int,
        n_members:   int = 5,
        hidden_size: int = 200,
        device:      str = "cpu",
    ):
        super().__init__()
        self.state_dim  = state_dim
        self.action_dim = action_dim
        self.n_members  = n_members
        self.device_str = device

        self.members = nn.ModuleList([
            ProbabilisticDynamicsNet(state_dim, action_dim, hidden_size)
            for _ in range(n_members)
        ])
        self.to(device)

    def forward(self, state: torch.Tensor, action: torch.Tensor):
        """Returns lists of (mu, log_var) from all members — used during training."""
        means, log_vars = [], []
        for member in self.members:
            mu, lv = member(state, action)
            means.append(mu)
            log_vars.append(lv)
        return means, log_vars

    @torch.no_grad()
    def predict(self, state: np.ndarray, action: np.ndarray) -> np.ndarray:
        """
        Deterministic prediction: averages mu across all ensemble members.
        Returns fixed next-state delta (no sampling).

        Args:
            state:  (15,) or (B, 15) — normalized
            action: (4,)  or (B, 4)  — normalized
        Returns:
            delta:  same leading shape as state — normalized delta
        """
        squeeze = state.ndim == 1
        if squeeze:
            state  = state[None]
            action = action[None]

        s = torch.tensor(state,  dtype=torch.float32, device=self.device_str)
        a = torch.tensor(action, dtype=torch.float32, device=self.device_str)

        all_means = []
        for member in self.members:
            mu, _ = member(s, a)
            all_means.append(mu)

        delta = torch.stack(all_means).mean(dim=0)
        result = delta.cpu().numpy()
        return result.squeeze(0) if squeeze else result

    @torch.no_grad()
    def uncertainty(self, state: np.ndarray, action: np.ndarray) -> float:
        """Ensemble disagreement — used for out-of-distribution detection."""
        s = torch.tensor(state[None],  dtype=torch.float32, device=self.device_str)
        a = torch.tensor(action[None], dtype=torch.float32, device=self.device_str)
        all_means = [member(s, a)[0] for member in self.members]
        return torch.stack(all_means).var(dim=0).mean().item()
