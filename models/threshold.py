import torch
import torch.nn as nn
from typing import Dict, Any

class DynamicThresholdModule(nn.Module):
    """
    Addresses Issue 5: Control dynamic threshold overfitting and diagnostics.
    """
    def __init__(
        self, 
        graph_dim: int, 
        hidden_dim: int = 128, 
        dropout: float = 0.1,
        min_threshold: float = 0.05,
        max_threshold: float = 0.95,
        base_threshold: float = 0.5
    ):
        super().__init__()
        self.min_threshold = min_threshold
        self.max_threshold = max_threshold
        self.base_threshold = base_threshold

        input_dim = graph_dim + 3  # node + p + uncertainty + prior
        self.threshold_mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, graph_nodes, p_final, uncertainty, label_priors):
        B, L, G = graph_nodes.shape
        prior = label_priors.to(graph_nodes.device).view(1, L).expand(B, L)

        feat = torch.cat(
            [
                graph_nodes,
                p_final.unsqueeze(-1),
                uncertainty.unsqueeze(-1),
                prior.unsqueeze(-1),
            ],
            dim=-1,
        )

        tau = torch.sigmoid(self.threshold_mlp(feat)).squeeze(-1)

        # Addresses Issue 5: Clamping and stability.
        tau = tau.clamp(self.min_threshold, self.max_threshold)

        return tau

    def get_diagnostics(self, tau, label_cols):
        """
        Addresses Issue 5: Threshold diagnostics.
        """
        tau_cpu = tau.detach().cpu()
        mean_tau = tau_cpu.mean(dim=0)
        std_tau = tau_cpu.std(dim=0)
        min_tau = tau_cpu.min(dim=0)[0]
        max_tau = tau_cpu.max(dim=0)[0]
        
        summary = {
            "mean": {lab: float(m) for lab, m in zip(label_cols, mean_tau)},
            "std": {lab: float(s) for lab, s in zip(label_cols, std_tau)},
            "min": {lab: float(m) for lab, m in zip(label_cols, min_tau)},
            "max": {lab: float(m) for lab, m in zip(label_cols, max_tau)},
            "global_mean": float(tau_cpu.mean())
        }
        return summary
