import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Any, Tuple
from data.label_graph import normalize_adjacency

class InstanceGraphBuilder(nn.Module):
    def __init__(self, graph_dim: int, hidden_dim: int = 256, dropout: float = 0.1):
        super().__init__()
        pair_dim = graph_dim * 3 + 2
        self.edge_mlp = nn.Sequential(
            nn.Linear(pair_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, label_nodes, p_base):
        B, L, G = label_nodes.shape
        v_l = label_nodes.unsqueeze(2).expand(B, L, L, G)
        v_m = label_nodes.unsqueeze(1).expand(B, L, L, G)
        v_prod = v_l * v_m
        p_l = p_base.unsqueeze(2).unsqueeze(-1).expand(B, L, L, 1)
        p_m = p_base.unsqueeze(1).unsqueeze(-1).expand(B, L, L, 1)
        pair_feat = torch.cat([v_l, v_m, v_prod, p_l, p_m], dim=-1)
        A = torch.sigmoid(self.edge_mlp(pair_feat)).squeeze(-1)
        eye = torch.eye(L, device=label_nodes.device).unsqueeze(0)
        A = A * (1.0 - eye) + eye
        return normalize_adjacency(A)

class GraphPropagationLayer(nn.Module):
    def __init__(self, graph_dim: int, dropout: float = 0.1):
        super().__init__()
        self.linear_self = nn.Linear(graph_dim, graph_dim)
        self.linear_neigh = nn.Linear(graph_dim, graph_dim)
        self.norm = nn.LayerNorm(graph_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, X, A):
        neigh = torch.bmm(A, X)
        out = self.linear_self(X) + self.linear_neigh(neigh)
        out = F.gelu(out)
        out = self.dropout(out)
        out = self.norm(out + X)
        return out

class GraphRefiner(nn.Module):
    def __init__(self, graph_dim: int, num_layers: int, dropout: float = 0.1):
        super().__init__()
        self.layers = nn.ModuleList([
            GraphPropagationLayer(graph_dim, dropout=dropout)
            for _ in range(num_layers)
        ])

    def forward(self, X, A):
        for layer in self.layers:
            X = layer(X, A)
        return X

def binary_entropy_from_probs(p, eps=1e-8):
    p = p.clamp(eps, 1.0 - eps)
    return -(p * torch.log(p) + (1.0 - p) * torch.log(1.0 - p))

def expand_global_graph(global_graph, batch_size, device):
    return global_graph.to(device).unsqueeze(0).expand(batch_size, -1, -1)

class GraphFusion(nn.Module):
    """
    Addresses Issue 3: Uncertainty-aware fusion and diagnostics.
    """
    def __init__(self, global_graph_enabled: bool = True, instance_graph_enabled: bool = True, use_uncertainty_fusion: bool = True):
        super().__init__()
        self.global_graph_enabled = global_graph_enabled
        self.instance_graph_enabled = instance_graph_enabled
        self.use_uncertainty_fusion = use_uncertainty_fusion

    def forward(self, A_inst, A_global, p_base):
        B, L, _ = A_inst.shape
        
        if not self.global_graph_enabled:
            return A_inst
        
        if not self.instance_graph_enabled:
            return A_global

        if self.use_uncertainty_fusion:
            u = binary_entropy_from_probs(p_base) # [B, L]
            r = torch.exp(-u) # Confidence
            # Edge-wise confidence fusion
            R = 0.5 * (r.unsqueeze(2) + r.unsqueeze(1))
            A_final = R * A_inst + (1.0 - R) * A_global
            return normalize_adjacency(A_final)
        else:
            # Simple averaging fusion
            A_final = 0.5 * (A_inst + A_global)
            return normalize_adjacency(A_final)
