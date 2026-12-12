import torch
import numpy as np
import pandas as pd
from typing import List, Tuple, Dict, Any

def normalize_adjacency(A: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    if A.dim() == 2:
        return A / (A.sum(dim=-1, keepdim=True) + eps)
    return A / (A.sum(dim=-1, keepdim=True) + eps)

def build_global_label_graph(
    train_df: pd.DataFrame,
    label_cols: List[str],
    smoothing: float = 1.0,
    add_self_loops: bool = True,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    y = train_df[label_cols].values.astype(np.float32)
    L = len(label_cols)
    n_samples = len(y)

    cooc = y.T @ y
    counts = y.sum(axis=0).reshape(-1, 1)

    # Conditional probability: P(m|l) = count(l and m) / count(l)
    A = (cooc + smoothing) / (counts + smoothing * L)

    if add_self_loops:
        np.fill_diagonal(A, 1.0)

    # Diagnostics
    label_freqs = y.mean(axis=0)
    
    # Entropy of the graph (row-wise)
    A_norm = A / A.sum(axis=1, keepdims=True)
    entropy = -np.sum(A_norm * np.log(A_norm + 1e-8), axis=1)
    
    diagnostics = {
        "label_frequency": {lab: float(f) for lab, f in zip(label_cols, label_freqs)},
        "label_counts": {lab: int(c) for lab, c in zip(label_cols, counts.flatten())},
        "graph_density": float((cooc > 0).sum() / (L * L)),
        "average_entropy": float(np.mean(entropy)),
        "entropy_per_label": {lab: float(e) for lab, e in zip(label_cols, entropy)},
        "n_samples": n_samples,
    }

    return torch.tensor(A, dtype=torch.float32), diagnostics

def get_rare_label_mask(train_df: pd.DataFrame, label_cols: List[str], rare_quantile: float = 0.33):
    counts = train_df[label_cols].sum(axis=0).values.astype(float)
    threshold = np.quantile(counts, rare_quantile)
    rare_mask = counts <= threshold
    return rare_mask, counts, threshold
