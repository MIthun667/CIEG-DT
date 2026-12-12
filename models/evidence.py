import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Any, Tuple, Optional, List

class LabelEvidenceExtractor(nn.Module):
    """
    Computes label-specific token evidence and label-specific text representations.
    Addresses Issue 4: Meaningful evidence_dim and scorer modes.
    Addresses Issue 2: Evidence diagnostics and sparsity.
    """
    def __init__(
        self, 
        hidden_dim: int, 
        num_labels: int, 
        scorer_type: str = "direct",
        evidence_dim: Optional[int] = None,
        dropout: float = 0.1,
        exclude_special_tokens: bool = True,
        exclude_padding_tokens: bool = True
    ):
        super().__init__()
        self.num_labels = num_labels
        self.scorer_type = scorer_type
        self.evidence_dim = evidence_dim
        self.dropout = nn.Dropout(dropout)
        self.exclude_special_tokens = exclude_special_tokens
        self.exclude_padding_tokens = exclude_padding_tokens

        if scorer_type == "direct":
            self.evidence_scorer = nn.Linear(hidden_dim, num_labels)
        elif scorer_type == "projected":
            if evidence_dim is None:
                raise ValueError("evidence_dim must be provided if scorer_type is 'projected'")
            self.evidence_scorer = nn.Sequential(
                nn.Linear(hidden_dim, evidence_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(evidence_dim, num_labels)
            )
        else:
            raise ValueError(f"Unknown scorer_type: {scorer_type}")

    def forward(self, H, attention_mask):
        """
        H: [B, T, D]
        attention_mask: [B, T]
        """
        B, T, D = H.shape
        H_drop = self.dropout(H)

        # [B, T, L] -> [B, L, T]
        scores = self.evidence_scorer(H_drop).transpose(1, 2)

        # Masking tokens
        mask = attention_mask.unsqueeze(1).bool() # [B, 1, T]
        
        if self.exclude_padding_tokens:
            scores = scores.masked_fill(~mask, -1e4)
            
        # label-specific token distribution
        alpha = torch.softmax(scores, dim=-1)  # [B, L, T]

        # weighted sum over tokens
        label_text_vectors = torch.bmm(alpha, H)  # [B, L, D]

        return alpha, label_text_vectors

    def get_diagnostics(self, alpha: torch.Tensor, attention_mask: torch.Tensor, label_cols: List[str], input_ids: torch.Tensor = None, tokenizer = None) -> Dict[str, Any]:
        """
        Addresses Issue 2: Comprehensive evidence diagnostics.
        """
        B, L, T = alpha.shape
        alpha_cpu = alpha.detach().cpu()
        mask_cpu = attention_mask.detach().cpu().bool()
        
        # Entropy per label
        # We need to compute entropy only over valid tokens
        eps = 1e-8
        valid_alpha = alpha_cpu / (alpha_cpu.sum(dim=-1, keepdim=True) + eps)
        entropy = -(valid_alpha * torch.log(valid_alpha + eps)).sum(dim=-1) # [B, L]
        avg_entropy = entropy.mean(dim=0)
        
        # Concentration: max mass on a single token
        concentration = alpha_cpu.max(dim=-1)[0].mean(dim=0)
        
        # Evidence overlap: mean cosine similarity between label evidence distributions
        overlap_matrix = torch.zeros((L, L))
        for i in range(L):
            for j in range(L):
                overlap_matrix[i, j] = F.cosine_similarity(alpha_cpu[:, i, :], alpha_cpu[:, j, :], dim=-1).mean()
        
        diagnostics = {
            "avg_entropy_per_label": {lab: float(e) for lab, e in zip(label_cols, avg_entropy)},
            "concentration_per_label": {lab: float(c) for lab, c in zip(label_cols, concentration)},
            "mean_entropy": float(avg_entropy.mean()),
            "mean_overlap": float(overlap_matrix.mean()),
            "label_overlap_matrix": overlap_matrix.tolist()
        }
        
        # Top-k tokens per label
        if input_ids is not None and tokenizer is not None:
            top_k = 5
            examples = []
            for b in range(min(B, 5)):
                sample_top_k = {}
                for l, lab in enumerate(label_cols):
                    vals, idxs = torch.topk(alpha_cpu[b, l], k=min(top_k, T))
                    tokens = [tokenizer.convert_ids_to_tokens(input_ids[b, i].item()) for i in idxs]
                    sample_top_k[lab] = tokens
                examples.append(sample_top_k)
            diagnostics["top_k_examples"] = examples
            
        return diagnostics
