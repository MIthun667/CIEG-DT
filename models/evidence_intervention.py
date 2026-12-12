import torch
from typing import Dict, Any, List, Optional

def create_evidence_masked_batch(
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    evidence_alpha: torch.Tensor,
    labels: torch.Tensor,
    tokenizer: Any,
    top_k: int = 3,
    max_mask_ratio: float = 0.2,
    mask_positive_labels_only: bool = True,
    max_intervention_labels_per_sample: int = 2
) -> Optional[Dict[str, torch.Tensor]]:
    """
    Addresses Issue 1: Rename to Evidence-Masked Intervention.
    Performs evidence-token masking to test model dependence on evidence-bearing tokens.
    It does NOT generate linguistically valid alternative Arabic text.
    """
    device = input_ids.device
    B, T = input_ids.shape
    L = labels.shape[1]

    mask_token_id = tokenizer.mask_token_id
    if mask_token_id is None:
        mask_token_id = tokenizer.unk_token_id
    if mask_token_id is None:
        mask_token_id = tokenizer.pad_token_id

    cf_input_ids = []
    cf_attention_masks = []
    cf_target_labels = []
    cf_source_indices = []

    alpha_cpu = evidence_alpha.detach().float().cpu()
    labels_cpu = labels.detach().float().cpu()
    input_cpu = input_ids.detach().cpu()
    mask_cpu = attention_mask.detach().cpu()

    for b in range(B):
        if mask_positive_labels_only:
            pos_labels = torch.where(labels_cpu[b] > 0.5)[0].tolist()
        else:
            pos_labels = list(range(L))

        if len(pos_labels) == 0:
            continue

        pos_labels = pos_labels[:max_intervention_labels_per_sample]
        valid_positions = torch.where(mask_cpu[b] > 0)[0].tolist()
        
        # Exclude CLS/SEP
        if len(valid_positions) > 2:
            valid_positions = valid_positions[1:-1]

        if len(valid_positions) == 0:
            continue

        max_allowed_mask = int(len(valid_positions) * max_mask_ratio)
        k = min(top_k, max_allowed_mask)
        if k < 1: k = 1

        for lab in pos_labels:
            scores = alpha_cpu[b, lab].clone()
            
            # Mask out invalid positions by setting scores very low
            invalid = torch.ones(T, dtype=torch.bool)
            invalid[valid_positions] = False
            scores[invalid] = -1.0

            top_pos = torch.topk(scores, k=k).indices.tolist()

            cf_ids = input_cpu[b].clone()
            for pos in top_pos:
                cf_ids[pos] = mask_token_id

            cf_input_ids.append(cf_ids)
            cf_attention_masks.append(mask_cpu[b].clone())
            cf_target_labels.append(lab)
            cf_source_indices.append(b)

    if len(cf_input_ids) == 0:
        return None

    return {
        "input_ids": torch.stack(cf_input_ids, dim=0).to(device),
        "attention_mask": torch.stack(cf_attention_masks, dim=0).to(device),
        "target_labels": torch.tensor(cf_target_labels, dtype=torch.long, device=device),
        "source_indices": torch.tensor(cf_source_indices, dtype=torch.long, device=device),
    }
