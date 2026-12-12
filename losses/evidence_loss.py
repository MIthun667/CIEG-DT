import torch

def evidence_entropy_loss(evidence_alpha, eps: float = 1e-8):
    if evidence_alpha is None:
        return torch.tensor(0.0)
    alpha = evidence_alpha.clamp(eps, 1.0)
    entropy = -(alpha * torch.log(alpha)).sum(dim=-1)
    return entropy.mean()
