import torch

def brier_loss(probs, labels):
    return torch.mean((probs - labels) ** 2)
