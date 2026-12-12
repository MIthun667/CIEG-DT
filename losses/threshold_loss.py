import torch
import torch.nn.functional as F

def threshold_training_loss(probs, thresholds, labels, temperature: float = 0.10):
    threshold_logits = (probs - thresholds) / max(float(temperature), 1e-6)
    return F.binary_cross_entropy_with_logits(threshold_logits, labels.float())
