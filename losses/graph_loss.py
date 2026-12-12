import torch
import torch.nn.functional as F

def graph_regularization_loss(A_inst, A_target):
    if A_inst is None or A_target is None:
        return torch.tensor(0.0)
    return F.mse_loss(A_inst, A_target)
