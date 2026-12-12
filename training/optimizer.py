import torch
from transformers import get_linear_schedule_with_warmup

def build_optimizer(model, learning_rate: float, weight_decay: float):
    return torch.optim.AdamW(
        model.parameters(), 
        lr=learning_rate,
        weight_decay=weight_decay
    )

def build_scheduler(optimizer, num_warmup_steps: int, num_training_steps: int):
    return get_linear_schedule_with_warmup(
        optimizer, 
        num_warmup_steps=num_warmup_steps, 
        num_training_steps=num_training_steps
    )
