import torch
import numpy as np
import pandas as pd
from typing import List

def compute_pos_weight(train_df: pd.DataFrame, label_cols: List[str]) -> torch.Tensor:
    y = train_df[label_cols].values.astype(np.float32)
    pos = y.sum(axis=0)
    neg = len(y) - pos
    pos_weight = neg / (pos + 1e-8)
    pos_weight = np.clip(pos_weight, 1.0, 20.0)
    return torch.tensor(pos_weight, dtype=torch.float32)

def set_seed(seed: int = 42):
    import random
    import os
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
