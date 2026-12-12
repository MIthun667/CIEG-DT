import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, average_precision_score

def compute_per_label_metrics(y_true, y_prob, thresholds, label_cols):
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    thresholds = np.asarray(thresholds)
    
    res = []
    for i, col in enumerate(label_cols):
        y_t = y_true[:, i]
        y_p = y_prob[:, i]
        tau = thresholds[:, i] if thresholds.ndim == 2 else thresholds[i]
        
        y_pred = (y_p >= tau).astype(int)
        
        f1 = f1_score(y_t, y_pred) if y_t.sum() > 0 else 0.0
        ap = average_precision_score(y_t, y_p) if y_t.sum() > 0 else 0.0
        
        res.append({
            "label": col,
            "f1": float(f1),
            "ap": float(ap),
            "mean_prob": float(y_p.mean()),
            "mean_threshold": float(tau.mean()) if isinstance(tau, np.ndarray) else float(tau),
            "support": int(y_t.sum())
        })
    return pd.DataFrame(res)
