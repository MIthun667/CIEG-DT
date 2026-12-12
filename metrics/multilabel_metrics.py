import numpy as np
import pandas as pd
from sklearn.metrics import (
    f1_score,
    average_precision_score,
    jaccard_score,
    hamming_loss,
    label_ranking_loss,
    coverage_error,
    label_ranking_average_precision_score,
)
from typing import Dict, Any, List

from metrics.per_label import compute_per_label_metrics
from metrics.risk_coverage import compute_risk_coverage

def safe_average_precision(y_true, y_prob):
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    ap_scores = []
    for j in range(y_true.shape[1]):
        if y_true[:, j].sum() == 0:
            continue
        try:
            ap_scores.append(average_precision_score(y_true[:, j], y_prob[:, j]))
        except Exception:
            pass
    return float(np.mean(ap_scores)) if ap_scores else 0.0

def compute_metrics(y_true, y_prob, thresholds=None, base_threshold=0.5):
    """
    Computes metrics for both fixed and dynamic thresholds (Issue 5).
    """
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    
    # Fixed threshold 0.5
    y_pred_fixed = (y_prob >= base_threshold).astype(int)
    
    # Dynamic threshold
    if thresholds is not None:
        y_pred_dyn = (y_prob >= thresholds).astype(int)
    else:
        y_pred_dyn = y_pred_fixed

    metrics = {}
    
    # Metrics with fixed threshold
    metrics['fixed'] = {
        "micro_f1": float(f1_score(y_true, y_pred_fixed, average="micro")),
        "macro_f1": float(f1_score(y_true, y_pred_fixed, average="macro")),
        "jaccard": float(jaccard_score(y_true, y_pred_fixed, average="samples")),
        "hamming_loss": float(hamming_loss(y_true, y_pred_fixed)),
    }

    # Metrics with dynamic threshold
    metrics['dynamic'] = {
        "micro_f1": float(f1_score(y_true, y_pred_dyn, average="micro")),
        "macro_f1": float(f1_score(y_true, y_pred_dyn, average="macro")),
        "jaccard": float(jaccard_score(y_true, y_pred_dyn, average="samples")),
        "hamming_loss": float(hamming_loss(y_true, y_pred_dyn)),
    }

    # Threshold-independent metrics
    metrics['rank'] = {
        "avg_precision": safe_average_precision(y_true, y_prob),
        "ranking_loss": float(label_ranking_loss(y_true, y_prob)),
        "coverage_error": float(coverage_error(y_true, y_prob)),
        "lrap": float(label_ranking_average_precision_score(y_true, y_prob)),
    }

    return metrics
