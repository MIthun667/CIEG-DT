import numpy as np

def compute_risk_coverage(y_true, y_prob):
    """
    Computes risk-coverage curve data.
    """
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    
    # Flatten for overall confidence
    confs = y_prob.flatten()
    corrects = (y_true.flatten() == (confs >= 0.5).astype(int)).astype(float)
    
    sorted_idx = np.argsort(confs)[::-1]
    sorted_corrects = corrects[sorted_idx]
    
    coverage = np.linspace(0, 1, len(confs))
    risk = 1 - np.cumsum(sorted_corrects) / (np.arange(len(confs)) + 1)
    
    return coverage, risk
