import numpy as np

def compute_ece_multilabel(y_true, y_prob, n_bins: int = 15):
    y_true = np.asarray(y_true).astype(int).reshape(-1)
    y_prob = np.asarray(y_prob).astype(float).reshape(-1)
    y_prob = np.clip(y_prob, 1e-7, 1.0 - 1e-7)

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bin_details = []
    
    for i in range(n_bins):
        bin_mask = (y_prob > bins[i]) & (y_prob <= bins[i+1])
        if np.any(bin_mask):
            bin_prob = y_prob[bin_mask]
            bin_true = y_true[bin_mask]
            bin_acc = np.mean(bin_true)
            bin_conf = np.mean(bin_prob)
            bin_count = np.sum(bin_mask)
            ece += np.abs(bin_acc - bin_conf) * bin_count
            bin_details.append({
                "bin_low": bins[i],
                "bin_high": bins[i+1],
                "accuracy": float(bin_acc),
                "confidence": float(bin_conf),
                "count": int(bin_count)
            })
    
    return float(ece / len(y_prob)), bin_details

def compute_brier_score(y_true, y_prob):
    return float(np.mean((y_true - y_prob)**2))
