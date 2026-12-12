import torch
import numpy as np
from metrics.multilabel_metrics import compute_metrics, compute_per_label_metrics, compute_risk_coverage
from metrics.calibration import compute_ece_multilabel, compute_brier_score

class Evaluator:
    def __init__(self, config, model, label_cols, device):
        self.config = config
        self.model = model
        self.label_cols = label_cols
        self.device = device

    @torch.no_grad()
    def evaluate(self, loader, max_batches=None):
        self.model.eval()
        all_probs = []
        all_labels = []
        all_thresholds = []
        
        valid_keys = ['input_ids', 'attention_mask', 'token_type_ids']

        for batch_idx, batch in enumerate(loader):
            if max_batches and batch_idx >= max_batches:
                break
                
            model_inputs = {k: v.to(self.device) for k, v in batch.items() if k in valid_keys}
            labels = batch['labels'].to(self.device)
            
            outputs = self.model(**model_inputs)
            
            all_probs.append(outputs['probs_final'].cpu().numpy())
            all_labels.append(labels.cpu().numpy())
            all_thresholds.append(outputs['thresholds'].cpu().numpy())

        all_probs = np.concatenate(all_probs, axis=0)
        all_labels = np.concatenate(all_labels, axis=0)
        all_thresholds = np.concatenate(all_thresholds, axis=0)

        metrics = compute_metrics(
            all_labels, 
            all_probs, 
            all_thresholds, 
            self.config['threshold']['base_threshold']
        )
        
        ece, bin_details = compute_ece_multilabel(all_labels, all_probs)
        metrics['ece'] = ece
        metrics['ece_bins'] = bin_details
        metrics['brier'] = compute_brier_score(all_labels, all_probs)
        
        coverage, risk = compute_risk_coverage(all_labels, all_probs)
        metrics['risk_coverage'] = {"coverage": coverage.tolist(), "risk": risk.tolist()}
        
        per_label = compute_per_label_metrics(all_labels, all_probs, all_thresholds, self.label_cols)

        return metrics, per_label, all_probs, all_labels, all_thresholds
