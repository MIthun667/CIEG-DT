import torch
import torch.nn.functional as F
from typing import Dict, Any, Tuple

from losses.evidence_loss import evidence_entropy_loss
from losses.graph_loss import graph_regularization_loss
from losses.threshold_loss import threshold_training_loss
from losses.calibration_loss import brier_loss
from losses.intervention_loss import evidence_intervention_loss

class CIEGDTLoss(torch.nn.Module):
    def __init__(self, config: Dict[str, Any], pos_weight: torch.Tensor):
        super().__init__()
        self.config = config
        self.register_buffer("pos_weight", pos_weight)

    def forward(self, model, batch, outputs, tokenizer):
        labels = batch["labels"]
        probs = outputs["probs_final"]
        logits = outputs["logits_final"]
        thresholds = outputs["thresholds"]
        device = logits.device

        bce = F.binary_cross_entropy_with_logits(
            logits, labels, pos_weight=self.pos_weight.to(device)
        )

        # Graph regularization safeguard
        if self.config['graph'].get('regularization_enabled', True):
            target = outputs['graph_regularization_target']
            l_graph = graph_regularization_loss(outputs["instance_graph"], target)
        else:
            l_graph = torch.tensor(0.0).to(device)

        l_evid = evidence_entropy_loss(outputs.get("evidence_alpha")) if self.config['evidence']['enabled'] else torch.tensor(0.0).to(device)
        
        l_interv, interv_stats = evidence_intervention_loss(
            model, batch, outputs, tokenizer, self.config
        )

        if self.config['threshold']['enabled']:
            l_thr = threshold_training_loss(
                probs, thresholds, labels, self.config['threshold']['temperature']
            )
            if self.config['threshold'].get('regularize_to_base', True):
                l_thr_reg = F.mse_loss(thresholds, torch.full_like(thresholds, self.config['threshold']['base_threshold']))
                l_thr = l_thr + self.config['threshold']['lambda_threshold_reg'] * l_thr_reg
        else:
            l_thr = torch.tensor(0.0).to(device)

        l_cal = brier_loss(probs, labels) if self.config['losses']['lambda_calibration'] > 0 else torch.tensor(0.0).to(device)

        total = (
            bce
            + self.config['losses']['lambda_graph'] * l_graph
            + self.config['losses']['lambda_evidence'] * l_evid
            + self.config['losses']['lambda_intervention'] * l_interv
            + self.config['losses']['lambda_threshold'] * l_thr
            + self.config['losses']['lambda_calibration'] * l_cal
        )

        loss_dict = {
            "loss_total": float(total.detach().cpu()),
            "loss_bce": float(bce.detach().cpu()),
            "loss_graph": float(l_graph.detach().cpu()),
            "loss_evidence": float(l_evid.detach().cpu()),
            "loss_intervention": float(l_interv.detach().cpu()),
            "loss_threshold": float(l_thr.detach().cpu()),
            "loss_calibration": float(l_cal.detach().cpu()),
            "n_intervention": interv_stats.get("n_interv", 0),
            "graph_loss_ratio_to_bce": float(l_graph.item() / (bce.item() + 1e-8))
        }
        return total, loss_dict
