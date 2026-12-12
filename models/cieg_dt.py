import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoConfig
from typing import Dict, Any, List, Optional
from models.evidence import LabelEvidenceExtractor
from models.graph import InstanceGraphBuilder, GraphRefiner, GraphFusion, expand_global_graph, binary_entropy_from_probs
from models.threshold import DynamicThresholdModule
from data.label_graph import normalize_adjacency

class CIEGDTModel(nn.Module):
    def __init__(
        self,
        config: Dict[str, Any],
        num_labels: int,
        global_graph: torch.Tensor,
        label_priors: torch.Tensor,
        use_evidence: bool = True,
        use_instance_graph: bool = True,
        use_uncertainty_fusion: bool = True,
        use_dynamic_threshold: bool = True
    ):
        super().__init__()
        self.config = config
        self.num_labels = num_labels
        self.use_evidence = use_evidence
        self.use_instance_graph = use_instance_graph
        self.use_uncertainty_fusion = use_uncertainty_fusion
        self.use_dynamic_threshold = use_dynamic_threshold

        model_name = config['model']['name']
        self.encoder_config = AutoConfig.from_pretrained(model_name)
        self.encoder = AutoModel.from_pretrained(model_name, config=self.encoder_config)
        hidden_dim = self.encoder_config.hidden_size
        self.hidden_dim = hidden_dim

        self.dropout = nn.Dropout(config['model']['dropout'])
        self.base_classifier = nn.Linear(hidden_dim, num_labels)

        self.evidence_extractor = LabelEvidenceExtractor(
            hidden_dim=hidden_dim,
            num_labels=num_labels,
            scorer_type=config['model'].get('scorer_type', 'direct'),
            evidence_dim=config['model'].get('evidence_dim'),
            dropout=config['model']['dropout']
        )

        self.label_embeddings = nn.Embedding(num_labels, config['model']['label_emb_dim'])
        
        self.node_projector = nn.Sequential(
            nn.Linear(hidden_dim + config['model']['label_emb_dim'], config['model']['graph_dim']),
            nn.GELU(),
            nn.Dropout(config['model']['dropout']),
            nn.LayerNorm(config['model']['graph_dim']),
        )

        self.instance_graph_builder = InstanceGraphBuilder(
            graph_dim=config['model']['graph_dim'],
            hidden_dim=config['model']['graph_dim'],
            dropout=config['model']['dropout'],
        )

        self.graph_fusion = GraphFusion(
            global_graph_enabled=config['graph'].get('global_graph_enabled', True),
            instance_graph_enabled=config['graph'].get('instance_graph_enabled', True),
            use_uncertainty_fusion=use_uncertainty_fusion
        )

        self.graph_refiner = GraphRefiner(
            graph_dim=config['model']['graph_dim'],
            num_layers=config['model']['graph_layers'],
            dropout=config['model']['dropout'],
        )

        self.graph_output = nn.Linear(config['model']['graph_dim'], 1)

        self.dynamic_threshold = DynamicThresholdModule(
            graph_dim=config['model']['graph_dim'],
            hidden_dim=max(64, config['model']['graph_dim'] // 2),
            dropout=config['model']['dropout'],
            min_threshold=config['threshold']['min_threshold'],
            max_threshold=config['threshold']['max_threshold'],
            base_threshold=config['threshold']['base_threshold']
        )

        self.register_buffer("global_graph", normalize_adjacency(global_graph.float()))
        self.register_buffer("label_priors", label_priors.float())
        self.graph_scale = nn.Parameter(torch.tensor(float(config['model']['graph_refine_scale'])))

    def masked_mean_pooling(self, hidden_states, attention_mask):
        mask = attention_mask.unsqueeze(-1).float()
        summed = (hidden_states * mask).sum(dim=1)
        denom = mask.sum(dim=1).clamp(min=1e-8)
        return summed / denom

    def forward(
        self,
        input_ids,
        attention_mask,
        token_type_ids=None,
        return_interpretability: bool = False,
    ):
        encoder_kwargs = {"input_ids": input_ids, "attention_mask": attention_mask}
        if token_type_ids is not None:
            encoder_kwargs["token_type_ids"] = token_type_ids

        enc_out = self.encoder(**encoder_kwargs)
        H = enc_out.last_hidden_state
        sent = self.masked_mean_pooling(H, attention_mask)
        sent = self.dropout(sent)

        z_base = self.base_classifier(sent)
        p_base = torch.sigmoid(z_base)

        B, T, D = H.shape
        L = self.num_labels
        label_ids = torch.arange(L, device=H.device)
        label_emb = self.label_embeddings(label_ids).unsqueeze(0).expand(B, L, -1)

        if self.use_evidence:
            evidence_alpha, label_text_vectors = self.evidence_extractor(H, attention_mask)
        else:
            evidence_alpha = None
            label_text_vectors = sent.unsqueeze(1).expand(B, L, D)

        node_input = torch.cat([label_text_vectors, label_emb], dim=-1)
        label_nodes = self.node_projector(node_input)

        device = H.device
        A_global = expand_global_graph(self.global_graph, B, device)
        
        if self.use_instance_graph:
            A_inst = self.instance_graph_builder(label_nodes, p_base)
        else:
            A_inst = A_global

        A_final = self.graph_fusion(A_inst, A_global, p_base)

        if self.use_instance_graph:
            graph_nodes = self.graph_refiner(label_nodes, A_final)
            z_graph = self.graph_output(graph_nodes).squeeze(-1)
            z_final = z_base + self.graph_scale * z_graph
        else:
            graph_nodes = label_nodes
            z_graph = torch.zeros_like(z_base)
            z_final = z_base

        p_final = torch.sigmoid(z_final)
        uncertainty = binary_entropy_from_probs(p_final)

        if self.use_dynamic_threshold:
            tau = self.dynamic_threshold(
                graph_nodes=graph_nodes,
                p_final=p_final,
                uncertainty=uncertainty,
                label_priors=self.label_priors,
            )
        else:
            tau = torch.full_like(p_final, float(self.config['threshold']['base_threshold']))

        # Fixed and Dynamic predictions
        preds_fixed = (p_final >= self.config['threshold']['base_threshold']).long()
        preds_dynamic = (p_final >= tau).long()

        out = {
            "logits": z_final,
            "probs": p_final,
            "base_logits": z_base,
            "base_probs": p_base,
            "graph_logits": z_graph,
            "logits_final": z_final,
            "probs_final": p_final,
            "thresholds": tau,
            "preds_fixed": preds_fixed,
            "preds_dynamic": preds_dynamic,
            "uncertainty": uncertainty,
            "graph_nodes": graph_nodes,
            "label_nodes": label_nodes,
            "instance_graph": A_inst,
            "final_graph": A_final,
            "global_graph": A_global,
            "graph_regularization_target": A_global.detach() if self.config['graph'].get('detach_global_graph', True) else A_global
        }
        if return_interpretability:
            out["evidence_alpha"] = evidence_alpha
            out["label_text_vectors"] = label_text_vectors
            out["hidden_states"] = H

        return out

    @torch.no_grad()
    def predict(self, input_ids, attention_mask, token_type_ids=None):
        self.eval()
        out = self.forward(input_ids, attention_mask, token_type_ids)
        return out
