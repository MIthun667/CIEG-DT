import torch
import torch.nn.functional as F

def evidence_intervention_loss(
    model, batch, outputs, tokenizer, config
):
    from models.evidence_intervention import create_evidence_masked_batch
    
    if not config['intervention']['enabled']:
        return torch.tensor(0.0).to(outputs['probs_final'].device), {"n_interv": 0}

    evidence_alpha = outputs.get("evidence_alpha")
    if evidence_alpha is None:
        return torch.tensor(0.0).to(outputs['probs_final'].device), {"n_interv": 0}

    input_ids = batch["input_ids"]
    attention_mask = batch["attention_mask"]
    labels = batch["labels"]

    interv_batch = create_evidence_masked_batch(
        input_ids=input_ids,
        attention_mask=attention_mask,
        evidence_alpha=evidence_alpha,
        labels=labels,
        tokenizer=tokenizer,
        top_k=config['intervention']['top_k'],
        max_mask_ratio=config['intervention']['max_mask_ratio'],
        mask_positive_labels_only=config['intervention']['mask_positive_labels_only'],
        max_intervention_labels_per_sample=config['intervention']['max_intervention_labels_per_sample']
    )

    if interv_batch is None:
        return torch.tensor(0.0).to(outputs['probs_final'].device), {"n_interv": 0}

    interv_inputs = {
        "input_ids": interv_batch["input_ids"],
        "attention_mask": interv_batch["attention_mask"],
    }

    with torch.amp.autocast('cuda', enabled=config['training'].get('use_amp', True)):
        interv_out = model(**interv_inputs, return_interpretability=False)

    p_orig = outputs["probs_final"]
    A_orig = outputs["instance_graph"]
    p_interv = interv_out["probs_final"]
    A_interv = interv_out["instance_graph"]

    source_idx = interv_batch["source_indices"]
    target_labels = interv_batch["target_labels"]
    device = p_interv.device

    p_orig_target = p_orig[source_idx, target_labels]
    p_interv_target = p_interv[torch.arange(p_interv.size(0), device=device), target_labels]

    pred_loss = F.relu(p_interv_target - p_orig_target + config['intervention']['margin_pred']).mean()

    # Graph level: edges to the intervened label should not increase much
    graph_losses = []
    for j in range(p_interv.size(0)):
        src = source_idx[j]
        lab = target_labels[j]
        orig_edges = A_orig[src, lab, :]
        interv_edges = A_interv[j, lab, :]
        g_loss = F.relu(interv_edges - orig_edges + config['intervention']['margin_graph']).mean()
        graph_losses.append(g_loss)

    graph_loss = torch.stack(graph_losses).mean() if graph_losses else torch.tensor(0.0).to(device)
    total = pred_loss + config['losses']['lambda_intervention_graph'] * graph_loss

    return total, {
        "n_interv": int(p_interv.size(0)),
        "interv_pred_loss": float(pred_loss.detach().cpu()),
        "interv_graph_loss": float(graph_loss.detach().cpu()),
    }
