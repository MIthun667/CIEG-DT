import os
import argparse
import yaml
import json
import torch
import warnings
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, Any, List

import transformers
transformers.logging.set_verbosity_error()
transformers.utils.logging.disable_progress_bar()
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
from sklearn.exceptions import UndefinedMetricWarning
warnings.filterwarnings("ignore", category=UndefinedMetricWarning)

from data.datamodule import DataModule
from models.cieg_dt import CIEGDTModel
from training.trainer import Trainer
from training.seed import set_seed
from training.optimizer import build_optimizer, build_scheduler
from training.checkpointing import save_checkpoint, load_checkpoint

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--ablation", type=str, default="full_cieg_dt")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--max_train_batches", type=int, default=None)
    parser.add_argument("--max_eval_batches", type=int, default=None)
    parser.add_argument("--output_dir", type=str, default="outputs/results")
    parser.add_argument("--device", type=str, default="cuda")
    return parser.parse_args()

def deep_merge(dict1, dict2):
    for key, value in dict2.items():
        if isinstance(value, dict) and key in dict1 and isinstance(dict1[key], dict):
            deep_merge(dict1[key], value)
        else:
            dict1[key] = value
    return dict1

def validate_config(config: Dict[str, Any]) -> List[str]:
    warnings = []
    model_cfg = config.get('model', {})
    if model_cfg.get('scorer_type') == 'projected' and not model_cfg.get('evidence_dim'):
        warnings.append("scorer_type is 'projected' but evidence_dim is missing or null.")
    if model_cfg.get('scorer_type') == 'direct' and model_cfg.get('evidence_dim'):
        warnings.append(f"scorer_type is 'direct' but evidence_dim={model_cfg.get('evidence_dim')} is set. It will be ignored.")
    
    threshold_cfg = config.get('threshold', {})
    if threshold_cfg.get('min_threshold', 0) > threshold_cfg.get('max_threshold', 1):
        warnings.append(f"min_threshold ({threshold_cfg.get('min_threshold')}) > max_threshold ({threshold_cfg.get('max_threshold')})")
    
    return warnings

def load_config(args) -> Dict[str, Any]:
    with open(args.config, "r") as f:
        config = yaml.safe_load(f)
    
    # Load model config
    model_cfg_path = config.get('model_config_path')
    if model_cfg_path:
        with open(model_cfg_path, "r") as f:
            model_cfg = yaml.safe_load(f)
        config['model'] = deep_merge(model_cfg, config.get('model', {}))

    # Load ablation config
    ablation_cfg_path = "configs/ablations.yaml"
    if os.path.exists(ablation_cfg_path):
        with open(ablation_cfg_path, "r") as f:
            ablations = yaml.safe_load(f)
        if args.ablation in ablations:
            config = deep_merge(config, ablations[args.ablation])
        else:
            print(f"Warning: Ablation '{args.ablation}' not found in {ablation_cfg_path}")
            
    if args.epochs:
        config['training']['epochs'] = args.epochs
    
    config['device'] = args.device
    config['seed'] = args.seed
    
    return config

def main():
    args = parse_args()
    set_seed(args.seed)

    config = load_config(args)
    config_warnings = validate_config(config)

    dataset_config_path = f"configs/datasets/{args.dataset}.yaml"
    with open(dataset_config_path, "r") as f:
        dataset_config = yaml.safe_load(f)

    # Create output dir
    run_dir = Path(args.output_dir) / args.dataset / args.ablation / str(args.seed)
    run_dir.mkdir(parents=True, exist_ok=True)
    
    # Save config and warnings
    with open(run_dir / "resolved_config.yaml", "w") as f:
        yaml.dump(config, f)
    with open(run_dir / "config_warnings.json", "w") as f:
        json.dump(config_warnings, f, indent=2)

    # Data
    dm = DataModule(config, dataset_config)
    bundle = dm.prepare_data()
    
    # Save dataset stats
    with open(run_dir / "dataset_stats.json", "w") as f:
        json.dump(bundle['dataset_stats'], f, indent=2)
    with open(run_dir / "rare_label_summary.json", "w") as f:
        json.dump(bundle['rare_label_summary'], f, indent=2)
        
    # Save global graph
    df_graph = pd.DataFrame(bundle['global_graph'].cpu().numpy(), columns=bundle['label_cols'], index=bundle['label_cols'])
    df_graph.to_csv(run_dir / "global_label_graph.csv")
    
    # Save global graph edges
    edges = []
    A = bundle['global_graph'].cpu().numpy()
    for i, l1 in enumerate(bundle['label_cols']):
        for j, l2 in enumerate(bundle['label_cols']):
            if A[i, j] > 0:
                edges.append({"source": l1, "target": l2, "weight": float(A[i, j])})
    pd.DataFrame(edges).to_csv(run_dir / "global_label_graph_edges.csv", index=False)

    # Model
    model = CIEGDTModel(
        config=config,
        num_labels=len(bundle['label_cols']),
        global_graph=bundle['global_graph'],
        label_priors=torch.tensor(list(bundle['graph_diagnostics']['label_frequency'].values())),
        use_evidence=config['model'].get('use_evidence', True),
        use_instance_graph=config['model'].get('use_instance_graph', True),
        use_uncertainty_fusion=config['graph'].get('use_uncertainty_fusion', True),
        use_dynamic_threshold=config['threshold'].get('enabled', True)
    )
    model.to(config['device'])

    # Optimizer & Scheduler
    optimizer = build_optimizer(
        model, 
        learning_rate=float(config['training']['learning_rate']),
        weight_decay=float(config['training']['weight_decay'])
    )
    
    num_train_steps = len(bundle['train_loader']) * config['training']['epochs']
    num_warmup_steps = int(num_train_steps * config['training']['warmup_ratio'])
    scheduler = build_scheduler(optimizer, num_warmup_steps, num_train_steps)

    trainer = Trainer(config, model, bundle, optimizer, scheduler)

    best_val_f1 = -1
    for epoch in range(config['training']['epochs']):
        train_loss, train_details = trainer.train_epoch(epoch, max_batches=args.max_train_batches)
        val_metrics, val_per_label, _, _, _ = trainer.evaluate(bundle['dev_loader'], max_batches=args.max_eval_batches)
        
        print(f"Epoch {epoch}: Train Loss {train_loss:.4f}, Val Macro-F1 (Dyn) {val_metrics['dynamic']['macro_f1']:.4f}")
        
        if val_metrics['dynamic']['macro_f1'] > best_val_f1:
            best_val_f1 = val_metrics['dynamic']['macro_f1']
            save_checkpoint(model, run_dir / "best_model.pt")

    # Final evaluation on test
    model = load_checkpoint(model, run_dir / "best_model.pt", device=config['device'])
    test_metrics, test_per_label, test_probs, test_labels, test_thresholds = trainer.evaluate(bundle['test_loader'], max_batches=args.max_eval_batches)
    
    # Required final metrics structure
    final_metrics = {
        "metrics_fixed_threshold": test_metrics['fixed'],
        "metrics_dynamic_threshold": test_metrics['dynamic'],
        "ranking_metrics": test_metrics['rank'],
        "calibration_metrics": {
            "ece": test_metrics['ece'],
            "brier": test_metrics['brier']
        },
        "per_label_metrics_summary": test_per_label.to_dict(orient="records"),
        "rare_label_metrics": {}
    }
    
    # Compute rare label metrics
    rare_labels = bundle['rare_label_summary']['rare_labels']
    rare_idx = [i for i, l in enumerate(bundle['label_cols']) if l in rare_labels]
    if rare_idx:
        from metrics.multilabel_metrics import compute_metrics as cm
        rare_m = cm(test_labels[:, rare_idx], test_probs[:, rare_idx], test_thresholds[:, rare_idx] if test_thresholds.ndim==2 else test_thresholds[rare_idx])
        final_metrics['rare_label_metrics'] = rare_m['dynamic']

    # Extra diagnostics on test set
    model.eval()
    sample_batch = next(iter(bundle['test_loader']))
    valid_keys = ['input_ids', 'attention_mask', 'token_type_ids']
    model_inputs = {k: v.to(config['device']) for k, v in sample_batch.items() if k in valid_keys}
    
    with torch.no_grad():
        outputs = model(**model_inputs, return_interpretability=True)
        
        # Evidence diagnostics
        if config['model'].get('use_evidence', True):
            evidence_diag = model.evidence_extractor.get_diagnostics(
                outputs['evidence_alpha'], 
                model_inputs['attention_mask'],
                bundle['label_cols'],
                model_inputs['input_ids'],
                bundle['tokenizer']
            )
            with open(run_dir / "evidence_diagnostics.json", "w") as f:
                json.dump(evidence_diag, f, indent=2)
            
            pd.DataFrame([{"label": l, "entropy": e} for l, e in evidence_diag['avg_entropy_per_label'].items()]).to_csv(run_dir / "label_wise_evidence_entropy.csv", index=False)

        # Instance graph summary
        inst_graph = outputs['instance_graph'].cpu()
        graph_summary = {
            "mean_edge_strength": float(inst_graph.mean()),
            "std_edge_strength": float(inst_graph.std()),
            "min_edge_strength": float(inst_graph.min()),
            "max_edge_strength": float(inst_graph.max()),
        }
        with open(run_dir / "instance_graph_summary.json", "w") as f:
            json.dump(graph_summary, f, indent=2)

        # Intervention diagnostics
        if config['intervention']['enabled']:
            from models.evidence_intervention import create_evidence_masked_batch
            interv_batch = create_evidence_masked_batch(
                model_inputs['input_ids'], model_inputs['attention_mask'],
                outputs['evidence_alpha'], sample_batch['labels'].to(config['device']),
                bundle['tokenizer'], config['intervention']['top_k']
            )
            if interv_batch:
                interv_diag = {
                    "n_intervened": len(interv_batch['source_indices']),
                    "avg_mask_ratio": float((interv_batch['input_ids'] == bundle['tokenizer'].mask_token_id).float().mean())
                }
                with open(run_dir / "intervention_diagnostics.json", "w") as f:
                    json.dump(interv_diag, f, indent=2)
                
                interv_examples = []
                for i in range(min(5, len(interv_batch['source_indices']))):
                    src_idx = interv_batch['source_indices'][i].item()
                    orig_text = bundle['tokenizer'].decode(model_inputs['input_ids'][src_idx], skip_special_tokens=True)
                    masked_text = bundle['tokenizer'].decode(interv_batch['input_ids'][i], skip_special_tokens=True)
                    interv_examples.append({
                        "original": orig_text,
                        "masked": masked_text,
                        "label": bundle['label_cols'][interv_batch['target_labels'][i].item()]
                    })
                pd.DataFrame(interv_examples).to_csv(run_dir / "intervention_examples.csv", index=False)

    # Save artifacts
    with open(run_dir / "final_metrics.json", "w") as f:
        json.dump(final_metrics, f, indent=2)
    
    test_per_label.to_csv(run_dir / "per_label_metrics.csv", index=False)
    
    # Save predictions
    preds_df = pd.DataFrame(test_probs, columns=[f"prob_{l}" for l in bundle['label_cols']])
    for i, l in enumerate(bundle['label_cols']):
        preds_df[f"gold_{l}"] = test_labels[:, i]
        preds_df[f"thresh_{l}"] = test_thresholds[:, i] if test_thresholds.ndim == 2 else test_thresholds[i]
        preds_df[f"pred_fixed_{l}"] = (test_probs[:, i] >= config['threshold']['base_threshold']).astype(int)
        preds_df[f"pred_dyn_{l}"] = (test_probs[:, i] >= (test_thresholds[:, i] if test_thresholds.ndim == 2 else test_thresholds[i])).astype(int)
    preds_df.to_csv(run_dir / "predictions.csv", index=False)

    with open(run_dir / "graph_diagnostics.json", "w") as f:
        json.dump(bundle['graph_diagnostics'], f, indent=2)

    if config['threshold']['enabled']:
        threshold_diag = model.dynamic_threshold.get_diagnostics(torch.tensor(test_thresholds), bundle['label_cols'])
        with open(run_dir / "threshold_summary.json", "w") as f:
            json.dump(threshold_diag, f, indent=2)
            
        freqs = bundle['graph_diagnostics']['label_frequency']
        rows = []
        for l in bundle['label_cols']:
            rows.append({
                "label": l,
                "frequency": freqs[l],
                "mean_threshold": threshold_diag['mean'][l]
            })
        pd.DataFrame(rows).to_csv(run_dir / "label_frequency_vs_threshold.csv", index=False)

    # Save ECE bins and Risk-Coverage
    pd.DataFrame(test_metrics['ece_bins']).to_csv(run_dir / "ece_bins.csv", index=False)
    pd.DataFrame(test_metrics['risk_coverage']).to_csv(run_dir / "risk_coverage.csv", index=False)

    print(f"Results saved to {run_dir}")

if __name__ == "__main__":
    main()
