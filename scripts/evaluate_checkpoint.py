import argparse
import yaml
import torch
import json
from pathlib import Path
from data.datamodule import DataModule
from models.cieg_dt import CIEGDTModel
from training.checkpointing import load_checkpoint
from training.evaluator import Evaluator

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    with open(args.config, "r") as f:
        config = yaml.safe_load(f)
    
    dataset_config_path = f"configs/datasets/{args.dataset}.yaml"
    with open(dataset_config_path, "r") as f:
        dataset_config = yaml.safe_load(f)

    dm = DataModule(config, dataset_config)
    bundle = dm.prepare_data()

    model = CIEGDTModel(
        config=config,
        num_labels=len(bundle['label_cols']),
        global_graph=bundle['global_graph'],
        label_priors=torch.tensor(list(bundle['graph_diagnostics']['label_frequency'].values()))
    )
    model = load_checkpoint(model, Path(args.checkpoint), device=args.device)
    model.to(args.device)

    evaluator = Evaluator(config, model, bundle['label_cols'], args.device)
    metrics, _, _, _, _ = evaluator.evaluate(bundle['test_loader'])

    print(json.dumps(metrics, indent=2))

if __name__ == "__main__":
    main()
