import subprocess
import argparse
import yaml
import os
from pathlib import Path

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    ablation_cfg_path = "configs/ablations.yaml"
    with open(ablation_cfg_path, "r") as f:
        ablations = yaml.safe_load(f)

    for ablation in ablations.keys():
        print(f"\n{'='*60}")
        print(f"Running ablation: {ablation}")
        print(f"{'='*60}\n")
        
        cmd = [
            "python", "scripts/train.py",
            "--config", args.config,
            "--dataset", args.dataset,
            "--ablation", ablation,
            "--device", args.device
        ]
        
        # Inherit current PYTHONPATH
        env = os.environ.copy()
        if "PYTHONPATH" not in env:
            env["PYTHONPATH"] = "."
        else:
            env["PYTHONPATH"] = f".:{env['PYTHONPATH']}"
            
        subprocess.run(cmd, env=env)

if __name__ == "__main__":
    main()
