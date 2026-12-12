import subprocess
import argparse

DATASETS = ["sem", "exa", "arabic_ec"]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/base.yaml")
    args = parser.parse_args()

    for dataset in DATASETS:
        print(f"Starting experiments for dataset: {dataset}")
        cmd = ["python", "scripts/run_ablation.py", "--config", args.config, "--dataset", dataset]
        subprocess.run(cmd)

if __name__ == "__main__":
    main()
