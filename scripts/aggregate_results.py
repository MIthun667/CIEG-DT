import os
import json
import pandas as pd
import argparse
from pathlib import Path

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", type=str, default="outputs/results")
    parser.add_argument("--out_csv", type=str, default="outputs/results/aggregate_results_final.csv")
    parser.add_argument("--out_json", type=str, default="outputs/results/aggregate_results_final.json")
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    all_results = []

    for path in results_dir.glob("**/final_metrics.json"):
        with open(path, "r") as f:
            metrics = json.load(f)
        
        parts = path.parts
        # parts: outputs/results/dataset/ablation/seed/final_metrics.json
        dataset = parts[-4]
        ablation = parts[-3]
        seed = parts[-2]
        
        row = {
            "dataset": dataset,
            "ablation": ablation,
            "seed": seed,
            "micro_f1_fixed": metrics.get('fixed', {}).get('micro_f1'),
            "macro_f1_fixed": metrics.get('fixed', {}).get('macro_f1'),
            "micro_f1_dyn": metrics.get('dynamic', {}).get('micro_f1'),
            "macro_f1_dyn": metrics.get('dynamic', {}).get('macro_f1'),
            "avg_precision": metrics.get('rank', {}).get('avg_precision'),
            "ece": metrics.get('ece'),
            "brier": metrics.get('brier'),
            "loss": metrics.get('loss')
        }
        all_results.append(row)

    if not all_results:
        print("No results found.")
        return

    df = pd.DataFrame(all_results)
    df.to_csv(args.out_csv, index=False)
    df.to_json(args.out_json, orient="records", indent=2)
    print(f"Aggregated results saved to {args.out_csv}")

if __name__ == "__main__":
    main()
