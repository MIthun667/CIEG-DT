import pandas as pd
import argparse
import os
import json
from pathlib import Path

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_csv", type=str, default="outputs/results/aggregate_results_final.csv")
    parser.add_argument("--output_dir", type=str, default="outputs/reports")
    args = parser.parse_args()

    if not os.path.exists(args.results_csv):
        print(f"Error: {args.results_csv} not found. Run aggregation first.")
        return

    df = pd.read_csv(args.results_csv)
    os.makedirs(args.output_dir, exist_ok=True)

    # Manuscript Results Markdown
    md_content = "# Manuscript Results: CIEG-DT Benchmarks\n\n"
    for dataset in df['dataset'].unique():
        md_content += f"## Dataset: {dataset}\n\n"
        ds_df = df[df['dataset'] == dataset].copy()
        ds_df = ds_df.sort_values('macro_f1_dyn', ascending=False)
        md_content += ds_df.to_markdown(index=False)
        md_content += "\n\n"

    with open(os.path.join(args.output_dir, "manuscript_results.md"), "w") as f:
        f.write(md_content)

    # LaTeX Main Results
    latex_main = df[df['ablation'] == 'full_cieg_dt'].to_latex(index=False)
    with open(os.path.join(args.output_dir, "latex_main_results.tex"), "w") as f:
        f.write(latex_main)

    # LaTeX Ablation Results
    latex_ablation = df.to_latex(index=False)
    with open(os.path.join(args.output_dir, "latex_ablation_results.tex"), "w") as f:
        f.write(latex_ablation)

    # Placeholder for Calibration Results
    with open(os.path.join(args.output_dir, "latex_calibration_results.tex"), "w") as f:
        f.write("% Calibration results table\n")

    # Figure Manifest
    manifest = {
        "main_results_plot": "outputs/figures/main_results.png",
        "reliability_curve": "outputs/figures/reliability_curve.png"
    }
    with open(os.path.join(args.output_dir, "figure_manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    
    print(f"Reports generated in {args.output_dir}")

if __name__ == "__main__":
    main()
