# CIEG-DT: Counterfactual Instance-specific Evidence-guided Graph Learning with Dynamic Thresholding for Arabic Multi-label Emotion Classification

## Project Overview
This project is a modular, reproducible implementation of the CIEG-DT framework for Arabic multi-label emotion classification. It focuses on scientific transparency and addresses five major methodological caveats regarding counterfactual generation, interpretability, graph bias, parameter meaningfulness, and threshold overfitting.

## Dataset Paths
The following paths are used:
- **sem**: `sem/train.csv`, `sem/dev.csv`, `sem/test.csv`
- **exa**: `exa/ExaAEC_train.csv`, `exa/ExaAEC_val.csv`, `exa/ExaAEC_test.csv`
- **Arabic_EC**: `Arabic/E-c/train.txt`, `Arabic/E-c/validation.txt`, `Arabic/E-c/test.txt`

## Setup
```bash
pip install -r requirements.txt
```

## Running the Framework
Use `run.sh` to execute common tasks:

- **Smoke test**: `bash run.sh smoke sem`
- **Train full model**: `bash run.sh train sem`
- **Run all ablations**: `bash run.sh ablation sem`
- **Aggregate results**: `bash run.sh aggregate`
- **Generate reports**: `bash run.sh report`

## Core Caveats & Scientific Disclosure

### 1. Evidence-Masked Intervention
“The intervention module is mask-based. It removes high-evidence tokens from the input and measures the model’s sensitivity to those removals. It does not generate fluent or semantically controlled Arabic counterfactual text.”

### 2. Latent Evidence Distribution
“The evidence scores are latent model-derived evidence distributions. They are not supervised human rationales and should be interpreted as diagnostic evidence visualizations rather than guaranteed human-interpretable explanations.”

### 3. Global Graph Prior
“The global graph is a training-set co-occurrence prior. It may encode dataset-specific label-frequency and co-occurrence biases. Therefore, graph regularization is treated as a soft prior and must be validated through ablations.”

### 4. Dynamic Thresholding
“Dynamic thresholding is evaluated against a fixed 0.5 threshold. Test labels must never be used to tune thresholds.”

## Output Structure
- `outputs/results/<dataset>/<ablation>/<seed>/`: Contains metrics, predictions, and diagnostics.
- `outputs/reports/`: Contains aggregated result tables and manuscript summaries.
