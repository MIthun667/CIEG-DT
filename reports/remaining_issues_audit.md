# Audit Report: CIEG-DT Modularization

## Files Present
- Configs: `configs/base.yaml`, `configs/datasets/*.yaml`
- Data: `data/normalization.py`, `data/loaders.py`, `data/label_graph.py`, `data/dataset.py`, `data/datamodule.py`
- Models: `models/evidence.py`, `models/graph.py`, `models/threshold.py`, `models/evidence_intervention.py`, `models/cieg_dt.py`
- Losses: `losses/total_loss.py` (Grouped implementation)
- Training: `training/trainer.py`, `training/trainer_utils.py`
- Metrics: `metrics/multilabel_metrics.py`, `metrics/calibration.py`
- Scripts: `scripts/train.py`, `scripts/run_ablation.py`, `scripts/run_all.py`, `scripts/aggregate_results.py`
- Documentation: `README.md`, `METHODS.md`
- Runners: `run.sh`, `requirements.txt`

## Files Missing / To be Created
- `configs/ablations.yaml`
- `configs/model/cieg_dt.yaml`
- `losses/` (Separate loss files if strictly required, or keep grouped if clean)
- `training/evaluator.py`, `training/checkpointing.py`, `training/optimizer.py`, `training/seed.py`
- `metrics/risk_coverage.py`, `metrics/per_label.py`
- `reports/tables.py`, `reports/plots.py`, `reports/report_writer.py`
- `scripts/evaluate_checkpoint.py`, `scripts/make_report.py`

## Inconsistencies & Issues Identified
- **Ablation Registry**: Currently hardcoded in `scripts/train.py`. Needs to be in `configs/ablations.yaml`.
- **Diagnostics**: `evidence_diagnostics.json` and `graph_diagnostics.json` are partially implemented but need more comprehensive fields (e.g., evidence overlap, mass on special tokens).
- **Metric Reporting**: Need to ensure `metrics_fixed_threshold` and `metrics_dynamic_threshold` are both produced and saved in `final_metrics.json`.
- **Config Validation**: No `config_warnings.json` yet. Validation of `scorer_type`, `evidence_dim`, etc., needs to be added.
- **Intervention Naming**: RENAMED to "Evidence-Masked Intervention" already, but need to verify all internal variables (e.g., `l_cf` -> `l_interv`).
- **Graph Safeguards**: Need to ensure graph regularization target detaching and ratio logging.
- **Reports**: No automated report generation yet.

## Caveats Address Status
1. **Mask-based intervention**: RENAMED. Logic present. Needs artifact expansion.
2. **Evidence attention**: Logic present. Diagnostics need expansion.
3. **Global graph prior**: Logic present. Safeguards (detach, ratio log) need verification.
4. **evidence_dim**: Implemented in `models/evidence.py`. Needs config validation.
5. **Dynamic thresholding**: Logic present. Evaluation needs dual-metric reporting.

## Final Goal Alignment
- All Python packages need `__init__.py`.
- No notebook dependency remains.
- Project must be fully runnable from terminal.
