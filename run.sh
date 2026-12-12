#!/bin/bash

# CIEG-DT Execution Script
export PYTHONPATH=$PYTHONPATH:.

COMMAND=$1
DATASET=${2:-sem}

case $COMMAND in
  compile)
    echo "Checking compilation..."
    python -m py_compile data/*.py models/*.py losses/*.py training/*.py metrics/*.py scripts/*.py reports/*.py
    ;;
  
  check)
    echo "Running import sanity check..."
    python - <<'PY'
from data.datamodule import DataModule
from models.cieg_dt import CIEGDTModel
from losses.total_loss import CIEGDTLoss
from metrics.multilabel_metrics import compute_metrics
print("Import sanity check passed.")
PY
    ;;

  smoke)
    echo "Running smoke test on $DATASET..."
    python scripts/train.py \
        --config configs/base.yaml \
        --dataset $DATASET \
        --ablation full_cieg_dt \
        --epochs 1 \
        --max_train_batches 2 \
        --max_eval_batches 2
    ;;

  train)
    echo "Training full model on $DATASET..."
    python scripts/train.py \
        --config configs/base.yaml \
        --dataset $DATASET \
        --ablation full_cieg_dt
    ;;

  baseline)
    echo "Training baseline model on $DATASET..."
    python scripts/train.py \
        --config configs/base.yaml \
        --dataset $DATASET \
        --ablation baseline_encoder_sigmoid \
        --epochs 1 \
        --max_train_batches 2 \
        --max_eval_batches 2
    ;;

  ablation)
    echo "Running all ablations for $DATASET..."
    python scripts/run_ablation.py \
        --config configs/base.yaml \
        --dataset $DATASET
    ;;

  all)
    echo "Running all datasets and all ablations..."
    python scripts/run_all.py \
        --config configs/base.yaml
    ;;

  aggregate)
    echo "Aggregating results..."
    python scripts/aggregate_results.py
    ;;

  report)
    echo "Generating reports..."
    python scripts/make_report.py
    ;;

  *)
    echo "Usage: bash run.sh [compile|check|smoke|train|baseline|ablation|all|aggregate|report] [dataset_name]"
    ;;
esac
