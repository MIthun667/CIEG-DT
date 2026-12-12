import yaml
import json
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, Any, List, Tuple
from transformers import AutoTokenizer
from data.loaders import load_dataset_by_name, align_label_columns
from data.label_graph import build_global_label_graph, get_rare_label_mask
from data.dataset import create_dataloaders

class DataModule:
    def __init__(self, config: Dict[str, Any], dataset_config: Dict[str, Any]):
        self.config = config
        self.dataset_config = dataset_config
        
        # Use config['model']['name'] from merged config
        model_name = config['model']['name']
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token if self.tokenizer.eos_token is not None else "[PAD]"

    def compute_dataset_stats(self, df: pd.DataFrame, label_cols: List[str], split_name: str) -> Dict[str, Any]:
        y = df[label_cols].values.astype(int)
        stats = {
            "split": split_name,
            "n_samples": len(df),
            "n_labels": len(label_cols),
            "avg_text_len_chars": float(df["text"].astype(str).str.len().mean()),
            "avg_labels_per_sample": float(y.sum(axis=1).mean()),
            "empty_label_rows": int((y.sum(axis=1) == 0).sum()),
            "label_counts": {lab: int(c) for lab, c in zip(label_cols, y.sum(axis=0))},
            "label_ratios": {lab: float(r) for lab, r in zip(label_cols, y.mean(axis=0))}
        }
        return stats

    def prepare_data(self) -> Dict[str, Any]:
        dataset_name = self.dataset_config['name']
        train_path = Path(self.dataset_config['train_path'])
        dev_path = Path(self.dataset_config['dev_path'])
        test_path = Path(self.dataset_config['test_path'])

        paths = {
            "train": train_path,
            "dev": dev_path,
            "test": test_path
        }
        train_df, dev_df, test_df, label_cols = load_dataset_by_name(dataset_name, paths)

        # Dataset statistics
        stats = {
            "train": self.compute_dataset_stats(train_df, label_cols, "train"),
            "dev": self.compute_dataset_stats(dev_df, label_cols, "dev"),
            "test": self.compute_dataset_stats(test_df, label_cols, "test")
        }

        global_graph, graph_diagnostics = build_global_label_graph(
            train_df, 
            label_cols,
            smoothing=self.config['graph'].get('global_graph_smoothing', 1.0)
        )
        
        rare_mask, label_counts, rare_threshold = get_rare_label_mask(train_df, label_cols)
        rare_label_summary = {
            "rare_threshold": float(rare_threshold),
            "rare_labels": [lab for lab, is_rare in zip(label_cols, rare_mask) if is_rare],
            "common_labels": [lab for lab, is_rare in zip(label_cols, rare_mask) if not is_rare]
        }

        train_loader, dev_loader, test_loader = create_dataloaders(
            train_df, dev_df, test_df, label_cols, 
            self.tokenizer,
            batch_size=self.config['training']['batch_size'],
            eval_batch_size=self.config['training']['eval_batch_size'],
            max_length=self.config['model']['max_length'],
            num_workers=self.config['training']['num_workers']
        )

        return {
            "train_df": train_df,
            "dev_df": dev_df,
            "test_df": test_df,
            "label_cols": label_cols,
            "global_graph": global_graph,
            "graph_diagnostics": graph_diagnostics,
            "rare_mask": rare_mask,
            "label_counts": label_counts,
            "rare_label_summary": rare_label_summary,
            "dataset_stats": stats,
            "train_loader": train_loader,
            "dev_loader": dev_loader,
            "test_loader": test_loader,
            "tokenizer": self.tokenizer
        }
