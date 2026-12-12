import torch
import numpy as np
import pandas as pd
from torch.utils.data import Dataset, DataLoader
from typing import List, Dict, Any

class ArabicEmotionDataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        label_cols: List[str],
        tokenizer,
        max_length: int,
    ):
        self.texts = df["text"].astype(str).tolist()
        self.labels = df[label_cols].values.astype(np.float32)
        self.label_cols = label_cols
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = self.texts[idx]
        labels = self.labels[idx]

        encoded = self.tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors=None,
        )

        item = {
            "input_ids": torch.tensor(encoded["input_ids"], dtype=torch.long),
            "attention_mask": torch.tensor(encoded["attention_mask"], dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.float32),
            "text": text,
            "idx": torch.tensor(idx, dtype=torch.long),
        }

        if "token_type_ids" in encoded:
            item["token_type_ids"] = torch.tensor(encoded["token_type_ids"], dtype=torch.long)

        return item

def collate_batch(batch):
    keys = batch[0].keys()
    out = {}
    for key in keys:
        if key == "text":
            out[key] = [b[key] for b in batch]
        else:
            out[key] = torch.stack([b[key] for b in batch], dim=0)
    return out

def create_dataloaders(
    train_df,
    dev_df,
    test_df,
    label_cols,
    tokenizer,
    batch_size: int,
    eval_batch_size: int,
    max_length: int,
    num_workers: int = 2,
):
    train_ds = ArabicEmotionDataset(train_df, label_cols, tokenizer, max_length)
    dev_ds = ArabicEmotionDataset(dev_df, label_cols, tokenizer, max_length)
    test_ds = ArabicEmotionDataset(test_df, label_cols, tokenizer, max_length)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=collate_batch,
        drop_last=False,
    )

    dev_loader = DataLoader(
        dev_ds,
        batch_size=eval_batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=collate_batch,
        drop_last=False,
    )

    test_loader = DataLoader(
        test_ds,
        batch_size=eval_batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=collate_batch,
        drop_last=False,
    )

    return train_loader, dev_loader, test_loader
