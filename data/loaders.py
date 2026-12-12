import pandas as pd
import re
from pathlib import Path
from typing import List, Tuple, Optional, Dict
from data.normalization import (
    normalize_arabic_text, 
    normalize_label_name, 
    detect_text_column, 
    detect_label_columns, 
    convert_binary_series
)

ARABIC_EC_LABELS = [
    "anger", "anticipation", "disgust", "fear", "joy", "love",
    "optimism", "pessimism", "sadness", "surprise", "trust",
]

def try_read_table(path: Path) -> Optional[pd.DataFrame]:
    read_attempts = [
        {"sep": "\t", "engine": "python"},
        {"sep": ",", "engine": "python"},
        {"sep": ";", "engine": "python"},
    ]
    for kwargs in read_attempts:
        try:
            df = pd.read_csv(path, **kwargs)
            if df.shape[1] >= 2:
                return df
        except Exception:
            pass
    return None

def parse_label_string(label_str: str, known_labels: List[str]) -> List[int]:
    label_str = str(label_str).strip().lower()
    raw_parts = re.split(r"[,\s;|]+", label_str)
    raw_parts = [p.strip() for p in raw_parts if p.strip()]

    if len(raw_parts) == len(known_labels) and all(p in {"0", "1"} for p in raw_parts):
        return [int(p) for p in raw_parts]

    y = [0] * len(known_labels)
    for j, lab in enumerate(known_labels):
        if re.search(rf"\b{re.escape(lab.lower())}\b", label_str):
            y[j] = 1
    return y

def load_csv_multilabel(path: Path) -> Tuple[pd.DataFrame, str, List[str]]:
    df = pd.read_csv(path)
    text_col = detect_text_column(df)
    label_cols = detect_label_columns(df, text_col)

    out = pd.DataFrame()
    out["text"] = df[text_col].astype(str).apply(normalize_arabic_text)
    for col in label_cols:
        out[normalize_label_name(col)] = convert_binary_series(df[col])

    label_cols_norm = [normalize_label_name(c) for c in label_cols]
    out = out.dropna(subset=["text"])
    out = out[out["text"].str.len() > 0].reset_index(drop=True)
    return out, "text", label_cols_norm

def load_arabic_ec_txt(path: Path) -> Tuple[pd.DataFrame, str, List[str]]:
    df_raw = try_read_table(path)
    if df_raw is not None:
        try:
            text_col = detect_text_column(df_raw)
            label_cols = detect_label_columns(df_raw, text_col)
            out = pd.DataFrame()
            out["text"] = df_raw[text_col].astype(str).apply(normalize_arabic_text)
            for col in label_cols:
                out[normalize_label_name(col)] = convert_binary_series(df_raw[col])
            label_cols_norm = [normalize_label_name(c) for c in label_cols]
            out = out.dropna(subset=["text"])
            out = out[out["text"].str.len() > 0].reset_index(drop=True)
            return out, "text", label_cols_norm
        except Exception:
            pass

    rows = []
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        lines = [line.rstrip("\n") for line in f if line.strip()]

    for line in lines:
        parts = line.split("\t")
        if len(parts) >= 12:
            text = parts[0]
            y_parts = parts[-11:]
            if all(p.strip() in {"0", "1"} for p in y_parts):
                y = [int(p.strip()) for p in y_parts]
                rows.append([normalize_arabic_text(text)] + y)
        elif len(parts) >= 2:
            text = parts[0]
            label_str = parts[-1]
            y = parse_label_string(label_str, ARABIC_EC_LABELS)
            rows.append([normalize_arabic_text(text)] + y)

    if not rows:
        raise ValueError(f"Could not parse Arabic_EC txt file: {path}")

    out = pd.DataFrame(rows, columns=["text"] + ARABIC_EC_LABELS)
    out = out[out["text"].str.len() > 0].reset_index(drop=True)
    return out, "text", ARABIC_EC_LABELS

def align_label_columns(
    train_df: pd.DataFrame,
    dev_df: pd.DataFrame,
    test_df: pd.DataFrame,
    label_cols: List[str],
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, List[str]]:
    label_cols = [normalize_label_name(c) for c in label_cols]
    for df in [train_df, dev_df, test_df]:
        for lab in label_cols:
            if lab not in df.columns:
                df[lab] = 0
    keep_cols = ["text"] + label_cols
    train_df = train_df[keep_cols].copy()
    dev_df = dev_df[keep_cols].copy()
    test_df = test_df[keep_cols].copy()
    for df in [train_df, dev_df, test_df]:
        df["text"] = df["text"].astype(str).apply(normalize_arabic_text)
        for lab in label_cols:
            df[lab] = convert_binary_series(df[lab])
    return train_df, dev_df, test_df, label_cols

def load_dataset_by_name(dataset_name: str, paths: Dict[str, Path]):
    if dataset_name == "arabic_ec":
        train_df, _, train_labels = load_arabic_ec_txt(paths["train"])
        dev_df, _, dev_labels = load_arabic_ec_txt(paths["dev"])
        test_df, _, test_labels = load_arabic_ec_txt(paths["test"])
        all_labels = ARABIC_EC_LABELS
    else:
        train_df, _, train_labels = load_csv_multilabel(paths["train"])
        dev_df, _, dev_labels = load_csv_multilabel(paths["dev"])
        test_df, _, test_labels = load_csv_multilabel(paths["test"])
        all_labels = list(set(train_labels + dev_labels + test_labels))

    return align_label_columns(train_df, dev_df, test_df, all_labels)
