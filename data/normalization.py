import re
import pandas as pd
from typing import List

ARABIC_DIACRITICS = re.compile(r"[\u0617-\u061A\u064B-\u0652]")
ARABIC_TATWEEL = "\u0640"

COMMON_TEXT_COLUMNS = [
    "text", "tweet", "sentence", "content", "comment", "post",
    "Text", "Tweet", "Sentence", "Content", "Comment", "Post",
    "clean_text", "raw_text", "arabic_text", "tweet_text",
]

NON_LABEL_COLUMNS = {
    "id", "ID", "tweet_id", "TweetID", "index", "split",
    "text", "tweet", "sentence", "content", "comment", "post",
    "Text", "Tweet", "Sentence", "Content", "Comment", "Post",
    "clean_text", "raw_text", "arabic_text", "tweet_text",
    "source", "dialect", "Dialect", "language", "lang",
}

def normalize_arabic_text(text: str) -> str:
    text = str(text)
    text = text.replace("\n", " ").replace("\t", " ")
    text = re.sub(ARABIC_DIACRITICS, "", text)
    text = text.replace(ARABIC_TATWEEL, "")
    text = re.sub(r"\s+", " ", text).strip()
    return text

def normalize_label_name(label: str) -> str:
    label = str(label).strip()
    label = label.replace(" ", "_")
    label = label.replace("-", "_")
    label = label.lower()
    return label

def detect_text_column(df: pd.DataFrame) -> str:
    for col in COMMON_TEXT_COLUMNS:
        if col in df.columns:
            return col

    object_cols = []
    for col in df.columns:
        if df[col].dtype == "object":
            object_cols.append(col)

    if not object_cols:
        raise ValueError(
            f"Could not detect text column. Columns found: {list(df.columns)}"
        )

    avg_lens = {}
    for col in object_cols:
        avg_lens[col] = df[col].astype(str).str.len().mean()

    return max(avg_lens, key=avg_lens.get)

def is_binary_like(series: pd.Series) -> bool:
    vals = series.dropna().unique()
    if len(vals) == 0:
        return False

    normalized = set()
    for v in vals:
        if isinstance(v, str):
            vv = v.strip().lower()
            if vv in {"0", "1", "true", "false", "yes", "no"}:
                normalized.add(vv)
            else:
                return False
        else:
            try:
                fv = float(v)
                if fv in {0.0, 1.0}:
                    normalized.add(int(fv))
                else:
                    return False
            except Exception:
                return False

    return True

def convert_binary_series(series: pd.Series) -> pd.Series:
    def conv(x):
        if pd.isna(x):
            return 0
        if isinstance(x, str):
            x = x.strip().lower()
            if x in {"1", "true", "yes"}:
                return 1
            return 0
        return int(float(x) > 0.5)

    return series.apply(conv).astype(int)

def detect_label_columns(df: pd.DataFrame, text_col: str) -> List[str]:
    candidate_cols = []
    for col in df.columns:
        if col == text_col:
            continue
        if col in NON_LABEL_COLUMNS:
            continue
        if is_binary_like(df[col]):
            candidate_cols.append(col)

    if not candidate_cols:
        raise ValueError(
            "Could not detect multi-label columns. "
            f"Text col={text_col}. Columns found={list(df.columns)}"
        )

    return candidate_cols
