"""Shared helper: keep each toxic text only once.

Two texts count as the same if they are identical after HTML entities are
decoded (e.g. &amp; -> &), Unicode is normalised (NFKC), letters are lowercased,
and runs of whitespace are collapsed. This is the rule used to count the
distinct inputs reported in the paper. The first occurrence is kept, so its
original index columns (e.g. davidson_index) are preserved.
"""

import html
import unicodedata

import pandas as pd


def text_key(text):
    text = unicodedata.normalize("NFKC", html.unescape(str(text)))
    return " ".join(text.lower().split())


def drop_duplicate_texts(df: pd.DataFrame, column: str) -> pd.DataFrame:
    keys = df[column].map(text_key)
    out = df[~keys.duplicated(keep="first")].reset_index(drop=True)
    print(f"[dedup] {len(df):,} -> {len(out):,} unique texts "
          f"({len(df) - len(out):,} duplicates removed)")
    return out
