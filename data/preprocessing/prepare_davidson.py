"""Prepare the Davidson et al. (2017) input pool for RepairDetox.

Steps (Section 3.2 of the paper):
  1. download labeled_data.csv from the official repository (24,783 tweets)
  2. keep the tweets labelled hate speech (class 0) or offensive language (class 1),
     merged into one toxic class (20,620 tweets)
  3. decode HTML entities in the tweet text (e.g. &amp; -> &, &#128514; -> emoji)
  4. keep each tweet text only once (20,608 unique toxic tweets)

Output:
  data/sources/davidson_toxic_only_decoded.csv  <- input of run_corpus.py --dataset davidson
The column davidson_index keeps the row index of the tweet in labeled_data.csv,
so that released pairs can refer to the tweet by index instead of its text.

Usage:
  python data_prep/prepare_davidson.py
  python data_prep/prepare_davidson.py --raw path/to/labeled_data.csv   # offline
"""

import argparse
import html
import os

import pandas as pd

from dedup_utils import drop_duplicate_texts

URL = ("https://raw.githubusercontent.com/t-davidson/"
       "hate-speech-and-offensive-language/master/data/labeled_data.csv")
LABELS = {0: "hate speech", 1: "offensive language", 2: "neither"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", default=None, help="local labeled_data.csv (default: download)")
    ap.add_argument("--out-dir", default="data/sources")
    ap.add_argument("--keep-duplicates", action="store_true", help="skip the de-duplication step")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    df = pd.read_csv(args.raw or URL)
    if "Unnamed: 0" in df.columns:                       # index column of the original file
        df = df.rename(columns={"Unnamed: 0": "davidson_index"})
    else:
        df.insert(0, "davidson_index", range(len(df)))
    print(f"tweets: {len(df):,}   (paper: 24,783)")
    print(df["class"].map(LABELS).value_counts().to_string())

    toxic = df[df["class"].isin([0, 1])].copy()
    toxic["tweet"] = toxic["tweet"].astype(str).map(html.unescape)
    toxic = toxic.reset_index(drop=True)
    print(f"toxic tweets (class 0 + 1): {len(toxic):,}   (paper: 20,620 before de-duplication)")
    if not args.keep_duplicates:
        toxic = drop_duplicate_texts(toxic, "tweet")

    out = os.path.join(args.out_dir, "davidson_toxic_only_decoded.csv")
    toxic.to_csv(out, index=False)
    print(f"unique toxic tweets: {len(toxic):,}   (paper: 20,608)")
    print(f"saved to {out}")


if __name__ == "__main__":
    main()
