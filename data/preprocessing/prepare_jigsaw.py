"""Prepare the Jigsaw input pool for RepairDetox.

Source: Jigsaw Unintended Bias in Toxicity Classification (Borkan et al., 2019),
Kaggle release, file all_data.csv (or train.csv). Each comment has a toxicity
score: the fraction of human annotators who rated it toxic. A subset of the
comments was also annotated by humans for the identity groups it mentions
(columns such as male, female, black, muslim, ...; identity_annotator_count > 0).

Steps:
  1. keep the comments with human identity (target-group) annotations
  2. keep the comments with toxicity > 0.5 (more than half of the annotators)
  3. keep each comment text only once (35,710 unique comments)

Output:
  data/sources/jigsaw_toxic_scored.csv  <- input of run_corpus.py --dataset jigsaw
run_corpus.py then decodes HTML entities and skips empty comments and comments
longer than 4,000 characters (none in this pool).

Usage:
  python data/preprocessing/prepare_jigsaw.py --raw data/corpus/all_data.csv --out-dir data/sources
"""

import argparse
import os

import pandas as pd

from dedup_utils import drop_duplicate_texts

IDENTITY_COLUMNS = [
    "male", "female", "transgender", "other_gender", "heterosexual",
    "homosexual_gay_or_lesbian", "bisexual", "other_sexual_orientation", "christian",
    "jewish", "muslim", "hindu", "buddhist", "atheist", "other_religion", "black",
    "white", "asian", "latino", "other_race_or_ethnicity", "physical_disability",
    "intellectual_or_learning_disability", "psychiatric_or_mental_illness",
    "other_disability",
]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", required=True, help="all_data.csv or train.csv from the Kaggle release")
    ap.add_argument("--out-dir", default="data/sources")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--keep-duplicates", action="store_true", help="skip the de-duplication step")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    df = pd.read_csv(args.raw, low_memory=False)
    if "toxicity" not in df.columns and "target" in df.columns:   # train.csv names it 'target'
        df = df.rename(columns={"target": "toxicity"})
    print(f"comments: {len(df):,}")

    if "identity_annotator_count" in df.columns:
        has_identity = pd.to_numeric(df["identity_annotator_count"], errors="coerce").fillna(0) > 0
    else:
        cols = [c for c in IDENTITY_COLUMNS if c in df.columns]
        has_identity = df[cols].notna().any(axis=1)
    df = df[has_identity]
    print(f"with identity annotations: {len(df):,}")

    tox = pd.to_numeric(df["toxicity"], errors="coerce")
    df = df[tox > args.threshold].reset_index(drop=True)
    print(f"toxicity > {args.threshold}: {len(df):,}   (36,000 before de-duplication)")
    if not args.keep_duplicates:
        df = drop_duplicate_texts(df, "comment_text")
        print(f"unique comments: {len(df):,}   (paper: 35,710)")

    out = os.path.join(args.out_dir, "jigsaw_toxic_scored.csv")
    df.to_csv(out, index=False)
    print(f"saved to {out}")


if __name__ == "__main__":
    main()
