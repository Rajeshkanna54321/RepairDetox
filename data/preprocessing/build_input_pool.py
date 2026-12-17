"""Final step: keep each toxic text only once across the three datasets.

Run after prepare_davidson.py, prepare_jigsaw.py, and prepare_reddit.py.
A text that already occurs in an earlier dataset (order: Davidson, Jigsaw,
Reddit) is removed from the later one, using the same rule as dedup_utils.py.
The three files in --dir are overwritten with the final input pools
(paper: Davidson 20,608 + Jigsaw 35,710 + Reddit 6,192 = 62,510).

Usage:
  python data/preprocessing/build_input_pool.py --dir data/sources
"""

import argparse
import os

import pandas as pd

from dedup_utils import text_key

DATASETS = [  # (name, file, text column, paper count)
    ("davidson", "davidson_toxic_only_decoded.csv", "tweet", 20608),
    ("jigsaw", "jigsaw_toxic_scored.csv", "comment_text", 35710),
    ("reddit", "qian2019_reddit_toxic_above_0.5.csv", "text", 6192),
]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default="data/sources")
    args = ap.parse_args()

    seen = set()
    total = 0
    for name, fname, col, paper in DATASETS:
        path = os.path.join(args.dir, fname)
        df = pd.read_csv(path, low_memory=False)
        keys = df[col].map(text_key)
        keep = ~keys.isin(seen)
        out = df[keep].reset_index(drop=True)
        seen.update(keys[keep])
        out.to_csv(path, index=False)
        total += len(out)
        print(f"{name:9s} {len(df):6,} -> {len(out):6,}   "
              f"(removed {int((~keep).sum())} found in an earlier dataset; paper: {paper:,})")
    print(f"total input pool: {total:,}   (paper: 62,510)")


if __name__ == "__main__":
    main()
