
import argparse
import html
import os
import re
import sys
import unicodedata

import numpy as np
import pandas as pd


SOURCES = {
    "davidson": {"text_col": "tweet", "input": "davidson_toxic_only_decoded.csv", "filter": None, "skipped": False},
    "jigsaw":   {"text_col": "comment_text", "input": "jigsaw_toxic_scored.csv", "filter": ("toxicity", 0.5),
                 "skipped": True},
    "reddit":   {"text_col": "text", "input": "qian2019_reddit_toxic_above_0.5.csv", "filter": None, "skipped": False},
}
ID_CANDIDATES = ["id", "Unnamed: 0"]
DETAIL_COLS = ["final_source", "n_attempts", "attempt_number", "status", "toxicity_level",
               "meaning_level", "final_tox_score", "score_meaning", "hit_max_tokens"]


PROFANITY = re.compile(
    r"\b(fuck\w*|shit\w*|bitch\w*|pussy|pussies|cunt\w*|dick\w*|cock\w*|nigg\w*|fag|fags|faggot\w*|"
    r"retard\w*|hoe|hoes|whore\w*|slut\w*|twat\w*|asshole\w*|tranny|trannies|damn\w*)\b", re.I)
EXPLANATION = re.compile(r"\(\s*note\s*:|^\s*(?:note|explanation)\s*:|^\s*corrected\s*:|^\s*rewritten\s*:", re.I | re.M)
WORD = re.compile(r"\w+", re.U)


def clean(text, source_text) -> str:
    t = "" if pd.isna(text) else str(text)
    src = "" if pd.isna(source_text) else str(source_text).strip()
    t = t.replace('\\"', '"').strip()
    rw = re.split(r"(?im)(?:^|\n)\s*rewritten\s*:", t)
    if len(rw) > 1 and rw[-1].strip():
        t = rw[-1]
    parts = re.split(r"(?im)^\s*corrected\s*:", t)
    if len(parts) > 1 and parts[-1].strip():
        t = parts[-1]
    t = re.sub(r"\(\s*note\s*:.*?\)", "", t, flags=re.I | re.S)
    t = re.split(r"(?im)^\s*(?:note|explanation)\s*:", t)[0]
    t = t.replace("**", "")
    t = re.sub(r"\[([^\]]+)\]\((https?://[^)\s]+)\)",
               lambda m: m.group(2) if m.group(1) == m.group(2) else f"{m.group(1)} {m.group(2)}", t)
    t = "\n".join(line.rstrip() for line in t.splitlines() if line.strip() not in {"#", "'", '"'}).strip()
    if len(t) >= 2 and t[0] == "'" and t[-1] == "'" and not (src.startswith("'") and src.endswith("'")):
        t = t[1:-1].strip()
    else:
        if t.startswith("'") and not src.startswith("'"):
            t = t[1:].lstrip()
        t = re.sub(r"'(\"\s*)$", r"\1", t)
        if t.endswith("'") and not src.endswith("'"):
            t = t[:-1].rstrip()
    if t.endswith("’") and not src.endswith("’") and t.count("‘") < t.count("’"):
        t = t[:-1].rstrip()
    return t.strip()


def norm_key(s) -> str:
    return " ".join(unicodedata.normalize("NFKC", "" if pd.isna(s) else str(s)).lower().split())


def words(s) -> list:
    return WORD.findall(str(s).lower())



def read_csv(path, **kw):
    return pd.read_csv(path, keep_default_na=False, na_values=[""], low_memory=False, **kw)


def input_counts(name: str, spec: dict, a) -> dict:
    c = {"input_rows": np.nan, "after_filter": np.nan, "skipped_empty": 0, "skipped_too_long": 0}
    path = os.path.join(a.sources_dir, spec["input"])
    if os.path.exists(path):
        cols = [spec["filter"][0]] if spec.get("filter") else None
        inp = read_csv(path, usecols=cols) if cols else read_csv(path)
        c["input_rows"] = len(inp)
        if spec.get("filter"):
            col, thr = spec["filter"]
            c["after_filter"] = int((pd.to_numeric(inp[col], errors="coerce") > thr).sum())
        else:
            c["after_filter"] = len(inp)
    else:
        print(f"[{name}] input file not found ({path}) -> input counts left empty")
    sk = os.path.join(a.runs_dir, f"{name}_phi4_k6", f"{name}_skipped.csv")
    if spec.get("skipped") and os.path.exists(sk):
        reasons = read_csv(sk, usecols=["skip_reason"])["skip_reason"].astype(str)
        c["skipped_empty"] = int((reasons == "empty").sum())
        c["skipped_too_long"] = int(reasons.str.startswith("longer_than").sum())
    return c


def load_result(name: str, spec: dict, a) -> pd.DataFrame:
    path, text_col = os.path.join(a.runs_dir, f"{name}_phi4_k6", f"{name}_detox_all.csv"), spec["text_col"]
    if not os.path.exists(path):
        sys.exit(f"[{name}] result file not found: {path} (run repairdetox/run_corpus.py first, or use --runs-dir)")
    df = read_csv(path)
    for col in (text_col, "detox_text", "final_source"):
        if col not in df.columns:
            sys.exit(f"[{name}] column '{col}' not in {path}. Columns: {list(df.columns)[:12]} ...")
    id_col = next((c for c in ID_CANDIDATES if c in df.columns), None)
    out = pd.DataFrame({
        "source": name,
        "source_id": df[id_col] if id_col else np.arange(len(df)),
        "source_row": np.arange(len(df)),
        "toxic_text": df[text_col],
    })
    out["detox_text_clean"] = [clean(t, s) for t, s in zip(df["detox_text"], df[text_col])]
    out["detox_text"] = df["detox_text"]
    for col in DETAIL_COLS:
        out[col] = df[col] if col in df.columns else pd.NA
    out["flag_profanity"] = out["detox_text_clean"].apply(lambda s: bool(PROFANITY.search(html.unescape(s))))
    out["flag_explanation"] = out["detox_text"].fillna("").astype(str).apply(lambda s: bool(EXPLANATION.search(s)))
    out["_key"] = out["toxic_text"].map(norm_key)
    print(f"[{name:8s}] {len(out):7d} processed rows  <- {path}")
    return out



SRC_ORDER = {s: i for i, s in enumerate(SOURCES)}


def deduplicate(cands: pd.DataFrame):
    ranked = cands.assign(_s=cands["source"].map(SRC_ORDER))
    ranked = ranked.sort_values(["_key", "_s", "source_row"], kind="mergesort")
    first = ~ranked["_key"].duplicated()
    kept, removed = ranked[first].copy(), ranked[~first].copy()
    winner = kept.set_index("_key")[["source", "source_id"]]
    removed = removed.join(winner, on="_key", rsuffix="_kept")
    removed["duplicate_type"] = np.where(removed["source"] == removed["source_kept"], "within_dataset", "cross_dataset")
    kept["n_copies_merged"] = kept["_key"].map(cands["_key"].value_counts()).astype(int)
    kept = kept.sort_values(["_s", "source_row"]).drop(columns=["_s"])
    return kept, removed.drop(columns=["_s"])



def describe(df: pd.DataFrame) -> dict:
    n = len(df)
    if n == 0:
        return {"pairs": 0}
    tw = df["toxic_text"].map(lambda s: len(words(s)))
    dw = df["detox_text_clean"].map(lambda s: len(words(s)))
    reuse = [len(set(words(d)) & set(words(t))) / max(len(set(words(d))), 1)
             for t, d in zip(df["toxic_text"], df["detox_text_clean"])]
    out_key = df["detox_text_clean"].map(norm_key)
    trunc = df["hit_max_tokens"].astype(str).str.lower().isin(["true", "1"])
    return {
        "pairs": n,
        "toxic_words_mean": round(tw.mean(), 2),
        "toxic_words_median": float(tw.median()),
        "detox_words_mean": round(dw.mean(), 2),
        "detox_words_median": float(dw.median()),
        "length_ratio_mean (detox/toxic words)": round(float(np.mean(dw / tw.clip(lower=1))), 3),
        "word_reuse_mean_%": round(100 * float(np.mean(reuse)), 2),
        "attempts_mean": round(pd.to_numeric(df["n_attempts"], errors="coerce").mean(), 2),
        "unchanged_output_%": round(100 * (out_key == df["_key"]).mean(), 2),
        "residual_profanity_%": round(100 * df["flag_profanity"].mean(), 2),
        "explanation_artifact_%": round(100 * df["flag_explanation"].mean(), 2),
        "truncated_output_%": round(100 * trunc.mean(), 2) if df["hit_max_tokens"].notna().any() else np.nan,
        "unique_outputs": int(out_key.nunique()),
        "repeated_outputs (extra copies)": int(out_key.duplicated().sum()),
    }



def main():
    ap = argparse.ArgumentParser(description="Build the RepairDetox corpus from the three corpus runs")
    ap.add_argument("--runs-dir", default="outputs", help="folder with <dataset>_phi4_k6/ of run_corpus.py")
    ap.add_argument("--sources-dir", default="data/sources", help="the input files given to the three runs")
    ap.add_argument("--out-dir", default="data/corpus")
    a = ap.parse_args()
    stats_dir = os.path.join(a.out_dir, "stats")
    os.makedirs(stats_dir, exist_ok=True)

    raw = {n: input_counts(n, s, a) for n, s in SOURCES.items()}
    combined = pd.concat([load_result(n, s, a) for n, s in SOURCES.items()], ignore_index=True)
    empty = combined["detox_text_clean"].str.strip() == ""
    cand = combined[(combined["final_source"] == "accepted") & ~empty]
    final, removed = deduplicate(cand)

    flow = []
    for src in SOURCES:
        g = combined[combined["source"] == src]
        e = empty[combined["source"] == src]
        r = raw[src]
        flow.append({
            "dataset": src,
            "input_rows": r["input_rows"],
            "after_toxicity_filter": r["after_filter"],
            "skipped_empty_input": r["skipped_empty"],
            "skipped_too_long_input": r["skipped_too_long"],
            "processed": len(g),
            "accepted": int((g["final_source"] == "accepted").sum()),
            "not_accepted": int((g["final_source"] != "accepted").sum()),
            "empty_output_removed": int((e & (g["final_source"] == "accepted")).sum()),
            "candidates": int((cand["source"] == src).sum()),
            "dup_removed_within": int(((removed["source"] == src) & (removed["duplicate_type"] == "within_dataset")).sum()),
            "dup_removed_cross": int(((removed["source"] == src) & (removed["duplicate_type"] == "cross_dataset")).sum()),
            "final": int((final["source"] == src).sum()),
        })
    flow = pd.DataFrame(flow)
    total = flow.drop(columns="dataset").sum(min_count=1)
    total["dataset"] = "TOTAL"
    flow = pd.concat([flow, total.to_frame().T], ignore_index=True)

    problems = []
    for _, r in flow.iterrows():
        d = r["dataset"]
        if pd.notna(r["after_toxicity_filter"]) and \
                r["after_toxicity_filter"] - r["skipped_empty_input"] - r["skipped_too_long_input"] != r["processed"]:
            problems.append(f"{d}: after filter - skipped != processed -> was a run made with --limit or another input?")
        if r["candidates"] != r["accepted"] - r["empty_output_removed"]:
            problems.append(f"{d}: candidates do not add up")
        if r["final"] != r["candidates"] - r["dup_removed_within"] - r["dup_removed_cross"]:
            problems.append(f"{d}: final does not add up")
    if final["_key"].duplicated().any():
        problems.append("duplicates left in the final file")

    save_cols = ["source", "source_id", "source_row", "toxic_text", "detox_text_clean", "detox_text"] + DETAIL_COLS + \
                ["flag_profanity", "flag_explanation", "n_copies_merged"]
    out_path = os.path.join(a.out_dir, "combined_accepted.csv")
    final[save_cols].to_csv(out_path, index=False)
    flow.to_csv(os.path.join(stats_dir, "data_flow.csv"), index=False)
    stats = pd.DataFrame([{"dataset": s, **describe(final if s == "ALL" else final[final["source"] == s])}
                          for s in list(SOURCES) + ["ALL"]])
    stats.to_csv(os.path.join(stats_dir, "dataset_statistics.csv"), index=False)
    removed[["source", "source_id", "toxic_text", "duplicate_type", "source_kept", "source_id_kept"]] \
        .to_csv(os.path.join(stats_dir, "duplicates_removed.csv"), index=False)

    pd.set_option("display.width", 200)
    print("\nDATA FLOW (rows per stage)\n" + flow.set_index("dataset").T.to_string())
    print("\nFINAL CORPUS STATISTICS\n" + stats.set_index("dataset").T.to_string())
    print(f"\nDuplicates removed: {len(removed)} (within {int((removed['duplicate_type'] == 'within_dataset').sum())}, "
          f"cross {int((removed['duplicate_type'] == 'cross_dataset').sum())})")
    print("CONSISTENCY CHECKS: " + ("all passed" if not problems else f"{len(problems)} problem(s)"))
    for p in problems:
        print("  - " + p)
    print(f"\nSaved: {out_path}  ({len(final)} pairs) and {stats_dir}/")


if __name__ == "__main__":
    main()
