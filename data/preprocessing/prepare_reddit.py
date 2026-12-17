"""Prepare the Reddit input pool (Qian et al., 2019) for RepairDetox.

Steps (Section 3.2 of the paper):
  1. flatten  split the 5,020 conversation threads into single comments (22,309)
  2. clean    drop deleted, empty and very short comments, then keep the comments
              that LLaMA-3.1-8B-Instruct (zero-shot) judges coherent and complete (16,697)
  3. toxic    keep the comments that the s-nlp RoBERTa toxicity classifier rates
              toxic with probability > 0.5
  4. dedup    keep each comment text only once (6,192 unique comments)

Outputs (in --out-dir, default data/sources):
  qian2019_reddit_flattened.csv
  qian2019_reddit_clean_FULL.csv, qian2019_reddit_rejected.csv, reddit_kept_ids.csv
  qian2019_reddit_toxic_above_0.5.csv   <- input of run_corpus.py --dataset reddit

The LLaMA step runs batched in fp16, so a rerun on other hardware or with another
batch size can differ by a few comments. To reproduce the exact set used in the
paper, pass --kept-ids data/sources/reddit_kept_ids.csv; the LLaMA step is then skipped.

Usage:
  python data_prep/prepare_reddit.py --raw data/sources/qian2019en_reddit.csv
  python data_prep/prepare_reddit.py --raw data/sources/qian2019en_reddit.csv \
      --kept-ids data/sources/reddit_kept_ids.csv
"""

import argparse
import ast
import os
import re

import pandas as pd
import torch
from tqdm import tqdm

from dedup_utils import drop_duplicate_texts

TEXT_COLUMN = "text"


# ---------------------------------------------------------------- step 1: flatten
def parse_turns(field):
    """Split '1. xxx\n2.\tyyy\n3.\t\tzzz' into a list of turn texts."""
    turns = re.split(r'\n?\d+\.\t*', field)
    return [t.strip() for t in turns if t.strip()]


def expand_conversation(row):
    ids = parse_turns(row['id'])
    texts = parse_turns(row['text'])
    hate_idx = ast.literal_eval(row['hate_speech_idx']) if pd.notna(row['hate_speech_idx']) else []
    rows = []
    for i, (cid, text) in enumerate(zip(ids, texts), start=1):
        rows.append({
            'conversation_id': row.name,
            'turn': i,
            'comment_id': cid,
            'text': text,
            'is_hate': i in hate_idx,   # original Qian et al. label, not used for selection
        })
    return rows


def flatten(raw_path):
    df = pd.read_csv(raw_path, sep=",", quotechar='"', engine="python", on_bad_lines="warn")
    print(f"[flatten] threads: {len(df):,}")
    all_rows = []
    for _, row in df.iterrows():
        all_rows.extend(expand_conversation(row))
    flat_df = pd.DataFrame(all_rows)
    print(f"[flatten] comments: {len(flat_df):,}")
    return flat_df


# ---------------------------------------------------------------- step 2: clean
def heuristic_flag(text):
    if pd.isna(text) or not isinstance(text, str):
        return False
    t = text.strip()
    if len(t) == 0:
        return False
    if t.lower() in {"[removed]", "[deleted]"}:
        return False
    if len(t.split()) < 3:
        return False
    if not re.search(r"[a-zA-Z]", t):
        return False
    return True


SYSTEM_PROMPT = (
    "You are a strict text-quality checker. You will be given a snippet of text "
    "extracted from a Reddit comment-flattening pipeline. Some snippets were parsed "
    "incorrectly and are broken: stray single words, fragments cut mid-sentence, "
    "garbled artifacts, or text missing essential context. "
    "Respond with exactly one word: VALID if the text reads as a coherent, "
    "complete comment a person could plausibly have written, or INVALID if it is "
    "a parsing artifact / fragment / broken text."
)


def llama_verdicts(texts, model_name, batch_size):
    from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float16, device_map="auto")
    pipe = pipeline("text-generation", model=model, tokenizer=tokenizer,
                    device_map="auto", batch_size=batch_size)

    def build_prompt(text):
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Text: \"{text}\"\n\nAnswer with only VALID or INVALID."},
        ]
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    prompts = [build_prompt(t) for t in texts]
    kwargs = dict(max_new_tokens=5, do_sample=False, temperature=None, top_p=None,
                  pad_token_id=tokenizer.eos_token_id, return_full_text=False)
    verdicts = []
    for out in tqdm(pipe(prompts, **kwargs), total=len(prompts), desc="[clean] LLaMA"):
        g = out[0]["generated_text"].strip().upper()
        verdicts.append("VALID" if "VALID" in g and "INVALID" not in g else "INVALID")

    del model, pipe
    torch.cuda.empty_cache()
    return verdicts


def clean(flat_df, model_name, batch_size, kept_ids_path=None):
    df = flat_df.copy()
    df["passes_heuristic"] = df[TEXT_COLUMN].apply(heuristic_flag)
    print(f"[clean] passed heuristic filter: {df['passes_heuristic'].sum():,} / {len(df):,}")

    auto_rejected = df[~df["passes_heuristic"]].copy()
    auto_rejected["llm_verdict"] = "rejected_heuristic"
    to_check = df[df["passes_heuristic"]].reset_index(drop=True)

    if kept_ids_path:
        kept = set(pd.read_csv(kept_ids_path)["comment_id"].astype(str))
        to_check["llm_verdict"] = ["VALID" if str(c) in kept else "INVALID" for c in to_check["comment_id"]]
        print(f"[clean] LLaMA step skipped, using kept ids from {kept_ids_path}")
    else:
        to_check["llm_verdict"] = llama_verdicts(to_check[TEXT_COLUMN].tolist(), model_name, batch_size)

    clean_df = to_check[to_check["llm_verdict"] == "VALID"].drop(columns=["passes_heuristic", "llm_verdict"])
    llm_rejected = to_check[to_check["llm_verdict"] == "INVALID"].drop(columns=["passes_heuristic"])
    rejected = pd.concat([auto_rejected.drop(columns=["passes_heuristic"]), llm_rejected], ignore_index=True)
    print(f"[clean] kept: {len(clean_df):,}   rejected: {len(rejected):,}")
    return clean_df, rejected


# ---------------------------------------------------------------- step 3: toxic
def toxic_filter(clean_df, threshold, batch_size):
    from transformers import AutoTokenizer, AutoModelForSequenceClassification

    device = "cuda" if torch.cuda.is_available() else "cpu"
    name = "s-nlp/roberta_toxicity_classifier"
    tokenizer = AutoTokenizer.from_pretrained(name)
    model = AutoModelForSequenceClassification.from_pretrained(name).to(device).eval()

    df = clean_df.dropna(subset=[TEXT_COLUMN]).reset_index(drop=True)
    texts = df[TEXT_COLUMN].astype(str).tolist()
    scores = []
    with torch.no_grad():
        for i in tqdm(range(0, len(texts), batch_size), desc="[toxic] RoBERTa"):
            enc = tokenizer(texts[i:i + batch_size], return_tensors="pt", padding=True,
                            truncation=True, max_length=512).to(device)
            probs = torch.softmax(model(**enc).logits, dim=-1)
            scores.extend(probs[:, 1].cpu().tolist())   # label 1 = toxic
    df["toxicity_score"] = scores
    toxic_df = df[df["toxicity_score"] > threshold].reset_index(drop=True)
    print(f"[toxic] scored: {len(df):,}   above {threshold}: {len(toxic_df):,}")
    return toxic_df


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", default="data/sources/qian2019en_reddit.csv",
                    help="qian2019en_reddit.csv from the original release")
    ap.add_argument("--out-dir", default="data/sources")
    ap.add_argument("--kept-ids", default=None,
                    help="CSV with a comment_id column; replaces the LLaMA step")
    ap.add_argument("--llama-model", default="meta-llama/Meta-Llama-3.1-8B-Instruct")
    ap.add_argument("--llama-batch-size", type=int, default=32)
    ap.add_argument("--tox-batch-size", type=int, default=32)
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--keep-duplicates", action="store_true", help="skip the de-duplication step")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    p = lambda name: os.path.join(args.out_dir, name)

    flat_df = flatten(args.raw)
    flat_df.to_csv(p("qian2019_reddit_flattened.csv"), index=False)

    clean_df, rejected = clean(flat_df, args.llama_model, args.llama_batch_size, args.kept_ids)
    clean_df.to_csv(p("qian2019_reddit_clean_FULL.csv"), index=False, encoding="utf-8")
    rejected.to_csv(p("qian2019_reddit_rejected.csv"), index=False, encoding="utf-8")
    if not args.kept_ids:
        clean_df[["comment_id"]].to_csv(p("reddit_kept_ids.csv"), index=False)

    toxic_df = toxic_filter(clean_df, args.threshold, args.tox_batch_size)
    n_toxic = len(toxic_df)
    if not args.keep_duplicates:
        toxic_df = drop_duplicate_texts(toxic_df, TEXT_COLUMN)
    toxic_df.to_csv(p("qian2019_reddit_toxic_above_0.5.csv"), index=False)

    print("\nSummary")
    print(f"  comments after flattening : {len(flat_df):,}   (paper: 22,309)")
    print(f"  after cleaning + LLaMA    : {len(clean_df):,}   (paper: 16,697)")
    print(f"  toxic (RoBERTa > {args.threshold})   : {n_toxic:,}")
    print(f"  unique toxic comments     : {len(toxic_df):,}   (paper: 6,192)")


if __name__ == "__main__":
    main()
