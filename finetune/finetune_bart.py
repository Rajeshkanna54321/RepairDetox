
import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

DATA_MODE = "accepted"

import argparse
import csv
import glob
import hashlib
import inspect
import json
import logging
import random
import sys
import time
import unicodedata

import numpy as np
import pandas as pd
import torch
from datasets import Dataset, load_dataset
from sklearn.model_selection import train_test_split
from transformers import (AutoModelForSeq2SeqLM, AutoModelForSequenceClassification, AutoTokenizer,
                          DataCollatorForSeq2Seq, EarlyStoppingCallback, Seq2SeqTrainer,
                          Seq2SeqTrainingArguments, TrainerCallback)
from transformers.trainer_utils import get_last_checkpoint

try:
    import sacrebleu
except ImportError:
    sacrebleu = None





class C:

    # Released splits used in the paper (train / validation / test).
    # Default: load them from Hugging Face. A local folder with train.csv, val.csv, test.csv also works.
    HF_DATASET   = "RAJESHKANNA21/RepairDetox-corpus"
    EXPECTED_SPLITS = {"train": 32634, "val": 1813, "test": 1814}

    ACCEPTED_CSV = "data/corpus/combined_accepted.csv"   # only used with --rebuild_splits
    PARADETOX_TRAIN = "data/paradetox/paradetox_train_dedup.csv"   # only used with --train_set same_size_paradetox
    OUTPUT_ROOT  = "outputs/finetune"
    MODELS       = {"base": "facebook/bart-base", "large": "facebook/bart-large"}
    SIZE         = "large"
    MODEL        = MODELS[SIZE]
    MODEL_TAG    = "bart_large"

    TOXIC_COL  = "toxic_text"
    TARGET_COL = "detox_text_clean"
    SOURCE_COL = "source"


    MAX_LEN    = 256
    MIN_CHARS  = 4
    DROP_FLAGS = ["flag_explanation", "flag_profanity", "hit_max_tokens"]


    VAL_SIZE   = 0.05
    TEST_SIZE  = 0.05
    SPLIT_SEED = 42


    EPOCHS           = 20
    PATIENCE         = 6
    LR               = 3e-5
    BATCH            = 16
    GRAD_ACC         = 4
    WARMUP           = 0.06
    WEIGHT_DECAY     = 0.01
    SAVE_TOTAL_LIMIT = 3
    NUM_WORKERS      = 4


    NUM_BEAMS       = 4
    NO_REPEAT_NGRAM = 3
    GEN_BATCH       = 32


    TOXICITY_ROBERTA = "s-nlp/roberta_toxicity_classifier"
    COLA_MODEL       = "cointegrated/roberta-large-cola-krishna2020"
    WIETING_DIR      = "third_party/emnlp2021"
    TOX_THRESHOLD    = 0.5
    FL_THRESHOLD     = 0.5
    SCORER_BATCH     = 32
    VAL_SCORE_MAX    = None






    BENCHMARKS = {
        "paradetox": {"path": "data/benchmarks/paradetox_test.txt", "text_col": None,
                      "ref_col": None, "ref_path": None},
    }

    @classmethod
    def wieting_paths(cls):
        return (os.path.join(cls.WIETING_DIR, "metric"),
                os.path.join(cls.WIETING_DIR, "models", "sim", "sim.pt"),
                os.path.join(cls.WIETING_DIR, "models", "sim", "sim.sp.30k.model"))


logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("finetune")





def norm_key(s) -> str:
    return " ".join(unicodedata.normalize("NFKC", "" if s is None else str(s)).lower().split())


def truthy(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().str.lower().isin(["true", "1", "1.0", "yes"])


def mode_dir(mode: str = None) -> str:
    return os.path.join(C.OUTPUT_ROOT, C.MODEL_TAG, mode or DATA_MODE)


def model_tag(model_name: str) -> str:
    name = model_name.rstrip("/").split("/")[-1].lower()
    return "".join(ch if ch.isalnum() else "_" for ch in name)


def fingerprint(df: pd.DataFrame) -> str:
    ids = sorted(f"{s}:{r}" for s, r in zip(df[C.SOURCE_COL], df["source_row"]))
    return hashlib.md5("\n".join(ids).encode()).hexdigest()[:12]


def read_benchmark(spec: dict):
    path = spec["path"]
    refs = None
    if path.lower().endswith(".txt"):
        with open(path, encoding="utf-8") as f:
            lines = [ln for ln in f.read().splitlines() if ln.strip()]
        if lines and all("\t" in ln for ln in lines):
            texts = [ln.split("\t")[0].strip() for ln in lines]
            refs = [ln.split("\t")[1].strip() for ln in lines]
        else:
            texts = [ln.strip() for ln in lines]
    else:
        d = pd.read_csv(path, keep_default_na=False)
        if not spec.get("text_col") or spec["text_col"] not in d.columns:
            raise KeyError(f"set text_col for {path}; columns: {list(d.columns)}")
        texts = d[spec["text_col"]].astype(str).str.strip().tolist()
        if spec.get("ref_col") and spec["ref_col"] in d.columns:
            refs = d[spec["ref_col"]].astype(str).str.strip().tolist()
    if spec.get("ref_path"):
        with open(spec["ref_path"], encoding="utf-8") as f:
            r = [ln.strip() for ln in f.read().splitlines() if ln.strip()]
        if len(r) == len(texts):
            refs = r
        else:
            log.warning("ref_path has %d lines but %d texts; references ignored", len(r), len(texts))
    return texts, refs


def active_benchmarks() -> dict:
    out = {}
    for name, spec in C.BENCHMARKS.items():
        if spec.get("path") and os.path.exists(spec["path"]):
            out[name] = spec
        elif spec.get("path"):
            log.warning("Benchmark %s: file not found (%s), skipped", name, spec["path"])
    return out


class CSVMetricsCallback(TrainerCallback):
    def __init__(self, path):
        self.path = path

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        if not metrics:
            return
        row = {"epoch": round(state.epoch or 0, 2), "step": state.global_step, **metrics}
        new = not os.path.isfile(self.path)
        with open(self.path, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(row.keys()), extrasaction="ignore")
            if new:
                w.writeheader()
            w.writerow(row)





def load_released_splits(source: str, tokenizer):
    """Load the released train / validation / test splits (used in the paper).

    source: a Hugging Face dataset id (default C.HF_DATASET) or a local folder
    with train.csv, val.csv and test.csv.
    """
    if os.path.isdir(source):
        log.info("SPLITS: local folder %s", source)
        frames = {s: pd.read_csv(os.path.join(source, f"{s}.csv"), keep_default_na=False)
                  for s in ["train", "val", "test"]}
    else:
        log.info("SPLITS: Hugging Face dataset %s (run `hf auth login` if access is gated)", source)
        ds = load_dataset(source)
        names = {"train": "train", "val": "validation", "test": "test"}
        frames = {s: ds[n].to_pandas() for s, n in names.items()}

    for s, d in frames.items():
        missing = [c for c in [C.TOXIC_COL, C.TARGET_COL, C.SOURCE_COL] if c not in d.columns]
        if missing:
            sys.exit(f"ERROR: columns {missing} not in the {s} split. Columns: {list(d.columns)}")
        d[C.TOXIC_COL] = d[C.TOXIC_COL].astype(str).str.strip()
        d[C.TARGET_COL] = d[C.TARGET_COL].astype(str).str.strip()
        if "source_row" not in d.columns:
            d["source_row"] = np.arange(len(d))
        if "_src_tokens" not in d.columns or "_tgt_tokens" not in d.columns:
            d["_src_tokens"] = [len(x) for x in tokenizer(d[C.TOXIC_COL].tolist(), verbose=False)["input_ids"]]
            d["_tgt_tokens"] = [len(x) for x in tokenizer(d[C.TARGET_COL].tolist(), verbose=False)["input_ids"]]
        if len(d) != C.EXPECTED_SPLITS[s]:
            log.warning("%s split has %d rows; the paper uses %d", s, len(d), C.EXPECTED_SPLITS[s])

    flow = [{"stage": f"released_{s}", "pairs": len(d)} for s, d in frames.items()]
    return frames["train"], frames["val"], frames["test"], flow


def load_and_filter(tokenizer):
    path = C.ACCEPTED_CSV
    log.info("DATA: %s", path)
    df = pd.read_csv(path, low_memory=False, keep_default_na=False)

    missing = [c for c in [C.TOXIC_COL, C.TARGET_COL] if c not in df.columns]
    if missing:
        sys.exit(f"ERROR: columns {missing} not in {path}. Columns: {list(df.columns)}")
    if C.SOURCE_COL not in df.columns:
        df[C.SOURCE_COL] = "unknown"
    if "source_row" not in df.columns:
        df["source_row"] = np.arange(len(df))
    if "final_source" not in df.columns:
        df["final_source"] = "accepted"
    df[C.TOXIC_COL] = df[C.TOXIC_COL].astype(str).str.strip()
    df[C.TARGET_COL] = df[C.TARGET_COL].astype(str).str.strip()
    df["_row_num"] = pd.to_numeric(df["source_row"], errors="coerce")
    df["_key"] = df[C.TOXIC_COL].map(norm_key)

    fb = (df["final_source"] != "accepted").to_numpy()
    if fb.any():
        sys.exit(f"ERROR: {fb.sum()} non-accepted rows in {path}; the corpus must contain accepted pairs only")

    flow = [{"stage": "loaded", "pairs": len(df)}]
    keep = np.ones(len(df), dtype=bool)

    def drop(stage, mask):
        nonlocal keep
        mask = np.asarray(mask, dtype=bool)
        flow.append({"stage": f"dropped_{stage}", "pairs": int((mask & keep).sum())})
        keep &= ~mask

    drop(f"shorter_than_{C.MIN_CHARS}_chars",
         (df[C.TOXIC_COL].str.len() < C.MIN_CHARS) | (df[C.TARGET_COL].str.len() < C.MIN_CHARS))
    for flag in C.DROP_FLAGS:
        if flag in df.columns:
            drop(flag, truthy(df[flag]))
        else:
            log.warning("Flag column %s not found; nothing dropped for it", flag)

    src_len = [len(x) for x in tokenizer(df[C.TOXIC_COL].tolist(), add_special_tokens=True, verbose=False)["input_ids"]]
    tgt_len = [len(x) for x in tokenizer(df[C.TARGET_COL].tolist(), add_special_tokens=True, verbose=False)["input_ids"]]
    df["_src_tokens"], df["_tgt_tokens"] = src_len, tgt_len
    drop(f"longer_than_{C.MAX_LEN}_tokens", (df["_src_tokens"] > C.MAX_LEN) | (df["_tgt_tokens"] > C.MAX_LEN))

    for name, spec in active_benchmarks().items():
        try:
            bench_keys = {k for k in map(norm_key, read_benchmark(spec)[0]) if k}
        except Exception as e:
            log.warning("Benchmark %s could not be read: %s", name, e)
            continue
        drop(f"in_{name}_test", df["_key"].isin(bench_keys))


    order = df.sort_values([C.SOURCE_COL, "_row_num"], kind="mergesort").index
    dup = pd.Series(False, index=df.index)
    kept_sorted = [i for i in order if keep[i]]
    dup.loc[kept_sorted] = df.loc[kept_sorted, "_key"].duplicated().to_numpy()
    drop("duplicate_source", dup.to_numpy())

    flow.append({"stage": "kept", "pairs": int(keep.sum())})
    return df[keep].copy(), flow


def merge_rare_strata(strat: pd.Series, source: pd.Series, min_count: int) -> pd.Series:
    strat = strat.astype(str).copy()
    counts = strat.value_counts()
    big = counts[counts >= min_count]
    if big.empty:
        return pd.Series("all", index=strat.index)
    for label in counts[counts < min_count].index:
        rows = strat == label
        src = str(source[rows].iloc[0])
        same = big[[lab for lab in big.index if lab.startswith(src + "_")]]
        strat[rows] = same.idxmax() if len(same) else big.idxmax()
    return strat


def make_splits(pool: pd.DataFrame):
    pool = pool.sort_values([C.SOURCE_COL, "_row_num"], kind="mergesort").reset_index(drop=True)
    words = pool[C.TOXIC_COL].str.split().str.len()
    length_bin = pd.qcut(words.rank(method="first"), q=3, labels=["short", "medium", "long"]).astype(str)
    pool["_strat"] = merge_rare_strata(pool[C.SOURCE_COL].astype(str) + "_" + length_bin, pool[C.SOURCE_COL], 20)

    hold = C.VAL_SIZE + C.TEST_SIZE
    train, holdout = train_test_split(pool, test_size=hold, random_state=C.SPLIT_SEED, stratify=pool["_strat"])
    if C.TEST_SIZE > 0:
        holdout = holdout.copy()
        holdout["_strat"] = merge_rare_strata(holdout["_strat"], holdout[C.SOURCE_COL], 2)
        val, test = train_test_split(holdout, test_size=C.TEST_SIZE / hold, random_state=C.SPLIT_SEED,
                                     stratify=holdout["_strat"])
    else:
        val, test = holdout, holdout.iloc[0:0]
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


def build_data(tokenizer, splits_source=None):
    if splits_source:
        train, val, test, flow = load_released_splits(splits_source, tokenizer)
    else:
        pool, flow = load_and_filter(tokenizer)
        train, val, test = make_splits(pool)

    out = os.path.join(mode_dir(), "data")
    os.makedirs(out, exist_ok=True)
    cols = [c for c in [C.SOURCE_COL, "source_id", "source_row", "final_source", "attempt_number",
                        C.TOXIC_COL, C.TARGET_COL, "_src_tokens", "_tgt_tokens"] if c in train.columns]
    for name, d in [("train", train), ("val", val), ("test", test)]:
        d[cols].to_csv(os.path.join(out, f"{name}.csv"), index=False)
    pd.DataFrame(flow).to_csv(os.path.join(out, "data_flow.csv"), index=False)

    per_source = (pd.concat([train.assign(split="train"), val.assign(split="val"), test.assign(split="test")])
                  .groupby(["split", C.SOURCE_COL]).size().unstack(fill_value=0))
    per_source.to_csv(os.path.join(out, "split_by_source.csv"))
    summary = {
        "data_mode": DATA_MODE, "model": C.MODEL, "flow": flow,
        "splits_source": splits_source or f"rebuilt from {C.ACCEPTED_CSV}",
        "train_total": len(train), "val": len(val), "test": len(test),
        "val_fingerprint": fingerprint(val), "test_fingerprint": fingerprint(test),
        "max_len": C.MAX_LEN, "drop_flags": C.DROP_FLAGS, "split_seed": C.SPLIT_SEED,
        "target_tokens_mean": round(float(train["_tgt_tokens"].mean()), 1),
    }
    with open(os.path.join(out, "data_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 70)
    print(f"DATA FLOW ({C.MODEL})")
    print("=" * 70)
    print(pd.DataFrame(flow).to_string(index=False))
    print(f"\nSPLIT  train {len(train)} | val {len(val)} | test {len(test)}")
    print(per_source.to_string())
    print(f"val fingerprint  {summary['val_fingerprint']}   test fingerprint  {summary['test_fingerprint']}")
    print("(identical for bart-base and bart-large)\n")
    return train, val, test, summary





_S = {}


def _load_clf(name: str, device: str):
    tok = AutoTokenizer.from_pretrained(name)
    mdl = AutoModelForSequenceClassification.from_pretrained(name).to(device).eval()
    return tok, mdl


def _load_wieting():
    repo, model_path, sp_path = C.wieting_paths()
    if repo not in sys.path:
        sys.path.insert(0, repo)
    from wieting_similarity.similarity_evaluator import SimilarityEvaluator
    return SimilarityEvaluator(model_path=model_path, tokenizer_path=sp_path, gpu=False)


def load_scorers(device: str):
    if _S:
        return
    log.info("Loading evaluation models (RoBERTa toxicity, CoLA, Wieting)...")
    _S["tox"] = _load_clf(C.TOXICITY_ROBERTA, device)
    _S["cola"] = _load_clf(C.COLA_MODEL, device)
    _S["wieting"] = _load_wieting()
    _S["device"] = device


def _probs(key: str, texts: list, label: int) -> np.ndarray:
    tok, mdl = _S[key]
    out = []
    for i in range(0, len(texts), C.SCORER_BATCH):
        enc = tok(texts[i:i + C.SCORER_BATCH], return_tensors="pt", padding=True, truncation=True,
                  max_length=256).to(_S["device"])
        with torch.no_grad():
            out.extend(torch.softmax(mdl(**enc).logits.float(), dim=-1)[:, label].cpu().tolist())
    return np.array(out)


def score_outputs(srcs: list, outs: list, refs=None):
    p_tox = _probs("tox", outs, 1)
    non_toxic = p_tox < C.TOX_THRESHOLD
    sim = np.array([float(s) for s in _S["wieting"].find_similarity_batched(srcs, outs, batch_size=C.SCORER_BATCH)])
    p_fl = _probs("cola", outs, 0)
    fluent = p_fl >= C.FL_THRESHOLD
    joint = non_toxic * np.maximum(sim, 0.0) * fluent
    res = {"ACC": 100 * float(non_toxic.mean()), "SIM": 100 * float(sim.mean()),
           "FL": 100 * float(fluent.mean()), "J": float(joint.mean())}
    if refs is not None and sacrebleu is not None:
        res["BLEU"] = float(sacrebleu.corpus_bleu(outs, [refs]).score)
    per = pd.DataFrame({"toxic": srcs, "output": outs, "p_toxic": p_tox, "non_toxic": non_toxic,
                        "sim": sim, "p_fluent": p_fl, "fluent": fluent, "joint": joint})
    if refs is not None:
        per.insert(2, "reference", refs)
    return {k: round(v, 4) for k, v in res.items()}, per


def make_compute_metrics(tokenizer, val_src: list, val_ref: list):
    def fn(eval_pred):
        preds = eval_pred.predictions
        if isinstance(preds, tuple):
            preds = preds[0]
        preds = np.asarray(preds)
        preds = np.where((preds < 0) | (preds >= len(tokenizer)), tokenizer.pad_token_id, preds)
        outs = [p.strip() for p in tokenizer.batch_decode(preds, skip_special_tokens=True)]
        if len(outs) != len(val_src):
            raise RuntimeError(f"{len(outs)} predictions for {len(val_src)} val pairs")
        n = len(outs) if C.VAL_SCORE_MAX is None else min(C.VAL_SCORE_MAX, len(outs))
        res, _ = score_outputs(val_src[:n], outs[:n], val_ref[:n])
        return res
    return fn


def generate_texts(model, tokenizer, texts: list) -> list:
    model.eval()
    outs = [""] * len(texts)
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    for s in range(0, len(order), C.GEN_BATCH):
        idx = order[s:s + C.GEN_BATCH]
        enc = tokenizer([texts[i] for i in idx], return_tensors="pt", padding=True, truncation=True,
                        max_length=C.MAX_LEN).to(model.device)
        enc.pop("token_type_ids", None)
        with torch.no_grad():
            gen = model.generate(**enc, generation_config=model.generation_config)
        for i, t in zip(idx, tokenizer.batch_decode(gen, skip_special_tokens=True)):
            outs[i] = t.strip()
    return outs


def evaluate_set(name: str, model, tokenizer, texts: list, refs, run_dir: str) -> dict:
    outs = generate_texts(model, tokenizer, texts)
    res, per = score_outputs(texts, outs, refs)
    res["n"] = len(texts)
    per.to_csv(os.path.join(run_dir, f"predictions_{name}.csv"), index=False)
    log.info("%-10s n=%d  ACC %.2f  SIM %.2f  FL %.2f  J %.4f%s", name, len(texts), res["ACC"],
             res["SIM"], res["FL"], res["J"], f"  BLEU {res['BLEU']:.2f}" if "BLEU" in res else "")
    return res





def summarize():
    rows = []
    for path in sorted(glob.glob(os.path.join(C.OUTPUT_ROOT, "*", "*", "seed_*", "results.json"))):
        with open(path) as f:
            r = json.load(f)
        tag = r.get("model_tag") or model_tag(r.get("model", path.split(os.sep)[-4]))
        for set_name, m in r.get("evaluation", {}).items():
            rows.append({"model": tag, "data_mode": r["data_mode"], "seed": r["seed"], "set": set_name, **m})
    if not rows:
        print(f"No results.json under {C.OUTPUT_ROOT}/<model>/<data_mode>/seed_*")
        return
    df = pd.DataFrame(rows)
    metrics = [m for m in ["ACC", "SIM", "FL", "BLEU", "J"] if m in df.columns]
    keys = ["set", "model", "data_mode"]
    agg = df.groupby(keys)[metrics].agg(["mean", "std"])
    n = df.groupby(keys)["seed"].nunique().rename("n_seeds")
    table = pd.DataFrame(index=agg.index)
    for m in metrics:
        dec = 4 if m == "J" else 2
        table[m] = [f"{a:.{dec}f} ± {b:.{dec}f}" if pd.notna(b) else f"{a:.{dec}f}"
                    for a, b in zip(agg[(m, "mean")], agg[(m, "std")])]
    table = table.join(n)
    out = os.path.join(C.OUTPUT_ROOT, "summary_over_seeds.csv")
    table.to_csv(out)
    df.to_csv(os.path.join(C.OUTPUT_ROOT, "all_seed_results.csv"), index=False)
    print(table.to_string())
    print(f"\nSaved: {out}")





def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=42, help="training seed (the split does not change)")
    p.add_argument("--splits", default=None,
                   help=f"released splits: Hugging Face dataset id or local folder with train/val/test.csv "
                        f"(default {C.HF_DATASET})")
    p.add_argument("--rebuild_splits", action="store_true",
                   help="ignore the released splits and rebuild them from the corpus CSV (--data)")
    p.add_argument("--split_seed", type=int, default=None, help=f"default {C.SPLIT_SEED}; only with --rebuild_splits")
    p.add_argument("--train_set", default="accepted", choices=TRAIN_SETS,
                   help="training data of the data-effect experiments (Table 10); validation and test are unchanged")
    p.add_argument("--train_fraction", type=float, default=1.0,
                   help="train on this share of the released train split (e.g. 0.25, 0.5, 0.75); "
                        "stratified by source, fixed seed; validation and test are unchanged")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--size", choices=sorted(C.MODELS), default=None,
                   help="base = facebook/bart-base, large = facebook/bart-large")
    p.add_argument("--model", default=None, help="any other seq2seq checkpoint (overrides --size)")
    p.add_argument("--data", default=None, help=f"corpus CSV for --rebuild_splits (default {C.ACCEPTED_CSV})")
    p.add_argument("--output_root", default=None, help=f"default {C.OUTPUT_ROOT}")
    p.add_argument("--paradetox_test", default=None,
                   help=f"ParaDetox test file (default {C.BENCHMARKS['paradetox']['path']})")
    p.add_argument("--wieting_dir", default=None, help=f"default {C.WIETING_DIR}")
    p.add_argument("--resume", action="store_true", help="continue from the last checkpoint of this seed")
    p.add_argument("--data_only", action="store_true", help="load or build the splits, print the counts and stop")
    p.add_argument("--summarize", action="store_true", help="mean +- std over all finished seeds and stop")
    return p.parse_args()


def apply_paths(a):
    if a.data:
        C.ACCEPTED_CSV = a.data
    if a.output_root:
        C.OUTPUT_ROOT = a.output_root
    if a.paradetox_test:
        C.BENCHMARKS["paradetox"]["path"] = a.paradetox_test
    if a.wieting_dir:
        C.WIETING_DIR = a.wieting_dir


TRAIN_SETS = ["accepted", "first_attempt_only", "repaired_only", "first_attempt_same_size",
              "same_size_ours", "same_size_paradetox"]


def select_train(train: pd.DataFrame, train_set: str) -> pd.DataFrame:
    """Training data of the data-effect experiments (Table 10). Subsets use a fixed seed."""
    att = pd.to_numeric(train["attempt_number"], errors="coerce")
    first, repaired = train[att == 1], train[att > 1]
    if train_set == "accepted":
        return train
    if train_set == "first_attempt_only":          # corpus without the feedback loop
        return first.reset_index(drop=True)
    if train_set == "repaired_only":               # pairs recovered in attempts 2-6
        return repaired.reset_index(drop=True)
    if train_set == "first_attempt_same_size":     # attempt-1 pairs, as many as the recovered pairs
        return first.sample(n=len(repaired), random_state=C.SPLIT_SEED).reset_index(drop=True)
    para = pd.read_csv(C.PARADETOX_TRAIN, keep_default_na=False)
    para = pd.DataFrame({C.SOURCE_COL: "paradetox", "source_row": np.arange(len(para)),
                         C.TOXIC_COL: para["en_toxic_comment"].astype(str).str.strip(),
                         C.TARGET_COL: para["en_neutral_comment"].astype(str).str.strip()})
    if train_set == "same_size_paradetox":         # the human-written ParaDetox training pairs
        return para
    if train_set == "same_size_ours":              # our pairs, as many as the ParaDetox pairs
        return train.sample(n=len(para), random_state=C.SPLIT_SEED).reset_index(drop=True)
    raise ValueError(train_set)


def subsample_train(train: pd.DataFrame, fraction: float) -> pd.DataFrame:
    """Stratified (by source) subset of the train split; same subset for every training seed."""
    sub, _ = train_test_split(train, train_size=fraction, random_state=C.SPLIT_SEED,
                              stratify=train[C.SOURCE_COL])
    return sub.reset_index(drop=True)


def main():
    global DATA_MODE
    a = parse_args()
    apply_paths(a)
    if a.summarize:
        summarize()
        return
    if a.split_seed is not None:
        C.SPLIT_SEED = a.split_seed
    if a.epochs is not None:
        C.EPOCHS = a.epochs
    if a.size:
        C.SIZE, C.MODEL = a.size, C.MODELS[a.size]
    if a.model:
        C.MODEL = a.model
    C.MODEL_TAG = model_tag(C.MODEL)

    if not 0 < a.train_fraction <= 1:
        sys.exit("ERROR: --train_fraction must be in (0, 1]")
    if a.train_fraction < 1 and a.train_set != "accepted":
        sys.exit("ERROR: use either --train_fraction or --train_set, not both")
    if a.train_fraction < 1:
        DATA_MODE = f"subset_{round(a.train_fraction * 100)}"
    elif a.train_set != "accepted":
        DATA_MODE = a.train_set

    tokenizer = AutoTokenizer.from_pretrained(C.MODEL)
    splits_source = None if a.rebuild_splits else (a.splits or C.HF_DATASET)
    train_df, val_df, test_df, data_summary = build_data(tokenizer, splits_source)
    if a.train_set != "accepted":
        train_df = select_train(train_df, a.train_set)
        data_summary["train_set"] = a.train_set
        data_summary["train_total"] = len(train_df)
        train_df.to_csv(os.path.join(mode_dir(), "data", "train_subset.csv"), index=False)
        print(f"TRAIN SET {a.train_set}: {len(train_df)} pairs "
              f"{train_df[C.SOURCE_COL].value_counts().to_dict()} | val {len(val_df)} | test {len(test_df)} (unchanged)")
    if a.train_fraction < 1:
        train_df = subsample_train(train_df, a.train_fraction)
        data_summary["train_fraction"] = a.train_fraction
        data_summary["train_total"] = len(train_df)
        train_df.to_csv(os.path.join(mode_dir(), "data", "train_subset.csv"), index=False)
        print(f"TRAIN SUBSET {a.train_fraction:.0%}: {len(train_df)} pairs "
              f"{train_df[C.SOURCE_COL].value_counts().to_dict()} | val {len(val_df)} | test {len(test_df)} (unchanged)")
    if a.data_only:
        return

    run_dir = os.path.join(mode_dir(), f"seed_{a.seed}")
    os.makedirs(run_dir, exist_ok=True)
    last_ckpt = get_last_checkpoint(run_dir) if os.path.isdir(run_dir) else None
    if os.path.exists(os.path.join(run_dir, "results.json")) and not a.resume:
        print(f"{C.MODEL} | {DATA_MODE} | seed {a.seed} is already finished ({run_dir}/results.json).")
        return
    if last_ckpt and not a.resume:
        sys.exit(f"ERROR: {run_dir} has checkpoints from an unfinished run. Use --resume to continue it, "
                 f"or delete the folder to start again.")
    if a.resume and not last_ckpt:
        log.warning("--resume given but no checkpoint in %s; starting from scratch", run_dir)

    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    do_bf16 = dev == "cuda" and torch.cuda.is_bf16_supported()
    do_fp16 = dev == "cuda" and not do_bf16
    if dev == "cuda":
        torch.cuda.manual_seed_all(a.seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)
        if torch.cuda.device_count() > 1:
            log.warning("%d GPUs visible; set CUDA_VISIBLE_DEVICES to one GPU", torch.cuda.device_count())
    log.info("MODEL %s | seed %d | device %s | bf16 %s | out %s", C.MODEL, a.seed, dev, do_bf16, run_dir)

    load_scorers(dev)
    model = AutoModelForSeq2SeqLM.from_pretrained(C.MODEL)
    gc = model.generation_config
    gc.num_beams, gc.max_length = C.NUM_BEAMS, C.MAX_LEN
    gc.no_repeat_ngram_size, gc.early_stopping = C.NO_REPEAT_NGRAM, True

    def prep(batch):
        enc = tokenizer(batch[C.TOXIC_COL], max_length=C.MAX_LEN, truncation=True)
        enc["labels"] = tokenizer(text_target=batch[C.TARGET_COL], max_length=C.MAX_LEN, truncation=True)["input_ids"]
        return enc

    def to_ds(d):
        ds = Dataset.from_pandas(d[[C.TOXIC_COL, C.TARGET_COL]].reset_index(drop=True), preserve_index=False)
        return ds.map(prep, batched=True, remove_columns=[C.TOXIC_COL, C.TARGET_COL])

    train_ds, val_ds = to_ds(train_df), to_ds(val_df)


    ta_params = inspect.signature(Seq2SeqTrainingArguments.__init__).parameters
    version_kw = {"eval_strategy" if "eval_strategy" in ta_params else "evaluation_strategy": "epoch"}
    if "warmup_ratio" in ta_params:
        version_kw["warmup_ratio"] = C.WARMUP
    else:
        version_kw["warmup_steps"] = C.WARMUP
    targs = Seq2SeqTrainingArguments(
        output_dir=run_dir, report_to="none",
        per_device_train_batch_size=C.BATCH, per_device_eval_batch_size=C.BATCH,
        gradient_accumulation_steps=C.GRAD_ACC, learning_rate=C.LR, lr_scheduler_type="cosine",
        weight_decay=C.WEIGHT_DECAY, num_train_epochs=C.EPOCHS,
        seed=a.seed, data_seed=a.seed, bf16=do_bf16, fp16=do_fp16,
        save_strategy="epoch", save_total_limit=C.SAVE_TOTAL_LIMIT,
        load_best_model_at_end=True, metric_for_best_model="J", greater_is_better=True,
        predict_with_generate=True, generation_max_length=C.MAX_LEN, generation_num_beams=C.NUM_BEAMS,
        logging_steps=50, logging_first_step=True,
        dataloader_num_workers=C.NUM_WORKERS, dataloader_pin_memory=(dev == "cuda"),
        **version_kw,
    )
    tr_kwargs = dict(
        model=model, args=targs, train_dataset=train_ds, eval_dataset=val_ds,
        data_collator=DataCollatorForSeq2Seq(tokenizer, model=model, label_pad_token_id=-100),
        compute_metrics=make_compute_metrics(tokenizer, val_df[C.TOXIC_COL].tolist(), val_df[C.TARGET_COL].tolist()),
        callbacks=[EarlyStoppingCallback(early_stopping_patience=C.PATIENCE),
                   CSVMetricsCallback(os.path.join(run_dir, "training_metrics.csv"))],
    )
    if "processing_class" in inspect.signature(Seq2SeqTrainer.__init__).parameters:
        tr_kwargs["processing_class"] = tokenizer
    else:
        tr_kwargs["tokenizer"] = tokenizer
    trainer = Seq2SeqTrainer(**tr_kwargs)

    trainer.train(resume_from_checkpoint=True if (a.resume and last_ckpt) else None)

    final_dir = os.path.join(run_dir, "final_model")
    trainer.save_model(final_dir)
    tokenizer.save_pretrained(final_dir)
    log.info("Best checkpoint: %s (val J %s) -> saved as %s", trainer.state.best_model_checkpoint,
             trainer.state.best_metric, final_dir)


    best = trainer.model
    evaluation = {}
    if len(test_df):
        evaluation["internal_test"] = evaluate_set("internal_test", best, tokenizer, test_df[C.TOXIC_COL].tolist(),
                                                   test_df[C.TARGET_COL].tolist(), run_dir)
    for name, spec in active_benchmarks().items():
        try:
            texts, refs = read_benchmark(spec)
            evaluation[name] = evaluate_set(name, best, tokenizer, texts, refs, run_dir)
        except Exception as e:
            log.error("Benchmark %s failed: %s", name, e)

    epochs_run = [h.get("epoch") for h in trainer.state.log_history if "eval_J" in h]
    results = {
        "data_mode": DATA_MODE, "seed": a.seed, "model": C.MODEL, "model_tag": C.MODEL_TAG,
        "best_checkpoint": trainer.state.best_model_checkpoint, "best_val_J": trainer.state.best_metric,
        "epochs_evaluated": epochs_run, "data": data_summary, "evaluation": evaluation,
        "hyperparameters": {k: getattr(C, k) for k in ["EPOCHS", "PATIENCE", "LR", "BATCH", "GRAD_ACC", "WARMUP",
                                                       "WEIGHT_DECAY", "MAX_LEN", "NUM_BEAMS", "NO_REPEAT_NGRAM"]},
        "versions": {"torch": torch.__version__, "transformers": __import__("transformers").__version__},
    }
    with open(os.path.join(run_dir, "results.json"), "w") as f:
        json.dump(results, f, indent=2, default=str)

    print("\n" + "=" * 70)
    print(f"DONE  {C.MODEL} | seed {a.seed} | best val J {trainer.state.best_metric}")
    for name, m in evaluation.items():
        print(f"  {name:<14} " + "  ".join(f"{k} {v}" for k, v in m.items()))
    print(f"Results: {os.path.join(run_dir, 'results.json')}")


if __name__ == "__main__":
    main()
