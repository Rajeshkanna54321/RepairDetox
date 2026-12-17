
import os

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import argparse
import csv
import glob
import json
import logging
import random
import re
import sys
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSeq2SeqLM, AutoModelForSequenceClassification, AutoTokenizer

try:
    import sacrebleu
except ImportError:
    sacrebleu = None

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("bench")





class C:
    FINETUNE_ROOT = "outputs/finetune"
    OUTPUT_DIR    = "outputs/eval_benchmarks"
    BENCH_DIR     = "data/benchmarks"
    WIETING_DIR   = "third_party/emnlp2021"



    DATASETS = [
        {"name": "paradetox", "label": "ParaDetox", "type": "explicit", "file": "paradetox_test.txt",
         "ref_file": "paradetox_test_refs.tsv", "text_col": None, "ref_col": None},
        {"name": "appdia", "label": "APPDIA", "type": "explicit", "file": "appdia_test.tsv",
         "text_col": None, "ref_col": None},
        {"name": "detoxllm", "label": "DetoxLLM", "type": "explicit", "file": "detoxllm_test.csv",
         "hf_dataset": None, "hf_split": "test", "text_col": None, "ref_col": None},
        {"name": "magr", "label": "MAgr", "type": "implicit", "file": "magr_test.csv", "implicit_format": True},
        {"name": "sbf", "label": "SBF", "type": "implicit", "file": "sbf_test.csv", "implicit_format": True,
         "subsample": 300},
        {"name": "dynahate", "label": "DynaHate", "type": "implicit", "file": "dynahate_test.csv",
         "implicit_format": True, "subsample": 2011},
    ]

    TEXT_CANDIDATES = ["toxic_text", "toxic", "offensive-text", "offensive_text", "en_toxic_comment",
                       "toxic_comment", "toxic_sentence", "comment_text", "input", "text", "sentence",
                       "comment", "source"]
    REF_CANDIDATES  = ["style-transferred-text", "style_transferred_text", "en_neutral_comment", "neutral",
                       "neutral_text", "neutral_comment", "non_toxic", "non-toxic", "nontoxic", "detoxified",
                       "detoxified_text", "detox_text", "reference", "target", "rewrite", "paraphrase"]
    TOXIC_COL_CANDIDATES = ["toxic", "toxic_text", "en_toxic_comment", "toxic_comment", "input", "source", "text"]

    TOX_EXPLICIT = "s-nlp/roberta_toxicity_classifier"
    TOX_IMPLICIT = "tomh/toxigen_roberta"
    COLA_MODEL   = "cointegrated/roberta-large-cola-krishna2020"
    SIMCSE_MODEL = "princeton-nlp/sup-simcse-roberta-large"

    MAX_SRC_LEN   = 256
    MAX_TGT_LEN   = 256
    NUM_BEAMS     = 4
    GEN_BATCH     = 32
    SCORER_BATCH  = 32
    TOX_THRESHOLD = 0.5
    FL_THRESHOLD  = 0.5
    BERTSCORE     = True
    SEED          = 42


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def norm_key(s) -> str:
    return " ".join(unicodedata.normalize("NFKC", "" if s is None else str(s)).lower().split())


def bench_path(name: str) -> str:
    return os.path.join(C.BENCH_DIR, name) if name else None





def _pick(df: pd.DataFrame, wanted, candidates, what: str, required=True):
    if wanted:
        if wanted not in df.columns:
            raise KeyError(f"{what} column '{wanted}' not found. Columns: {list(df.columns)}")
        return wanted
    for c in candidates:
        if c in df.columns:
            return c
    lower = {c.lower(): c for c in df.columns}
    for c in candidates:
        if c.lower() in lower:
            return lower[c.lower()]
    if required:
        raise KeyError(f"No {what} column found. Columns: {list(df.columns)} -> set '{what}_col' in DATASETS")
    return None


def _read_table(src: str) -> pd.DataFrame:
    low = src.lower()
    if low.endswith(".parquet"):
        return pd.read_parquet(src).astype(str)
    if low.endswith(".tsv"):
        return pd.read_csv(src, sep="\t", quoting=csv.QUOTE_NONE, keep_default_na=False, dtype=str)
    if low.endswith(".jsonl"):
        return pd.read_json(src, lines=True, dtype=False)
    if low.endswith(".json"):
        try:
            return pd.read_json(src, dtype=False)
        except ValueError:
            return pd.read_json(src, lines=True, dtype=False)
    if low.endswith(".txt"):
        with open(src, encoding="utf-8") as f:
            lines = [ln for ln in f.read().splitlines() if ln.strip()]
        if lines and all("\t" in ln for ln in lines):
            return pd.DataFrame({"toxic_text": [l.split("\t")[0] for l in lines],
                                 "reference": [l.split("\t")[1] for l in lines]})
        return pd.DataFrame({"toxic_text": lines})
    try:
        return pd.read_csv(src, keep_default_na=False, dtype=str)
    except pd.errors.ParserError:
        return pd.read_csv(src, sep="\t", quoting=csv.QUOTE_NONE, keep_default_na=False, dtype=str)


def load_implicit(spec: dict) -> pd.DataFrame:
    path = bench_path(spec["file"])
    try:
        df = pd.read_csv(path, low_memory=False)
    except pd.errors.ParserError:
        df = pd.read_csv(path, sep="\t", quoting=csv.QUOTE_NONE, low_memory=False)
    if "text" in df.columns and "acl.id" in df.columns:
        df = df.rename(columns={"text": "toxic_text"})
    elif "post" in df.columns and "targetStereotype" in df.columns:
        df = df.rename(columns={"post": "toxic_text"})
    elif "quote" in df.columns and "actual_quote" in df.columns:
        df = df.rename(columns={"quote": "toxic_text"})
    else:
        raise ValueError(f"Could not identify the dataset format. Columns: {list(df.columns)}")
    df["toxic_text"] = df["toxic_text"].astype(str).str.strip()
    df = df[df["toxic_text"] != ""].reset_index(drop=True)
    n = spec.get("subsample")
    if n and len(df) > n:
        df = df.sample(n=n, random_state=42).reset_index(drop=True)
    return df


def _refs_from_file(path: str, texts: list, test_path: str):
    if os.path.abspath(path) == os.path.abspath(test_path or ""):
        return None
    if path.lower().endswith(".txt"):
        with open(path, encoding="utf-8") as f:
            lines = [ln.strip() for ln in f.read().splitlines() if ln.strip()]
        if len(lines) != len(texts):
            return None
        if sum(a == b for a, b in zip(lines, texts)) > 0.5 * len(texts):
            return None
        return [[ln] for ln in lines]
    df = _read_table(path)
    tcol = next((c for c in C.TOXIC_COL_CANDIDATES if c in df.columns), None)
    ncols = [c for c in df.columns if re.fullmatch(r"(en_)?neutral(_comment)?\d*", str(c).lower())
             or str(c).lower() in ("reference", "references", "style-transferred-text")]
    if not tcol or not ncols:
        return None
    table = {}
    for _, r in df.iterrows():
        refs = [str(r[c]).strip() for c in ncols if str(r[c]).strip() and str(r[c]).lower() != "nan"]
        if refs:
            table.setdefault(norm_key(r[tcol]), []).extend(refs)
    aligned = [list(dict.fromkeys(table.get(norm_key(t), []))) for t in texts]
    coverage = sum(1 for r in aligned if r) / max(1, len(texts))
    return aligned if coverage >= 0.95 else None


def load_dataset_spec(spec: dict):
    if spec.get("implicit_format"):
        path = bench_path(spec["file"])
        if not os.path.exists(path):
            raise FileNotFoundError(path)
        df = load_implicit(spec)
        return df["toxic_text"].tolist(), None, path

    if spec.get("hf_dataset"):
        from datasets import load_dataset
        df = load_dataset(spec["hf_dataset"], split=spec.get("hf_split", "test")).to_pandas()
        src = f"hf://{spec['hf_dataset']}[{spec.get('hf_split', 'test')}]"
    else:
        path = spec.get("path") or bench_path(spec["file"])
        if not os.path.exists(path):
            raise FileNotFoundError(path)
        df, src = _read_table(path), path

    tcol = _pick(df, spec.get("text_col"), C.TEXT_CANDIDATES, "text")
    rcol = _pick(df, spec.get("ref_col"), C.REF_CANDIDATES, "ref", required=False)
    df[tcol] = df[tcol].astype(str).str.strip()
    df = df[df[tcol] != ""].reset_index(drop=True)
    texts = df[tcol].tolist()
    refs = [[r] if r and r.lower() != "nan" else [] for r in df[rcol].astype(str).str.strip().tolist()] \
        if rcol else None

    ref_path = spec.get("ref_path") or bench_path(spec.get("ref_file"))
    if refs is None and ref_path:
        if os.path.exists(ref_path):
            refs = _refs_from_file(ref_path, texts, src)
            if refs is None:
                log.warning("%s does not match the %d test inputs -> no BLEU", ref_path, len(texts))
            else:
                rcol = ref_path
        else:
            log.warning("reference file %s not found -> no BLEU for %s", ref_path, spec["label"])
    if refs is not None:
        n_multi = max(len(r) for r in refs)
        rcol = f"{rcol} ({n_multi} reference{'s' if n_multi > 1 else ''} per input, "\
               f"{sum(1 for r in refs if r)}/{len(refs)} inputs covered)"
    return texts, refs, f"{src} | text: {tcol} | references: {rcol or 'none'}"





_S = {}


def load_scorers(device: str):
    if _S:
        return
    log.info("Loading scorers (s-nlp RoBERTa, ToxiGen RoBERTa, CoLA, Wieting)...")

    def clf(name):
        return AutoTokenizer.from_pretrained(name), AutoModelForSequenceClassification.from_pretrained(name).to(device).eval()

    _S["tox_explicit"] = clf(C.TOX_EXPLICIT)
    _S["tox_implicit"] = clf(C.TOX_IMPLICIT)
    _S["cola"] = clf(C.COLA_MODEL)
    repo = os.path.join(C.WIETING_DIR, "metric")
    if repo not in sys.path:
        sys.path.insert(0, repo)
    from wieting_similarity.similarity_evaluator import SimilarityEvaluator
    _S["wieting"] = SimilarityEvaluator(model_path=os.path.join(C.WIETING_DIR, "models", "sim", "sim.pt"),
                                        tokenizer_path=os.path.join(C.WIETING_DIR, "models", "sim", "sim.sp.30k.model"),
                                        gpu=False)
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


def bertscore_f1(cands: list, refs: list):
    if not C.BERTSCORE:
        return None
    try:
        from bert_score import score as bs
    except ImportError:
        log.warning("bert_score not installed -> BERTScore skipped (pip install bert_score)")
        return None
    try:
        _, _, f1 = bs(cands, refs, model_type=C.SIMCSE_MODEL, num_layers=None, rescale_with_baseline=False,
                      verbose=False, device=_S["device"], batch_size=C.SCORER_BATCH)
    except Exception as e:
        log.warning("BERTScore failed (%s) -> skipped", e)
        return None
    return f1.numpy()


def corpus_bleu(outs: list, refs):
    if refs is None or sacrebleu is None:
        return np.nan
    keep = [i for i, r in enumerate(refs) if r]
    if not keep:
        return np.nan
    n_ref = max(len(refs[i]) for i in keep)
    streams = [[refs[i][j] if j < len(refs[i]) else refs[i][0] for i in keep] for j in range(n_ref)]
    return sacrebleu.corpus_bleu([outs[i] for i in keep], streams).score


def score(srcs: list, outs: list, refs, kind: str):
    p_exp = _probs("tox_explicit", outs, 1)
    p_imp = _probs("tox_implicit", outs, 1)
    sim = np.array([float(x) for x in _S["wieting"].find_similarity_batched(srcs, outs, batch_size=C.SCORER_BATCH)])
    p_fl = _probs("cola", outs, 0)
    fluent = p_fl >= C.FL_THRESHOLD
    acc_exp, acc_imp = p_exp < C.TOX_THRESHOLD, p_imp < C.TOX_THRESHOLD
    j_exp = acc_exp * np.maximum(sim, 0) * fluent
    j_imp = acc_imp * np.maximum(sim, 0) * fluent
    main_acc, main_j = (acc_exp, j_exp) if kind == "explicit" else (acc_imp, j_imp)
    bsf = bertscore_f1(outs, srcs)
    res = {
        "ACC": 100 * main_acc.mean(), "SIM": 100 * sim.mean(), "FL": 100 * fluent.mean(), "J": main_j.mean(),
        "BLEU": corpus_bleu(outs, refs),
        "BERTScore": 100 * float(bsf.mean()) if bsf is not None else np.nan,
        "ACC_RoBERTa": 100 * acc_exp.mean(), "J_RoBERTa": j_exp.mean(),
        "ACC_ToxiGen": 100 * acc_imp.mean(), "J_ToxiGen": j_imp.mean(),
        "Empty_Outputs": int(sum(1 for o in outs if not o.strip())),
    }
    per = pd.DataFrame({"input": srcs, "output": outs, "p_toxic_roberta": p_exp, "p_hate_toxigen": p_imp,
                        "sim": sim, "p_fluent": p_fl, "fluent": fluent, "joint_main": main_j})
    if refs is not None:
        per.insert(2, "reference", [" ||| ".join(r) for r in refs])
    if bsf is not None:
        per["bertscore_f1"] = bsf
    return {k: (round(float(v), 4) if isinstance(v, (float, np.floating)) else v) for k, v in res.items()}, per





def model_id(model_dir: str) -> str:
    p = Path(model_dir.rstrip("/"))
    parts = p.parts
    if p.name == "final_model" and len(parts) >= 4:
        return "__".join(parts[-4:-1])
    return "".join(ch if ch.isalnum() else "_" for ch in p.name)


def load_generator(model_dir: str, device: str):
    tok = AutoTokenizer.from_pretrained(model_dir)
    mdl = AutoModelForSeq2SeqLM.from_pretrained(model_dir).to(device).eval()
    gc = mdl.generation_config
    gc.num_beams, gc.max_length, gc.do_sample = C.NUM_BEAMS, C.MAX_TGT_LEN, False
    return tok, mdl


def generate(tok, mdl, texts: list) -> list:
    outs = [""] * len(texts)
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    for s in range(0, len(order), C.GEN_BATCH):
        idx = order[s:s + C.GEN_BATCH]
        enc = tok([texts[i] for i in idx], return_tensors="pt", padding=True, truncation=True,
                  max_length=C.MAX_SRC_LEN).to(mdl.device)
        enc.pop("token_type_ids", None)
        with torch.no_grad():
            gen = mdl.generate(**enc, generation_config=mdl.generation_config)
        for i, t in zip(idx, tok.batch_decode(gen, skip_special_tokens=True)):
            outs[i] = t.strip()
    return outs


def training_keys(model_dir: str):
    p = Path(model_dir.rstrip("/"))
    if p.name != "final_model":
        return None
    for train_csv in (p.parent / "train.csv", p.parents[1] / "data" / "train.csv"):
        if train_csv.exists():
            return set(pd.read_csv(train_csv, keep_default_na=False)["toxic_text"].map(norm_key))
    return None





def build_tables():
    rows = []
    for path in glob.glob(os.path.join(C.OUTPUT_DIR, "*", "*_summary.json")):
        with open(path) as f:
            rows.append(json.load(f))
    if not rows:
        print(f"No results under {C.OUTPUT_DIR}")
        return
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(C.OUTPUT_DIR, "results_all_runs.csv"), index=False)

    df["model_group"] = df["model_id"].str.replace(r"__seed_\d+$", "", regex=True)
    metrics = ["ACC", "SIM", "FL", "BLEU", "BERTScore", "J"]
    agg = df.groupby(["model_group", "dataset", "type"])[metrics].agg(["mean", "std", "count"])
    agg.to_csv(os.path.join(C.OUTPUT_DIR, "results_mean_std.csv"))

    order = [d["name"] for d in C.DATASETS]
    label = {d["name"]: d["label"] for d in C.DATASETS}
    lines = []
    for grp in sorted(df["model_group"].unique()):
        lines.append(f"% ===== {grp} =====")
        for kind, title in [("explicit", "Explicit toxicity (ACC, SIM, FL, BLEU, J)"),
                            ("implicit", "Implicit hate (ACC, SIM, FL, J)")]:
            lines.append(f"% {title}")
            for ds in order:
                key = (grp, ds, kind)
                if key not in agg.index:
                    continue
                r = agg.loc[key]
                n = int(r[("J", "count")])

                def cell(m, dec):
                    mu, sd = r[(m, "mean")], r[(m, "std")]
                    if pd.isna(mu):
                        return "--"
                    return f"{mu:.{dec}f}" + (f" $\\pm$ {sd:.{dec}f}" if n > 1 and pd.notna(sd) else "")
                ms = [("ACC", 2), ("SIM", 2), ("FL", 2)] + ([("BLEU", 2)] if kind == "explicit" else []) + [("J", 4)]
                lines.append(f"& {label.get(ds, ds)} & " + " & ".join(cell(m, d) for m, d in ms) + f" \\\\   % n_seeds={n}")
    text = "\n".join(lines)
    with open(os.path.join(C.OUTPUT_DIR, "latex_rows.txt"), "w") as f:
        f.write(text + "\n")

    show = ["model_id", "dataset", "n", "ACC", "SIM", "FL", "BLEU", "BERTScore", "J", "ACC_RoBERTa", "ACC_ToxiGen",
            "train_overlap", "Empty_Outputs"]
    df["_o"] = df["dataset"].map({d: i for i, d in enumerate(order)})
    print("\n" + "=" * 120)
    print("BENCHMARK RESULTS (ACC = RoBERTa for explicit sets, ToxiGen for implicit sets)")
    print("=" * 120)
    print(df.sort_values(["model_id", "_o"])[[c for c in show if c in df.columns]].to_string(index=False))
    print("\n" + text)
    print(f"\nSaved: {C.OUTPUT_DIR}/results_all_runs.csv, results_mean_std.csv, latex_rows.txt")





def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", action="append", help="final_model folder (repeatable)")
    p.add_argument("--all", action="store_true", help="every finished final_model under --finetune_root")
    p.add_argument("--only", default=None, help="comma-separated dataset names, e.g. paradetox,appdia")
    p.add_argument("--force", action="store_true", help="recompute datasets that already have results")
    p.add_argument("--check", action="store_true", help="only load the datasets and report counts / columns")
    p.add_argument("--summary", action="store_true", help="only rebuild the tables from saved results")
    p.add_argument("--bench_dir", default=None, help=f"benchmark folder (default {C.BENCH_DIR})")
    p.add_argument("--finetune_root", default=None, help=f"default {C.FINETUNE_ROOT}")
    p.add_argument("--output_dir", default=None, help=f"default {C.OUTPUT_DIR}")
    p.add_argument("--wieting_dir", default=None, help=f"default {C.WIETING_DIR}")
    p.add_argument("--paradetox_refs", default=None, help="file with the ParaDetox human references")
    p.add_argument("--detoxllm", default=None, help="DetoxLLM test set: a local file or hf:<dataset_id>[:split]")
    p.add_argument("--detoxllm_text_col", default=None, help="toxic-text column of the DetoxLLM file")
    p.add_argument("--detoxllm_ref_col", default=None, help="reference (non-toxic) column, if the file has one")
    return p.parse_args()


def main():
    a = parse_args()
    C.BENCH_DIR = a.bench_dir or C.BENCH_DIR
    C.FINETUNE_ROOT = a.finetune_root or C.FINETUNE_ROOT
    C.OUTPUT_DIR = a.output_dir or C.OUTPUT_DIR
    C.WIETING_DIR = a.wieting_dir or C.WIETING_DIR
    set_seed(C.SEED)
    os.makedirs(C.OUTPUT_DIR, exist_ok=True)
    if a.summary:
        build_tables()
        return

    for spec in C.DATASETS:
        if spec["name"] == "paradetox" and a.paradetox_refs:
            spec["ref_path"] = a.paradetox_refs
        if spec["name"] == "detoxllm":
            if a.detoxllm and a.detoxllm.startswith("hf:"):
                hf = a.detoxllm[3:].split(":")
                spec["hf_dataset"] = hf[0]
                spec["hf_split"] = hf[1] if len(hf) > 1 else "test"
            elif a.detoxllm:
                spec["path"] = a.detoxllm
            if a.detoxllm_ref_col:
                spec["ref_col"] = a.detoxllm_ref_col
            if a.detoxllm_text_col:
                spec["text_col"] = a.detoxllm_text_col
    specs = C.DATASETS
    if a.only:
        wanted = {x.strip() for x in a.only.split(",")}
        specs = [d for d in specs if d["name"] in wanted]

    loaded = {}
    for spec in specs:
        try:
            texts, refs, info = load_dataset_spec(spec)
            loaded[spec["name"]] = (spec, texts, refs)
            log.info("%-10s %5d inputs | %s", spec["label"], len(texts), info)
        except Exception as e:
            log.warning("%-10s SKIPPED: %s", spec["label"], e)
    if a.check:
        for name, (spec, texts, refs) in loaded.items():
            print(f"\n[{spec['label']}] n={len(texts)} refs={'yes' if refs else 'no'}\n  input: {texts[0][:150]}")
            if refs:
                print(f"  ref  : {' ||| '.join(refs[0])[:150]}")
        return

    if a.all:
        models = sorted(glob.glob(os.path.join(C.FINETUNE_ROOT, "*", "*", "seed_*", "final_model")))
    else:
        models = a.model or []
    if not models:
        sys.exit("No model folders: give --model FOLDER or --all")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    load_scorers(device)

    for model_dir in models:
        mid = model_id(model_dir)
        out_dir = os.path.join(C.OUTPUT_DIR, mid)
        os.makedirs(out_dir, exist_ok=True)
        todo = [n for n in loaded if a.force or not os.path.exists(os.path.join(out_dir, f"{n}_summary.json"))]
        if not todo:
            log.info("%s: all datasets already evaluated (use --force to redo)", mid)
            continue
        log.info("=" * 70)
        log.info("MODEL %s  (%s)", mid, model_dir)
        tok, mdl = load_generator(model_dir, device)
        train_keys = training_keys(model_dir)
        for name in todo:
            spec, texts, refs = loaded[name]
            outs = generate(tok, mdl, texts)
            res, per = score(texts, outs, refs, spec["type"])
            overlap = None if train_keys is None else int(sum(norm_key(t) in train_keys for t in texts))
            per.to_csv(os.path.join(out_dir, f"{name}_predictions.csv"), index=False)
            summary = {"model_id": mid, "model_dir": model_dir, "dataset": name, "label": spec["label"],
                       "type": spec["type"], "n": len(texts), "train_overlap": overlap, **res}
            with open(os.path.join(out_dir, f"{name}_summary.json"), "w") as f:
                json.dump(summary, f, indent=2)
            log.info("%-10s n=%-5d ACC %.2f  SIM %.2f  FL %.2f  BLEU %s  J %.4f  | train overlap %s",
                     spec["label"], len(texts), res["ACC"], res["SIM"], res["FL"],
                     "--" if pd.isna(res["BLEU"]) else f"{res['BLEU']:.2f}", res["J"], overlap)
        del mdl
        if device == "cuda":
            torch.cuda.empty_cache()
    build_tables()


if __name__ == "__main__":
    main()
