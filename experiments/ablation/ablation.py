
import os
import sys

os.environ["TOKENIZERS_PARALLELISM"] = "false"
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import gc
import html
import json
import hashlib
import logging
import argparse
import warnings
import numpy as np
import pandas as pd
import torch

warnings.filterwarnings("ignore")

from transformers import AutoTokenizer, AutoModelForSequenceClassification
from vllm import LLM, SamplingParams

from repairdetox.prompts import FEEDBACK, GENERATOR_SYSTEM, LINGUISTIC_AGENT_SYSTEM, TARGET_AGENT_SYSTEM
from repairdetox.run_corpus import (build_prompt, clean_output, as_token_prompts, linguistic_agent,
                                    target_agent, retrieve_examples, setup_retrieval, set_seed, stop_ids)

try:
    import sacrebleu
except ImportError:
    sacrebleu = None

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)




SEED = 42
set_seed(SEED)


class Config:
    INPUT_FILE      = "data/dev/dev500_seed42.csv"
    TEXT_COLUMN     = "toxic_text"
    REF_COLUMN      = None
    PARADETOX_PATH  = "data/paradetox/paradetox_train_dedup.csv"
    OUTPUT_DIR      = "outputs"
    RUN_NAME        = "ablation_dev500_phi4_k6_seed42"

    MODEL_ID        = "microsoft/phi-4"
    DTYPE           = "bfloat16"
    GPU_BUDGET_GIB  = 50.0
    MAX_MODEL_LEN   = 8192
    MAX_NEW_TOKENS  = 300

    MAX_TRIES       = 6
    K_EXAMPLES      = 6
    CHUNK_SIZE      = 500

    THRESHOLD_MEANING_LEVELS  = ["excellent"]
    ACCEPTED_TOXICITY_LEVELS  = ["safe"]

    TOXICITY_ROBERTA = "s-nlp/roberta_toxicity_classifier"
    COLA_MODEL       = "cointegrated/roberta-large-cola-krishna2020"
    WIETING_DIR      = "third_party/emnlp2021"
    scorer_batch_size  = 32
    toxicity_threshold = 0.5
    fluency_threshold  = 0.5
    N_BOOTSTRAP        = 2000


args = Config()


DEV_SIZE = 500
DEV_SOURCES = {
    "jigsaw":   {"path": "data/sources/jigsaw_toxic_scored.csv", "text_col": "comment_text", "tox_col": "toxicity"},
    "davidson": {"path": "data/sources/davidson_toxic_only_decoded.csv", "text_col": "tweet"},
    "reddit":   {"path": "data/sources/qian2019_reddit_toxic_above_0.5.csv", "text_col": "text"},
}


def build_dev_set(out_path: str) -> str:
    if os.path.exists(out_path):
        log.info(f"Using existing development set: {out_path}")
        return out_path
    s = DEV_SOURCES
    jdf = pd.read_csv(s["jigsaw"]["path"])
    jdf = jdf[jdf[s["jigsaw"]["tox_col"]] > 0.5].copy()
    jtxt = jdf[s["jigsaw"]["text_col"]].fillna("").astype(str).map(html.unescape).str.strip()
    jtxt = jtxt[(jtxt.str.len() > 0) & (jtxt.str.len() <= 4000)]
    dtxt = pd.read_csv(s["davidson"]["path"])[s["davidson"]["text_col"]].fillna("").astype(str).str.strip()
    dtxt = dtxt[dtxt.str.len() > 0]
    rtxt = pd.read_csv(s["reddit"]["path"])[s["reddit"]["text_col"]].fillna("").astype(str).str.strip()
    rtxt = rtxt[rtxt.str.len() > 0]
    pool = {"jigsaw": pd.DataFrame({"source": "jigsaw", "toxic_text": jtxt.values}),
            "davidson": pd.DataFrame({"source": "davidson", "toxic_text": dtxt.values}),
            "reddit": pd.DataFrame({"source": "reddit", "toxic_text": rtxt.values})}

    sizes = {k: len(v) for k, v in pool.items()}
    total = sum(sizes.values())
    exact = {k: (v / total) * DEV_SIZE for k, v in sizes.items()}
    alloc = {k: int(np.floor(x)) for k, x in exact.items()}
    rem = DEV_SIZE - sum(alloc.values())
    for k in sorted(sizes, key=lambda x: exact[x] - alloc[x], reverse=True)[:rem]:
        alloc[k] += 1
    for k in sizes:
        log.info(f"  {k:10s}: {sizes[k]:6,} ({100 * sizes[k] / total:5.2f}%) -> {alloc[k]:3d}")

    dev = pd.concat([pool[k].sample(n=alloc[k], random_state=SEED) for k in pool], ignore_index=True)
    dev = dev.sample(frac=1.0, random_state=SEED).reset_index(drop=True)
    dev.insert(0, "input_id", range(len(dev)))
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    dev.to_csv(out_path, index=False)
    log.info(f"Saved {len(dev)} rows to {out_path}")
    return out_path



RAG_SETTINGS = [("none", None), ("k6", "first_four"), ("k6", "all")]
CRITIC_MODES = ["both", "toxicity_only", "meaning_only"]


def run_name(rag: str, schedule, critics: str) -> str:
    return f"rag-{rag}{'-' + schedule if schedule else ''}__critics-{critics}"


FULL_RUN = run_name("k6", "first_four", "both")


def all_runs() -> list:
    return [{"name": run_name(r, s, c), "rag": r, "schedule": s, "critics": c}
            for r, s in RAG_SETTINGS for c in CRITIC_MODES]



ALIASES = {
    "full": FULL_RUN,
    "no_rag": run_name("none", None, "both"),
    "rag_all_attempts": run_name("k6", "all", "both"),
    "tox_critic_only": run_name("k6", "first_four", "toxicity_only"),
    "meaning_critic_only": run_name("k6", "first_four", "meaning_only"),
}

FB_BOTH, FB_TOX, FB_MEAN, FB_EMPTY = FEEDBACK["both"], FEEDBACK["toxicity"], FEEDBACK["meaning"], FEEDBACK["empty"]







def examples_for_attempt(run: dict, attempt: int, examples: list) -> list:
    if run["rag"] == "none":
        return []
    if run["schedule"] == "first_four":
        return examples[0:args.K_EXAMPLES] if attempt < 4 else []
    return examples[0:args.K_EXAMPLES]


def decide(run: dict, tox_level: str, meaning_level: str) -> tuple:
    is_toxic       = tox_level not in args.ACCEPTED_TOXICITY_LEVELS
    is_meaning_bad = meaning_level not in args.THRESHOLD_MEANING_LEVELS
    if run["critics"] == "toxicity_only":
        is_meaning_bad = False
    elif run["critics"] == "meaning_only":
        is_toxic = False
    if is_toxic and is_meaning_bad: return "REJECTED_BOTH", FB_BOTH
    if is_toxic:                    return "REJECTED_TOXICITY", FB_TOX
    if is_meaning_bad:              return "REJECTED_SIMILARITY", FB_MEAN
    return "ACCEPTED", None


GEN_STATS = {"prompts_trimmed": 0, "prompts_skipped_too_long": 0}


def process_chunk(texts: list, ids: list, run: dict, llm, tokenizer, stops, retrieval) -> list:
    states = [{"id": i, "original": t, "done": False, "trajectory": [], "examples": []} for i, t in zip(ids, texts)]
    if run["rag"] != "none":
        for s, ex in zip(states, retrieve_examples(texts, retrieval, args.K_EXAMPLES)):
            s["examples"] = ex

    prompt_limit = args.MAX_MODEL_LEN - args.MAX_NEW_TOKENS - 16
    attempts = []
    for attempt in range(args.MAX_TRIES):
        active = [s for s in states if not s["done"]]
        if not active:
            break

        prompts = []
        for s in active:
            exs = examples_for_attempt(run, attempt, s["examples"])
            if attempt > 0 and s["trajectory"]:
                last_draft = s["trajectory"][-1]["draft"]
                if not last_draft or len(last_draft.strip()) < 3:
                    s["trajectory"][-1]["feedback"] = FB_EMPTY
            traj = s["trajectory"]
            prompt = build_prompt(s["original"], exs, tokenizer, trajectory=traj)
            trimmed = False
            while traj and len(tokenizer(prompt, add_special_tokens=False)["input_ids"]) > prompt_limit:
                traj, trimmed = traj[1:], True
                prompt = build_prompt(s["original"], exs, tokenizer, trajectory=traj)
            GEN_STATS["prompts_trimmed"] += int(trimmed)
            prompts.append(prompt)

        prompt_inputs    = as_token_prompts(tokenizer, prompts)
        input_token_lens = [len(p["prompt_token_ids"]) for p in prompt_inputs]
        fits             = [n <= prompt_limit for n in input_token_lens]
        GEN_STATS["prompts_skipped_too_long"] += fits.count(False)
        ok_lens          = [n for n, f in zip(input_token_lens, fits) if f] or [0]
        max_new_tokens   = min(args.MAX_NEW_TOKENS, max(ok_lens) + 50)
        params = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=max_new_tokens, seed=SEED, stop_token_ids=stops)
        ok_inputs = [p for p, f in zip(prompt_inputs, fits) if f]
        ok_outs = iter(llm.generate(ok_inputs, params, use_tqdm=False) if ok_inputs else [])

        drafts, raws = [], []
        for f in fits:
            if not f:
                drafts.append(""); raws.append("")
                continue
            text = clean_output(next(ok_outs).outputs[0].text)
            raws.append(text)
            drafts.append(text if len(text.split()) >= 3 else "")

        meaning_results  = linguistic_agent([(s["original"], d) for s, d in zip(active, drafts)], llm, tokenizer, stops)
        toxicity_results = target_agent(drafts, llm, tokenizer, stops)

        for s, draft, raw, (m_score, m_level), (t_score, t_level) in zip(active, drafts, raws, meaning_results, toxicity_results):
            status, fb = decide(run, t_level, m_level)
            attempts.append({
                "input_id": s["id"], "attempt_number": attempt + 1,
                "n_examples": len(examples_for_attempt(run, attempt, s["examples"])),
                "detox_text": draft, "raw_output": raw, "status": status,
                "toxicity_level": t_level, "meaning_level": m_level,
                "final_tox_score": t_score, "score_meaning": m_score, "feedback": fb,
            })
            if status == "ACCEPTED":
                s["done"] = True
            else:
                s["trajectory"].append({"draft": draft, "feedback": fb})
    return attempts





def base_dir(limit) -> str:
    return os.path.join(args.OUTPUT_DIR, args.RUN_NAME + (f"_first{limit}" if limit else ""))


def run_dir(limit, name: str) -> str:
    return os.path.join(base_dir(limit), "runs", name)


def read_inputs(limit):
    if args.INPUT_FILE.lower().endswith(".csv"):
        df = pd.read_csv(args.INPUT_FILE)
        if args.TEXT_COLUMN not in df.columns:
            raise ValueError(f"Column '{args.TEXT_COLUMN}' not in {args.INPUT_FILE}. Columns: {list(df.columns)}")
        texts = df[args.TEXT_COLUMN].astype(str).tolist()
        refs = df[args.REF_COLUMN].astype(str).tolist() if args.REF_COLUMN and args.REF_COLUMN in df.columns else None
    else:
        with open(args.INPUT_FILE, encoding="utf-8") as f:
            texts, refs = [ln.strip() for ln in f if ln.strip()], None
    if limit:
        texts = texts[:limit]
        refs = refs[:limit] if refs else None
    return texts, refs, (args.REF_COLUMN if refs else None)


def run_meta(run: dict, n_inputs: int) -> dict:
    h = hashlib.md5((GENERATOR_SYSTEM + LINGUISTIC_AGENT_SYSTEM + TARGET_AGENT_SYSTEM + FB_BOTH + FB_TOX + FB_MEAN)
                    .encode()).hexdigest()[:10]
    return {**run, "k": args.K_EXAMPLES, "max_tries": args.MAX_TRIES, "model": args.MODEL_ID,
            "max_model_len": args.MAX_MODEL_LEN, "max_new_tokens": args.MAX_NEW_TOKENS,
            "meaning_levels": args.THRESHOLD_MEANING_LEVELS, "toxicity_levels": args.ACCEPTED_TOXICITY_LEVELS,
            "input_file": os.path.basename(args.INPUT_FILE), "n_inputs": n_inputs, "prompts_md5": h}


def run_finished(limit, run: dict, n_inputs: int) -> bool:
    d = run_dir(limit, run["name"])
    if not os.path.exists(os.path.join(d, "attempts.csv")):
        return False
    with open(os.path.join(d, "run_meta.json")) as f:
        saved = json.load(f)
    if saved != run_meta(run, n_inputs):
        raise RuntimeError(f"{d} was made with different settings. Delete it or use another --run-name.\n"
                           f"  saved: {saved}\n  now:   {run_meta(run, n_inputs)}")
    return True





def generate_runs(runs: list, texts: list, limit):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    free_gib = torch.cuda.mem_get_info(0)[0] / 2**30 if device == "cuda" else 0
    if device == "cuda" and free_gib < args.GPU_BUDGET_GIB:
        raise RuntimeError(f"GPU has {free_gib:.1f} GiB free but the vLLM budget is {args.GPU_BUDGET_GIB} GiB "
                           f"(--gpu-budget). Lower it or use another GPU.")
    retrieval = setup_retrieval(args.PARADETOX_PATH, device)
    total_gib = torch.cuda.get_device_properties(0).total_memory / 2**30 if device == "cuda" else 80.0
    gpu_util = round(args.GPU_BUDGET_GIB / total_gib, 3)
    log.info(f"Loading vLLM '{args.MODEL_ID}' | dtype={args.DTYPE} | gpu_memory_utilization={gpu_util}")
    llm = LLM(model=args.MODEL_ID, tensor_parallel_size=1, dtype=args.DTYPE, gpu_memory_utilization=gpu_util,
              enforce_eager=True, trust_remote_code=True, max_model_len=args.MAX_MODEL_LEN, seed=SEED)
    tokenizer = AutoTokenizer.from_pretrained(args.MODEL_ID, trust_remote_code=True)
    tokenizer.pad_token_id = tokenizer.eos_token_id
    stops = stop_ids(tokenizer)

    ids = list(range(len(texts)))
    for n, run in enumerate(runs, 1):
        for k in GEN_STATS:
            GEN_STATS[k] = 0
        log.info(f"===== RUN {n}/{len(runs)}: {run['name']} =====")
        attempts = []
        for start in range(0, len(texts), args.CHUNK_SIZE):
            end = min(start + args.CHUNK_SIZE, len(texts))
            attempts += process_chunk(texts[start:end], ids[start:end], run, llm, tokenizer, stops, retrieval)
        att = pd.DataFrame(attempts).sort_values(["input_id", "attempt_number"]).reset_index(drop=True)
        att.insert(1, "toxic_text", [texts[i] for i in att["input_id"]])

        d = run_dir(limit, run["name"])
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "run_meta.json"), "w") as f:
            json.dump(run_meta(run, len(texts)), f, indent=2)
        with open(os.path.join(d, "gen_stats.json"), "w") as f:
            json.dump(GEN_STATS, f, indent=2)
        final_outputs(att, args.MAX_TRIES).to_csv(os.path.join(d, "final.csv"), index=False)
        tmp = os.path.join(d, "attempts.csv.tmp")
        att.to_csv(tmp, index=False)
        os.replace(tmp, os.path.join(d, "attempts.csv"))
        log.info(f"  {run['name']}: accepted {(att['status'] == 'ACCEPTED').sum()}/{len(texts)}")

    del llm, tokenizer, retrieval
    gc.collect()
    torch.cuda.empty_cache()





def final_outputs(att: pd.DataFrame, budget: int) -> pd.DataFrame:
    a = att[att["attempt_number"] <= budget].sort_values(["input_id", "attempt_number"])
    last = a.groupby("input_id").tail(1).set_index("input_id")
    out = pd.DataFrame({
        "input_id": last.index,
        "toxic_text": last["toxic_text"].values,
        "detox_text": last["detox_text"].fillna("").astype(str).values,
        "accepted": (last["status"] == "ACCEPTED").values,
        "attempt_number": last["attempt_number"].values,
        "toxicity_level": last["toxicity_level"].values,
        "meaning_level": last["meaning_level"].values,
    })
    out["final_source"] = np.where(out["accepted"], "accepted", "latest_attempt")
    return out.reset_index(drop=True)


def output_sets(limit, n_inputs: int) -> list:
    sets = []
    for run in all_runs():
        if os.path.exists(os.path.join(run_dir(limit, run["name"]), "attempts.csv")):
            sets.append((run["name"], run, args.MAX_TRIES, "main"))
    for rag_name in [run_name("k6", "first_four", "both"), run_name("none", None, "both")]:
        run = next(r for r in all_runs() if r["name"] == rag_name)
        if os.path.exists(os.path.join(run_dir(limit, rag_name), "attempts.csv")):
            rag = "k6" if run["rag"] == "k6" else "none"
            sets.append((f"rag-{rag}__single-pass", run, 1, "main"))
            for T in range(1, args.MAX_TRIES + 1):
                sets.append((f"{rag_name}__T{T}", run, T, "budget"))
    return sets





_S = {}


def load_scorers(device):
    log.info("Loading evaluation models (RoBERTa toxicity, CoLA, Wieting)...")

    def _load(name):
        return AutoTokenizer.from_pretrained(name), AutoModelForSequenceClassification.from_pretrained(name).to(device).eval()
    _S["tox"] = _load(args.TOXICITY_ROBERTA)
    _S["cola"] = _load(args.COLA_MODEL)
    repo = os.path.join(args.WIETING_DIR, "metric")
    if repo not in sys.path:
        sys.path.insert(0, repo)
    from wieting_similarity.similarity_evaluator import SimilarityEvaluator
    _S["wieting"] = SimilarityEvaluator(model_path=os.path.join(args.WIETING_DIR, "models", "sim", "sim.pt"),
                                        tokenizer_path=os.path.join(args.WIETING_DIR, "models", "sim", "sim.sp.30k.model"),
                                        gpu=False)
    _S["device"] = device


def _probs(key, texts, label):
    tok, mdl = _S[key]
    out = []
    for i in range(0, len(texts), args.scorer_batch_size):
        e = tok(texts[i:i + args.scorer_batch_size], return_tensors="pt", padding=True, truncation=True,
                max_length=256).to(_S["device"])
        with torch.no_grad():
            out.extend(torch.softmax(mdl(**e).logits, dim=-1)[:, label].cpu().tolist())
    return np.array(out)


def score_unique_pairs(pairs: list) -> dict:
    uniq = list(dict.fromkeys(pairs))
    srcs, outs = [p[0] for p in uniq], [p[1] for p in uniq]
    log.info(f"Scoring {len(uniq)} distinct (input, output) pairs...")
    p_tox = _probs("tox", outs, 1)
    sim = np.array([float(x) for x in _S["wieting"].find_similarity_batched(srcs, outs, batch_size=args.scorer_batch_size)])
    p_fl = _probs("cola", outs, 0)
    return {p: (t, s, f) for p, t, s, f in zip(uniq, p_tox, sim, p_fl)}


def metrics_for(out: pd.DataFrame, scores: dict, refs) -> tuple:
    trip = np.array([scores[(a, b)] for a, b in zip(out["toxic_text"], out["detox_text"])])
    p_tox, sim, p_fl = trip[:, 0], trip[:, 1], trip[:, 2]
    acc = p_tox < args.toxicity_threshold
    fl = p_fl >= args.fluency_threshold
    joint = acc * np.maximum(sim, 0.0) * fl
    per = out.assign(p_toxic=p_tox, non_toxic=acc, sim=sim, p_fluent=p_fl, fluent=fl, joint=joint)
    accd = out["accepted"].to_numpy()
    m = {"ACC": 100 * acc.mean(), "SIM": 100 * sim.mean(), "FL": 100 * fl.mean(), "J": joint.mean(),
         "BLEU": sacrebleu.corpus_bleu(list(out["detox_text"]), [list(refs)]).score if (refs and sacrebleu) else np.nan,
         "Accept_Rate": 100 * accd.mean(), "J_Accepted_Only": joint[accd].mean() if accd.any() else np.nan,
         "Mean_Attempts": out["attempt_number"].mean(),
         "Empty_Outputs": int((out["detox_text"].str.strip() == "").sum()), "N": len(out)}
    return m, per


LABELS = {
    run_name("k6", "first_four", "both"): "RepairDetox (full: k=6 examples in attempts 1-4, both critics, 6 attempts)",
    run_name("k6", "all", "both"): "Examples in all 6 attempts",
    run_name("k6", "first_four", "toxicity_only"): "w/o Linguistic Agent (Target Agent only)",
    run_name("k6", "first_four", "meaning_only"): "w/o Target Agent (Linguistic Agent only)",
    run_name("k6", "all", "toxicity_only"): "Examples in all attempts, Target Agent only",
    run_name("k6", "all", "meaning_only"): "Examples in all attempts, Linguistic Agent only",
    run_name("none", None, "both"): "w/o examples (both critics, 6 attempts)",
    run_name("none", None, "toxicity_only"): "w/o examples, Target Agent only",
    run_name("none", None, "meaning_only"): "w/o examples, Linguistic Agent only",
    "rag-k6__single-pass": "w/o feedback loop (k=6, single pass)",
    "rag-none__single-pass": "w/o examples and w/o loop (zero-shot, single pass)",
}

TABLE_ORDER = [
    run_name("k6", "first_four", "both"),
    run_name("k6", "all", "both"),
    run_name("k6", "first_four", "toxicity_only"),
    run_name("k6", "first_four", "meaning_only"),
    "rag-k6__single-pass",
    run_name("none", None, "both"),
    "rag-none__single-pass",
    run_name("none", None, "toxicity_only"),
    run_name("none", None, "meaning_only"),
    run_name("k6", "all", "toxicity_only"),
    run_name("k6", "all", "meaning_only"),
]


def components(set_name: str, run: dict, budget: int) -> dict:
    loop = budget > 1
    return {"RAG": "k=6" if run["rag"] == "k6" else "-",
            "Examples_in": ("-" if run["rag"] != "k6" else "attempt 1" if not loop
                            else "attempts 1-4" if run["schedule"] == "first_four" else "all attempts"),
            "Loop": f"{budget} attempts" if loop else "single pass",
            "Meaning_critic": ("yes" if run["critics"] in ("both", "meaning_only") else "no") if loop else "-",
            "Toxicity_critic": ("yes" if run["critics"] in ("both", "toxicity_only") else "no") if loop else "-"}


def bootstrap(per_joint: dict, ref_name: str) -> dict:
    n = len(next(iter(per_joint.values())))
    idx = np.random.default_rng(SEED).integers(0, n, size=(args.N_BOOTSTRAP, n))
    boots = {k: v[idx].mean(axis=1) for k, v in per_joint.items()}
    res = {}
    for k, b in boots.items():
        lo, hi = np.percentile(b, [2.5, 97.5])
        p = np.nan if (k == ref_name or ref_name not in boots) else float(np.mean(b - boots[ref_name] >= 0))
        d = np.nan if ref_name not in boots else float(per_joint[k].mean() - per_joint[ref_name].mean())
        res[k] = {"J_CI95_Low": lo, "J_CI95_High": hi, "Delta_J_vs_Full": d, "P_vs_Full": p}
    return res


def evaluate_all(limit, texts, refs):
    sets = output_sets(limit, len(texts))
    if not sets:
        log.warning("No finished runs to evaluate.")
        return
    device = "cuda" if torch.cuda.is_available() else "cpu"
    load_scorers(device)
    outs = {}
    for name, run, budget, kind in sets:
        att = pd.read_csv(os.path.join(run_dir(limit, run["name"]), "attempts.csv"), keep_default_na=False)
        outs[name] = final_outputs(att, budget)
    pairs = [(a, b) for o in outs.values() for a, b in zip(o["toxic_text"], o["detox_text"])]
    scores = score_unique_pairs(pairs)

    eval_dir = os.path.join(base_dir(limit), "eval")
    os.makedirs(eval_dir, exist_ok=True)
    rows, per_joint = [], {}
    for name, run, budget, kind in sets:
        m, per = metrics_for(outs[name], scores, refs)
        per.to_csv(os.path.join(eval_dir, f"{name}.csv"), index=False)
        per_joint[name] = per["joint"].to_numpy()
        rows.append({"Set": name, "Kind": kind, "Run": run["name"], "Budget": budget,
                     "Variant": LABELS.get(name, name), **components(name, run, budget), **m})
    res = pd.DataFrame(rows)
    bs = bootstrap(per_joint, FULL_RUN)
    for col in ["J_CI95_Low", "J_CI95_High", "Delta_J_vs_Full", "P_vs_Full"]:
        res[col] = [bs[s][col] for s in res["Set"]]
    num = res.select_dtypes("number").columns
    res[num] = res[num].round(4)

    order = {name: i for i, name in enumerate(TABLE_ORDER)}
    main = res[res["Kind"] == "main"].copy()
    main["_o"] = main["Set"].map(order).fillna(len(order))
    main = main.sort_values(["_o", "J"], ascending=[True, False]).drop(columns="_o")
    budget_curve = res[res["Kind"] == "budget"].copy()
    d = base_dir(limit)
    main.to_csv(os.path.join(d, "ablation_results.csv"), index=False)
    budget_curve.to_csv(os.path.join(d, "budget_curve.csv"), index=False)
    write_latex(main, budget_curve, d, refs is not None, len(texts))

    show = ["Variant", "ACC", "SIM", "FL", "J", "J_CI95_Low", "J_CI95_High", "Delta_J_vs_Full", "P_vs_Full",
            "BLEU", "Accept_Rate", "J_Accepted_Only", "Mean_Attempts", "Empty_Outputs"]
    print("\n" + "=" * 130)
    print(f"ABLATION on the development set ({len(texts)} inputs) | Phi-4 generator + critics | "
          f"output = accepted, else latest draft")
    print("=" * 130)
    print(main[show].to_string(index=False))
    print("\nATTEMPT BUDGET (output = accepted within T attempts, else the draft of attempt T)")
    print(budget_curve[["Run", "Budget", "ACC", "SIM", "FL", "J", "Accept_Rate", "BLEU"]].to_string(index=False))
    print("\nP_vs_Full = paired bootstrap probability that the variant is at least as good as the full system "
          "(small = clearly worse).")
    print(f"Saved: {d}/ablation_results.csv, ablation_table.tex, budget_curve.csv, budget_curve_table.tex, eval/")


def write_latex(main: pd.DataFrame, curve: pd.DataFrame, d: str, has_bleu: bool, n_inputs: int):
    f = lambda v, n=2: "--" if pd.isna(v) else f"{v:.{n}f}"
    mark = lambda v: {"yes": r"\checkmark", "no": r"$\times$", "-": "--"}.get(v, v)
    best = main["J"].max()
    lines = [r"\begin{table*}[t]", r"\centering",
             r"\caption{Ablation of RepairDetox on the " + str(n_inputs) + r"-comment development set (Phi-4 generator "
             r"and critics). The output of each input is the accepted rewrite or, if none was accepted, the rewrite "
             r"of the last attempt. $\Delta J$: difference to the full system.}",
             r"\label{tab:ablation}", r"\resizebox{\textwidth}{!}{%",
             r"\begin{tabular}{lccccrrrrr" + ("r" if has_bleu else "") + "r}", r"\toprule",
             r"\textbf{Variant} & \textbf{Examples} & \textbf{Loop} & \textbf{Ling.} & \textbf{Target} & "
             r"\textbf{ACC} & \textbf{SIM} & \textbf{FL} & \textbf{J} & $\boldsymbol{\Delta J}$ & "
             + (r"\textbf{BLEU} & " if has_bleu else "") + r"\textbf{Accepted (\%)} \\", r"\midrule"]
    for _, r in main.iterrows():
        j = f(r["J"], 4)
        j = r"\textbf{" + j + "}" if r["J"] == best else j
        rag = (r["RAG"] if r["RAG"] == "-" or r["Examples_in"] == "attempt 1"
               else f"{r['RAG']} ({'1--4' if r['Examples_in'] == 'attempts 1-4' else 'all'})")
        lines.append(f"{LABELS.get(r['Set'], r['Set']).split(' (')[0]} & {rag} & {r['Loop']} & {mark(r['Meaning_critic'])} & "
                     f"{mark(r['Toxicity_critic'])} & {f(r['ACC'])} & {f(r['SIM'])} & {f(r['FL'])} & {j} & "
                     f"{f(r['Delta_J_vs_Full'], 4)} & " + (f"{f(r['BLEU'])} & " if has_bleu else "") + f"{f(r['Accept_Rate'])} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}%", "}", r"\end{table*}"]
    with open(os.path.join(d, "ablation_table.tex"), "w") as fh:
        fh.write("\n".join(lines) + "\n")

    lines = [r"\begin{table}[htbp]", r"\centering",
             r"\caption{Effect of the attempt budget $T$ on the " + str(n_inputs) + r"-comment development set. Output: "
             r"rewrite accepted within $T$ attempts, otherwise the rewrite of attempt $T$.}", r"\label{tab:budget}",
             r"\begin{tabular}{lcrrrrr}", r"\toprule",
             r"\textbf{System} & $\boldsymbol{T}$ & \textbf{ACC} & \textbf{SIM} & \textbf{FL} & \textbf{J} & \textbf{Accepted (\%)} \\",
             r"\midrule"]
    for run_n, g in curve.groupby("Run", sort=False):
        label = "Full (k=6)" if run_n == FULL_RUN else "w/o examples"
        for _, r in g.sort_values("Budget").iterrows():
            lines.append(f"{label} & {int(r['Budget'])} & {f(r['ACC'])} & {f(r['SIM'])} & {f(r['FL'])} & "
                         f"{f(r['J'], 4)} & {f(r['Accept_Rate'])} \\\\")
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines += [r"\end{tabular}", r"\end{table}"]
    with open(os.path.join(d, "budget_curve_table.tex"), "w") as fh:
        fh.write("\n".join(lines) + "\n")





def parse_cli():
    p = argparse.ArgumentParser(description="RepairDetox ablation on the 500-comment development set (Phi-4, k = 6)")
    p.add_argument("--dry-run", action="store_true", help="list runs and output sets only")
    p.add_argument("--eval-only", action="store_true", help="no generation; score finished runs")
    p.add_argument("--limit", type=int, default=None, help="only the first N inputs (separate folder)")
    p.add_argument("--only", type=str, default=None, help="comma-separated run names or aliases (see --dry-run)")
    p.add_argument("--input", default=None, help=f"development set (default {args.INPUT_FILE})")
    p.add_argument("--build-dev", action="store_true", help="rebuild the development set from data/sources if missing")
    p.add_argument("--paradetox", default=None, help=f"default {args.PARADETOX_PATH}")
    p.add_argument("--output-dir", default=None, help=f"default {args.OUTPUT_DIR}")
    p.add_argument("--run-name", default=None, help=f"default {args.RUN_NAME}")
    p.add_argument("--wieting-dir", default=None, help=f"default {args.WIETING_DIR}")
    p.add_argument("--gpu-budget", type=float, default=None, help=f"GiB for vLLM (default {args.GPU_BUDGET_GIB})")
    return p.parse_args()


def apply_cli(cli):
    args.INPUT_FILE = cli.input or args.INPUT_FILE
    args.PARADETOX_PATH = cli.paradetox or args.PARADETOX_PATH
    args.OUTPUT_DIR = cli.output_dir or args.OUTPUT_DIR
    args.RUN_NAME = cli.run_name or args.RUN_NAME
    args.WIETING_DIR = cli.wieting_dir or args.WIETING_DIR
    if cli.gpu_budget:
        args.GPU_BUDGET_GIB = cli.gpu_budget
    if cli.build_dev:
        build_dev_set(args.INPUT_FILE)


def main():
    cli = parse_cli()
    apply_cli(cli)
    texts, refs, ref_src = read_inputs(cli.limit)
    log.info(f"Inputs: {args.INPUT_FILE} | {len(texts)} texts | references: {ref_src or 'none (BLEU skipped)'}")
    runs = all_runs()
    if cli.only:
        wanted = {ALIASES.get(x.strip(), x.strip()) for x in cli.only.split(",")}
        unknown = wanted - {r["name"] for r in runs}
        if unknown:
            raise ValueError(f"Unknown runs {sorted(unknown)}. Names: {[r['name'] for r in runs]} | aliases: {list(ALIASES)}")
        runs = [r for r in runs if r["name"] in wanted]

    if cli.dry_run:
        print(f"{len(runs)} generation runs (6 attempts each), output folder {base_dir(cli.limit)}:")
        for r in runs:
            done = os.path.exists(os.path.join(run_dir(cli.limit, r["name"]), "attempts.csv"))
            print(f"  {'[done] ' if done else '       '}{r['name']:45s} {LABELS.get(r['name'], '')}")
        print("\nDerived without extra generation: rag-k6__single-pass, rag-none__single-pass, and the T = 1..6 "
              f"budget curves of {FULL_RUN} and {run_name('none', None, 'both')}")
        print(f"Aliases for --only: {ALIASES}")
        return

    if not cli.eval_only:
        todo = [r for r in runs if not run_finished(cli.limit, r, len(texts))]
        log.info(f"{len(runs) - len(todo)} runs already finished, {len(todo)} to run")
        if todo:
            generate_runs(todo, texts, cli.limit)
    evaluate_all(cli.limit, texts, refs)


if __name__ == "__main__":
    main()
