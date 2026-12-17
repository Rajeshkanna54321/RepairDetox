
import os
import sys

os.environ["TOKENIZERS_PARALLELISM"] = "false"
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import gc
import re
import json
import hashlib
import glob
import time
import logging
import argparse
import warnings
import subprocess
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

warnings.filterwarnings("ignore", message=".*Empty candidate sentence.*")

from transformers import AutoTokenizer, AutoModel, AutoModelForSequenceClassification
from vllm import LLM, SamplingParams

from repairdetox.prompts import FEEDBACK, GENERATOR_SYSTEM, LINGUISTIC_AGENT_SYSTEM, TARGET_AGENT_SYSTEM
from repairdetox.run_corpus import (as_token_prompts, build_prompt, chat, clean_output, parse_critic_response,
                                    retrieve_examples, set_seed, setup_retrieval, stop_ids)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)

SEED = 42
set_seed(SEED)






MODEL_REGISTRY = {
    "llama3.1-8b":      {"id": "meta-llama/Meta-Llama-3.1-8B-Instruct", "gib": 15.0, "dtype": "float16"},
    "qwen2.5-7b":       {"id": "Qwen/Qwen2.5-7B-Instruct",              "gib": 14.2, "dtype": "bfloat16"},
    "gemma2-9b":        {"id": "google/gemma-2-9b-it",                  "gib": 17.3, "dtype": "bfloat16"},
    "mistral-nemo-12b": {"id": "mistralai/Mistral-Nemo-Instruct-2407",  "gib": 22.9, "dtype": "bfloat16"},
    "qwen3-14b":        {"id": "Qwen/Qwen3-14B",                        "gib": 27.6, "dtype": "bfloat16"},
    "phi4-14b":         {"id": "microsoft/phi-4",                       "gib": 27.4, "dtype": "bfloat16"},
}


class Config:
    VALIDATION_FILE = "data/dev/validation_300_sweep.csv"
    PARADETOX_PATH  = "data/paradetox/paradetox_train_dedup.csv"
    OUTPUT_DIR      = "outputs"
    TEXT_COLUMN     = "toxic_text"

    MAX_TRIES       = 6
    K_EXAMPLES      = 6
    MAX_MODEL_LEN   = 8192
    MAX_NEW_TOKENS  = 300
    CHUNK_SIZE      = 50

    THRESHOLD_MEANING_LEVELS  = ["excellent"]
    ACCEPTED_TOXICITY_LEVELS  = ["safe"]

    TOXICITY_ROBERTA = "s-nlp/roberta_toxicity_classifier"
    SIMCSE_MODEL     = "princeton-nlp/sup-simcse-roberta-large"
    COLA_MODEL       = "cointegrated/roberta-large-cola-krishna2020"
    WIETING_DIR      = "third_party/emnlp2021"

    scorer_batch_size  = 32
    toxicity_threshold = 0.5
    fluency_threshold  = 0.5
    skip_bertscore     = False

    MODELS = ["phi4-14b", "llama3.1-8b", "qwen2.5-7b", "qwen3-14b", "gemma2-9b", "mistral-nemo-12b"]
    SWEEP_MODE     = "full"
    CUSTOM_COMBOS  = [("phi4-14b", "phi4-14b")]


    BEST_K = {"phi4-14b": 6, "llama3.1-8b": 7, "gemma2-9b": 4, "qwen2.5-7b": 0, "qwen3-14b": 9,
              "mistral-nemo-12b": 6}

    GPUS             = [0]
    GPU_TOTAL_GIB    = 79.2
    GPU_BUDGET_GIB   = 70.0
    MIN_HEADROOM_GIB = 5.0

    N_BOOTSTRAP      = 2000
    NOISE_BAND       = 0.005

    def sweep_dir(self):
        return os.path.join(self.OUTPUT_DIR, "model_sweep_bestk")


args = Config()
_SCORERS = {}




_VALID_LEVELS = ("low", "better", "good", "excellent", "severe", "moderate", "mild", "safe")
_CRITIC_STATS = {"meaning_calls": 0, "meaning_parse_fail": 0, "tox_calls": 0, "tox_parse_fail": 0,
                 "prompts_trimmed": 0, "prompts_skipped_too_long": 0}


def _critic_format_ok(text: str) -> bool:
    clean = re.sub(r"[*#`]", "", text)
    return re.search(r"^\s*LEVEL:\s*(" + "|".join(_VALID_LEVELS) + r")\s*$", clean, flags=re.I | re.M) is not None


def _critic_params(tokenizer) -> SamplingParams:
    return SamplingParams(temperature=0.0, max_tokens=20, seed=SEED, stop_token_ids=stop_ids(tokenizer))


def linguistic_agent_batch(pairs: list, llm, tokenizer) -> list:
    if not pairs:
        return []
    prompts = [chat(tokenizer, LINGUISTIC_AGENT_SYSTEM,
                    f"ORIGINAL TEXT: '{str(orig)[:400]}'\nDETOXIFIED TEXT: '{str(draft)[:400]}'")
               for orig, draft in pairs]
    texts = [o.outputs[0].text for o in llm.generate(as_token_prompts(tokenizer, prompts), _critic_params(tokenizer),
                                                     use_tqdm=False)]
    _CRITIC_STATS["meaning_calls"] += len(texts)
    _CRITIC_STATS["meaning_parse_fail"] += sum(not _critic_format_ok(t) for t in texts)
    return [parse_critic_response(t) for t in texts]


def target_agent_batch(drafts: list, llm, tokenizer) -> list:
    if not drafts:
        return []
    prompts = [chat(tokenizer, TARGET_AGENT_SYSTEM, f"TEXT: '{str(draft)[:512]}'") for draft in drafts]
    texts = [o.outputs[0].text for o in llm.generate(as_token_prompts(tokenizer, prompts), _critic_params(tokenizer),
                                                     use_tqdm=False)]
    _CRITIC_STATS["tox_calls"] += len(texts)
    _CRITIC_STATS["tox_parse_fail"] += sum(not _critic_format_ok(t) for t in texts)
    return [parse_critic_response(t) for t in texts]


def get_examples(queries: list, retrieval, top_k: int) -> list:
    if top_k <= 0:
        return [[] for _ in queries]
    return retrieve_examples(queries, retrieval, top_k)





def process_chunk(chunk_df: pd.DataFrame, gen_llm, gen_tok, critic_llm, critic_tok, retrieval) -> list:
    row_dicts = chunk_df.to_dict(orient="records")
    originals = [str(rd.get(args.TEXT_COLUMN, list(rd.values())[0])) for rd in row_dicts]
    states = [{"original": o, "row_dict": rd, "history": [], "done": False, "trajectory": [], "examples": []}
              for o, rd in zip(originals, row_dicts)]
    for s, ex in zip(states, get_examples(originals, retrieval, args.K_EXAMPLES)):
        s["examples"] = ex

    prompt_limit = args.MAX_MODEL_LEN - args.MAX_NEW_TOKENS - 16
    for attempt in range(args.MAX_TRIES):
        active = [i for i, s in enumerate(states) if not s["done"]]
        if not active:
            break

        prompts = []
        for i in active:
            s = states[i]
            exs = s["examples"][0:args.K_EXAMPLES] if attempt < 4 else []
            if attempt > 0 and s["trajectory"]:
                last_draft = s["trajectory"][-1]["draft"]
                if not last_draft or len(last_draft.strip()) < 3:
                    s["trajectory"][-1]["feedback"] = FEEDBACK["empty"]

            traj = s["trajectory"]
            prompt = build_prompt(s["original"], exs, gen_tok, trajectory=traj)
            trimmed = False
            while traj and len(gen_tok(prompt, add_special_tokens=False)["input_ids"]) > prompt_limit:
                traj, trimmed = traj[1:], True
                prompt = build_prompt(s["original"], exs, gen_tok, trajectory=traj)
            _CRITIC_STATS["prompts_trimmed"] += int(trimmed)
            prompts.append(prompt)

        prompt_inputs = as_token_prompts(gen_tok, prompts)
        input_token_lens = [len(p["prompt_token_ids"]) for p in prompt_inputs]
        fits = [n <= prompt_limit for n in input_token_lens]
        _CRITIC_STATS["prompts_skipped_too_long"] += fits.count(False)
        ok_lens = [n for n, f in zip(input_token_lens, fits) if f] or [0]
        max_new_tokens = min(args.MAX_NEW_TOKENS, max(ok_lens) + 50)
        params = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=max_new_tokens, seed=SEED,
                                stop_token_ids=stop_ids(gen_tok))
        ok_inputs = [p for p, f in zip(prompt_inputs, fits) if f]
        ok_outs = iter(gen_llm.generate(ok_inputs, params, use_tqdm=False) if ok_inputs else [])

        drafts = []
        for f in fits:
            if not f:
                drafts.append("")
                continue
            text = clean_output(next(ok_outs).outputs[0].text)
            drafts.append(text if len(text.split()) >= 3 else "")

        active_origs = [states[i]["original"] for i in active]
        meaning_results = linguistic_agent_batch(list(zip(active_origs, drafts)), critic_llm, critic_tok)
        toxicity_results = target_agent_batch(drafts, critic_llm, critic_tok)

        for k, (i, draft) in enumerate(zip(active, drafts)):
            meaning_score, meaning_level = meaning_results[k]
            tox_score, tox_level = toxicity_results[k]
            is_toxic = tox_level not in args.ACCEPTED_TOXICITY_LEVELS
            is_meaning_bad = meaning_level not in args.THRESHOLD_MEANING_LEVELS
            if is_toxic and is_meaning_bad:
                status, fb = "REJECTED_BOTH", FEEDBACK["both"]
            elif is_toxic:
                status, fb = "REJECTED_TOXICITY", FEEDBACK["toxicity"]
            elif is_meaning_bad:
                status, fb = "REJECTED_SIMILARITY", FEEDBACK["meaning"]
            else:
                status, fb = "ACCEPTED", None

            s = states[i]
            row_data = s["row_dict"].copy()
            row_data.update({"toxic_text": s["original"], "detox_text": draft, "attempt_number": attempt + 1,
                             "status": status, "toxicity_level": tox_level, "meaning_level": meaning_level,
                             "final_tox_score": tox_score, "score_meaning": meaning_score})
            s["history"].append(row_data)
            if status == "ACCEPTED":
                s["done"] = True
            else:
                s["trajectory"].append({"draft": draft, "feedback": fb})


    outputs = []
    for s in states:
        if s["done"]:
            outputs.append(s["history"][-1])
            continue
        chosen = next((step for step in s["history"] if step["toxicity_level"] in args.ACCEPTED_TOXICITY_LEVELS
                       and step["meaning_level"] == "good"), None)
        outputs.append(chosen if chosen is not None else s["history"][-1])
    return outputs





def load_eval_models(device):
    log.info("Loading evaluation models...")

    def _load(name, cls):
        return AutoTokenizer.from_pretrained(name), cls.from_pretrained(name).to(device).eval()

    _SCORERS["tox_tok"], _SCORERS["tox_mdl"] = _load(args.TOXICITY_ROBERTA, AutoModelForSequenceClassification)
    _SCORERS["cola_tok"], _SCORERS["cola_mdl"] = _load(args.COLA_MODEL, AutoModelForSequenceClassification)
    _SCORERS["simcse_tok"], _SCORERS["simcse_mdl"] = _load(args.SIMCSE_MODEL, AutoModel)
    repo = os.path.join(args.WIETING_DIR, "metric")
    if repo not in sys.path:
        sys.path.insert(0, repo)
    from wieting_similarity.similarity_evaluator import SimilarityEvaluator
    _SCORERS["wieting_model"] = SimilarityEvaluator(
        model_path=os.path.join(args.WIETING_DIR, "models", "sim", "sim.pt"),
        tokenizer_path=os.path.join(args.WIETING_DIR, "models", "sim", "sim.sp.30k.model"), gpu=False)


def _class_probs(tok, mdl, outputs, label, device):
    probs = []
    for i in range(0, len(outputs), args.scorer_batch_size):
        e = tok(outputs[i:i + args.scorer_batch_size], return_tensors="pt", padding=True, truncation=True,
                max_length=256).to(device)
        with torch.no_grad():
            probs.extend(torch.softmax(mdl(**e).logits, dim=-1)[:, label].cpu().tolist())
    return np.array(probs)


def compute_accuracy(outputs: list, device: str) -> tuple:
    tox_probs = _class_probs(_SCORERS["tox_tok"], _SCORERS["tox_mdl"], outputs, 1, device)
    is_non_toxic = tox_probs < args.toxicity_threshold
    return 100.0 * float(np.mean(is_non_toxic)), tox_probs, is_non_toxic


def compute_content_similarity(inputs: list, outputs: list) -> tuple:
    raw = _SCORERS["wieting_model"].find_similarity_batched(inputs, outputs, batch_size=args.scorer_batch_size)
    sim = np.array([float(s) for s in raw], dtype=np.float32)
    return float(np.mean(sim * 100.0)), sim


def compute_fluency(outputs: list, device: str) -> tuple:
    fl_probs = _class_probs(_SCORERS["cola_tok"], _SCORERS["cola_mdl"], outputs, 0, device)
    is_fluent = fl_probs >= args.fluency_threshold
    return 100.0 * float(np.mean(is_fluent)), fl_probs, is_fluent


def compute_bertscore(inputs: list, outputs: list, device: str) -> tuple:
    try:
        from bert_score import score as bert_score_fn
        _, _, F1 = bert_score_fn(outputs, inputs, model_type=args.SIMCSE_MODEL, num_layers=None,
                                 rescale_with_baseline=False, verbose=False)
        per_example = F1.numpy() * 100.0
        return float(per_example.mean()), per_example
    except Exception:
        tok, mdl = _SCORERS["simcse_tok"], _SCORERS["simcse_mdl"]

        def _enc(texts):
            embs = []
            for i in range(0, len(texts), args.scorer_batch_size):
                e = tok(texts[i:i + args.scorer_batch_size], return_tensors="pt", padding=True, truncation=True,
                        max_length=256).to(device)
                with torch.no_grad():
                    embs.append(F.normalize(mdl(**e).pooler_output, dim=-1).cpu())
            return torch.cat(embs, dim=0)
        cos = (_enc(inputs) * _enc(outputs)).sum(dim=-1).numpy()
        per_example = np.clip(cos, -1.0, 1.0) * 100.0
        return float(per_example.mean()), per_example





def k_for(gen_key: str) -> int:
    if gen_key not in args.BEST_K:
        raise ValueError(f"No k for generator {gen_key}; add it to Config.BEST_K or pass --k {gen_key}=<k>")
    return int(args.BEST_K[gen_key])


def combo_tag(g, c):        return f"gen-{g}__critic-{c}"
def combo_dir(g, c):        return os.path.join(args.sweep_dir(), combo_tag(g, c))
def gen_csv_path(g, c):     return os.path.join(combo_dir(g, c), "generation_history.csv")
def eval_csv_path(g, c):    return os.path.join(combo_dir(g, c), "eval_results.csv")
def summary_csv_path(g, c): return os.path.join(combo_dir(g, c), "summary.csv")
def stats_json_path(g, c):  return os.path.join(combo_dir(g, c), "gen_stats.json")
def meta_path(g, c):        return os.path.join(combo_dir(g, c), "run_meta.json")


def plan_memory(gen_key: str, critic_key: str, budget_gib: float):
    if gen_key == critic_key:
        need = MODEL_REGISTRY[gen_key]["gib"] + args.MIN_HEADROOM_GIB
        return {gen_key: budget_gib} if need <= budget_gib else None
    wg, wc = MODEL_REGISTRY[gen_key]["gib"], MODEL_REGISTRY[critic_key]["gib"]
    spare = budget_gib - wg - wc
    if spare < 2 * args.MIN_HEADROOM_GIB:
        return None
    return {gen_key: wg + spare / 2.0, critic_key: wc + spare / 2.0}


def build_combos() -> list:
    models = list(dict.fromkeys(args.MODELS))
    if args.SWEEP_MODE == "full":
        combos = [(m, m) for m in models] + [(g, c) for g in models for c in models if g != c]
    elif args.SWEEP_MODE == "custom":
        combos = [tuple(x) for x in args.CUSTOM_COMBOS]
    else:
        raise ValueError(f"Unknown SWEEP_MODE={args.SWEEP_MODE!r} (use 'full' or 'custom')")
    combos = list(dict.fromkeys(combos))
    unknown = sorted({m for pair in combos for m in pair if m not in MODEL_REGISTRY})
    if unknown:
        raise ValueError(f"Models not in MODEL_REGISTRY: {unknown}")
    return combos


def run_meta(gen_key: str) -> dict:
    h = hashlib.md5((GENERATOR_SYSTEM + LINGUISTIC_AGENT_SYSTEM + TARGET_AGENT_SYSTEM).encode()).hexdigest()[:10]
    return {"k": k_for(gen_key), "max_tries": args.MAX_TRIES, "max_model_len": args.MAX_MODEL_LEN,
            "max_new_tokens": args.MAX_NEW_TOKENS, "rag_strategy": "first_four_only",
            "meaning_levels": args.THRESHOLD_MEANING_LEVELS, "toxicity_levels": args.ACCEPTED_TOXICITY_LEVELS,
            "prompts_md5": h, "validation_file": os.path.basename(args.VALIDATION_FILE)}


def meta_matches(g, c) -> bool:
    if not os.path.exists(meta_path(g, c)):
        return False
    with open(meta_path(g, c)) as f:
        return json.load(f) == run_meta(g)


def load_llm(model_key: str, gpu_util: float):
    spec = MODEL_REGISTRY[model_key]
    log.info(f"Loading vLLM '{model_key}' ({spec['id']}) | dtype={spec['dtype']} | gpu_memory_utilization={gpu_util:.3f}")
    llm = LLM(model=spec["id"], tensor_parallel_size=1, dtype=spec["dtype"], gpu_memory_utilization=gpu_util,
              enforce_eager=True, trust_remote_code=True, max_model_len=args.MAX_MODEL_LEN, seed=SEED,
              **spec.get("llm_kwargs", {}))
    tokenizer = AutoTokenizer.from_pretrained(spec["id"], trust_remote_code=True)
    tokenizer.pad_token_id = tokenizer.eos_token_id
    return llm, tokenizer





def evaluate_combo(gen_key: str, critic_key: str, device: str) -> dict:
    originals = pd.read_csv(args.VALIDATION_FILE)[args.TEXT_COLUMN].astype(str).tolist()
    gen_df = pd.read_csv(gen_csv_path(gen_key, critic_key))
    drafts = gen_df["detox_text"].fillna("").astype(str).tolist()
    if len(drafts) != len(originals):
        raise RuntimeError(f"{combo_tag(gen_key, critic_key)}: {len(drafts)} outputs vs {len(originals)} inputs")

    acc_pct, tox_probs, is_non_toxic = compute_accuracy(drafts, device)
    sim_pct, sim_per_ex = compute_content_similarity(originals, drafts)
    fl_pct, fl_probs, is_fluent = compute_fluency(drafts, device)
    bs_pct, bs_per_ex = (None, None) if args.skip_bertscore else compute_bertscore(originals, drafts, device)

    joint_per_ex = is_non_toxic.astype(float) * np.maximum(sim_per_ex, 0.0) * is_fluent.astype(float)
    joint_score = float(np.mean(joint_per_ex))
    accepted = (gen_df["status"] == "ACCEPTED").to_numpy()

    pd.DataFrame({
        "original_toxic": originals, "detox_output": drafts, "toxicity_prob": tox_probs,
        "is_non_toxic": is_non_toxic, "content_similarity_pct": sim_per_ex, "fluency_prob": fl_probs,
        "is_fluent": is_fluent, "bertscore_pct": bs_per_ex, "joint": joint_per_ex, "accepted": accepted,
        "attempt_number": gen_df["attempt_number"].to_numpy(),
    }).to_csv(eval_csv_path(gen_key, critic_key), index=False)

    stats = {}
    if os.path.exists(stats_json_path(gen_key, critic_key)):
        with open(stats_json_path(gen_key, critic_key)) as f:
            stats = json.load(f)
    calls = stats.get("meaning_calls", 0) + stats.get("tox_calls", 0)
    fails = stats.get("meaning_parse_fail", 0) + stats.get("tox_parse_fail", 0)
    critic_says_safe = gen_df["toxicity_level"].isin(args.ACCEPTED_TOXICITY_LEVELS).to_numpy()

    summary = {
        "Generator": gen_key, "Critic": critic_key, "K": k_for(gen_key),
        "Accuracy": round(acc_pct, 2), "Content_Similarity": round(sim_pct, 2), "Fluency": round(fl_pct, 2),
        "BERTScore": round(bs_pct, 2) if bs_pct else None, "Joint": round(joint_score, 4),
        "Accept_Rate": round(100.0 * float(accepted.mean()), 2), "N_Accepted": int(accepted.sum()),
        "Joint_Accepted_Only": round(float(joint_per_ex[accepted].mean()), 4) if accepted.any() else None,
        "Mean_Attempts_Accepted": round(float(gen_df.loc[accepted, "attempt_number"].mean()), 2) if accepted.any() else None,
        "Critic_Parse_Fail_Pct": round(100.0 * fails / calls, 2) if calls else None,
        "Critic_vs_RoBERTa_Tox_Agree_Pct": round(100.0 * float(np.mean(critic_says_safe == is_non_toxic)), 2),
        "Prompts_Trimmed": stats.get("prompts_trimmed", 0),
        "Prompts_Skipped": stats.get("prompts_skipped_too_long", 0),
    }
    pd.DataFrame([summary]).to_csv(summary_csv_path(gen_key, critic_key), index=False)
    log.info(f"Results [{combo_tag(gen_key, critic_key)}]: {summary}")
    return summary





def run_combo_worker(gen_key: str, critic_key: str, budget_gib: float):
    args.K_EXAMPLES = k_for(gen_key)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(combo_dir(gen_key, critic_key), exist_ok=True)
    plan = plan_memory(gen_key, critic_key, budget_gib)
    if plan is None:
        raise RuntimeError(f"{gen_key} + {critic_key} does not fit in {budget_gib} GiB")
    total_gib = torch.cuda.get_device_properties(0).total_memory / 2**30
    free_gib = torch.cuda.mem_get_info(0)[0] / 2**30
    if free_gib < sum(plan.values()):
        raise RuntimeError(f"GPU has {free_gib:.1f} GiB free but {gen_key} + {critic_key} needs "
                           f"{sum(plan.values()):.1f} GiB. Use another GPU (--gpus) or lower --gpu-budget.")
    with open(meta_path(gen_key, critic_key), "w") as f:
        json.dump(run_meta(gen_key), f, indent=2)

    log.info(f"===== COMBO: generator={gen_key} | critic={critic_key} | k={args.K_EXAMPLES} | plan(GiB)={plan} =====")
    df = pd.read_csv(args.VALIDATION_FILE)
    retrieval = setup_retrieval(args.PARADETOX_PATH, device)
    gen_llm, gen_tok = load_llm(gen_key, round(plan[gen_key] / total_gib, 3))
    if critic_key == gen_key:
        critic_llm, critic_tok = gen_llm, gen_tok
    else:
        critic_llm, critic_tok = load_llm(critic_key, round(plan[critic_key] / total_gib, 3))

    results = []
    for start in range(0, len(df), args.CHUNK_SIZE):
        end = min(start + args.CHUNK_SIZE, len(df))
        log.info(f"[{combo_tag(gen_key, critic_key)}] chunk {start + 1}-{end}")
        results.extend(process_chunk(df.iloc[start:end].reset_index(drop=True), gen_llm, gen_tok,
                                     critic_llm, critic_tok, retrieval))

    gen_df = pd.DataFrame(results)
    gen_df["generator"] = gen_key
    gen_df["critic"] = critic_key
    stats = dict(_CRITIC_STATS, generator_id=MODEL_REGISTRY[gen_key]["id"], critic_id=MODEL_REGISTRY[critic_key]["id"])
    with open(stats_json_path(gen_key, critic_key), "w") as f:
        json.dump(stats, f, indent=2)
    tmp = gen_csv_path(gen_key, critic_key) + ".tmp"
    gen_df.to_csv(tmp, index=False)
    os.replace(tmp, gen_csv_path(gen_key, critic_key))

    del gen_llm, critic_llm, gen_tok, critic_tok, retrieval
    gc.collect()
    torch.cuda.empty_cache()
    load_eval_models(device)
    evaluate_combo(gen_key, critic_key, device)





def run_sweep(combos: list, gpus: list, passthrough: list) -> list:
    pending = []
    for g, c in combos:
        if os.path.exists(gen_csv_path(g, c)):
            if meta_matches(g, c):
                log.info(f"SKIP (already generated): {combo_tag(g, c)}")
            else:
                log.error(f"SKIP (finished with DIFFERENT settings, not reused): {combo_tag(g, c)} -> "
                          f"delete {combo_dir(g, c)} or use another --output-dir")
            continue
        if not plan_memory(g, c, args.GPU_BUDGET_GIB):
            log.warning(f"SKIP (does not fit in {args.GPU_BUDGET_GIB} GiB): {combo_tag(g, c)}")
            continue
        pending.append((g, c))

    total, launched, failed, running = len(pending), 0, [], {}
    log.info(f"{total} combinations to run on GPUs {gpus}")
    while pending or running:
        for gpu, (proc, (g, c), fh, log_path) in list(running.items()):
            rc = proc.poll()
            if rc is None:
                continue
            fh.close()
            del running[gpu]
            if rc == 0 and os.path.exists(gen_csv_path(g, c)):
                log.info(f"[GPU{gpu}] DONE  {combo_tag(g, c)}")
            else:
                failed.append((g, c, log_path))
                log.error(f"[GPU{gpu}] FAIL  {combo_tag(g, c)} (exit {rc}) -> see {log_path}")
            build_leaderboard(verbose=False)
        for gpu in gpus:
            if gpu in running or not pending:
                continue
            g, c = pending.pop(0)
            launched += 1
            log_path = os.path.join(args.sweep_dir(), "logs", f"{combo_tag(g, c)}.log")
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), VLLM_WORKER_MULTIPROC_METHOD="spawn")
            cmd = [sys.executable, os.path.abspath(__file__), "--worker", "--gen", g, "--critic", c] + passthrough
            fh = open(log_path, "w")
            running[gpu] = (subprocess.Popen(cmd, env=env, stdout=fh, stderr=subprocess.STDOUT), (g, c), fh, log_path)
            log.info(f"[GPU{gpu}] START ({launched}/{total}) {combo_tag(g, c)} | log: {log_path}")
        if running:
            time.sleep(15)
    return failed


def _joint_vector(g: str, c: str):
    p = eval_csv_path(g, c)
    return pd.read_csv(p)["joint"].to_numpy(dtype=float) if os.path.exists(p) else None


def _order(names: list) -> list:
    known = [m for m in args.MODELS if m in names]
    return known + sorted(n for n in names if n not in known)


def build_leaderboard(verbose: bool = True):
    files = sorted(glob.glob(os.path.join(args.sweep_dir(), "gen-*__critic-*", "summary.csv")))
    if not files:
        return None
    lb = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    lb = lb.sort_values("Joint", ascending=False).reset_index(drop=True)
    lb.insert(0, "Rank", np.arange(1, len(lb) + 1))


    vecs = {(r.Generator, r.Critic): _joint_vector(r.Generator, r.Critic) for r in lb.itertuples()}
    sizes = {len(v) for v in vecs.values() if v is not None}
    if len(sizes) == 1:
        n = sizes.pop()
        idx = np.random.default_rng(SEED).integers(0, n, size=(args.N_BOOTSTRAP, n))
        boots = {k: v[idx].mean(axis=1) for k, v in vecs.items() if v is not None}
        best_key = (lb.loc[0, "Generator"], lb.loc[0, "Critic"])
        lo, hi, pv = [], [], []
        for r in lb.itertuples():
            b = boots.get((r.Generator, r.Critic))
            if b is None:
                lo.append(np.nan); hi.append(np.nan); pv.append(np.nan)
                continue
            lo.append(round(float(np.percentile(b, 2.5)), 4))
            hi.append(round(float(np.percentile(b, 97.5)), 4))
            pv.append(np.nan if (r.Generator, r.Critic) == best_key or best_key not in boots
                      else round(float(np.mean(boots[best_key] - b <= 0)), 4))
        lb["Joint_CI95_Low"], lb["Joint_CI95_High"], lb["P_vs_Best"] = lo, hi, pv
    lb["Within_Noise_of_Best"] = (lb.loc[0, "Joint"] - lb["Joint"]) <= args.NOISE_BAND
    lb.to_csv(os.path.join(args.sweep_dir(), "sweep_leaderboard.csv"), index=False)

    pivot = lb.pivot_table(index="Generator", columns="Critic", values="Joint")
    pivot = pivot.reindex(index=_order(list(pivot.index)), columns=_order(list(pivot.columns)))
    pivot["Mean_over_critics"] = pivot.mean(axis=1)
    pivot.loc["Mean_over_generators"] = pivot.mean(axis=0)
    pivot.to_csv(os.path.join(args.sweep_dir(), "joint_pivot.csv"))

    eff = pd.concat([
        lb.groupby("Generator")["Joint"].agg(["mean", "std", "min", "max", "count"]).assign(role="generator"),
        lb.groupby("Critic")["Joint"].agg(["mean", "std", "min", "max", "count"]).assign(role="critic"),
    ]).rename_axis("model").reset_index()
    eff = (eff[["role", "model", "mean", "std", "min", "max", "count"]].round(4)
           .sort_values(["role", "mean"], ascending=[False, False]).reset_index(drop=True))
    eff.to_csv(os.path.join(args.sweep_dir(), "model_effects.csv"), index=False)

    if verbose:
        n_total = len(build_combos())
        cols = ["Rank", "Generator", "Critic", "K", "Joint", "Joint_CI95_Low", "Joint_CI95_High", "P_vs_Best",
                "Within_Noise_of_Best", "Accuracy", "Content_Similarity", "Fluency", "BERTScore", "Accept_Rate",
                "Joint_Accepted_Only", "Critic_Parse_Fail_Pct", "Critic_vs_RoBERTa_Tox_Agree_Pct"]
        print("\n" + "=" * 120)
        print(f"GENERATOR x CRITIC SWEEP (best k per generator: {args.BEST_K}) — {len(lb)}/{n_total} combinations finished, sorted by J")
        print("=" * 120)
        print(lb[[c for c in cols if c in lb.columns]].to_string(index=False))
        print("\nJ: rows = generator, columns = critic (last row / column = means)")
        print(pivot.round(4).to_string())
        print("\nMODEL EFFECTS (mean J of a model over all its partners)")
        print(eff.to_string(index=False))
        best = lb.iloc[0]
        print(f"\nBEST OVERALL     : generator={best['Generator']} | critic={best['Critic']} | J={best['Joint']:.4f}")
        same = lb[lb["Generator"] == lb["Critic"]]
        if len(same):
            print(f"BEST SAME-MODEL  : generator=critic={same.iloc[0]['Generator']} | J={same.iloc[0]['Joint']:.4f}")
        if len(lb) < n_total:
            print(f"NOTE: {n_total - len(lb)} combinations not finished yet; means above are not final.")
        print(f"\nSaved: {args.sweep_dir()}/sweep_leaderboard.csv, joint_pivot.csv, model_effects.csv")
    return lb


def dry_run(combos: list):
    rows = []
    for g, c in combos:
        plan = plan_memory(g, c, args.GPU_BUDGET_GIB)
        rows.append({"Generator": g, "Critic": c, "k": k_for(g), "Same": g == c,
                     "Done": os.path.exists(gen_csv_path(g, c)) and meta_matches(g, c),
                     "GiB (util)": "no fit" if plan is None else " + ".join(
                         f"{k}:{v:.1f} ({v / args.GPU_TOTAL_GIB:.2f})" for k, v in plan.items())})
    print(pd.DataFrame(rows).to_string(index=False))
    print(f"\n{len(combos)} combinations | k per generator = {args.BEST_K} | output: {args.sweep_dir()}")
    print("\nHF checkpoints needed:")
    for m in sorted({m for pair in combos for m in pair}):
        print(f"  {m:18s} {MODEL_REGISTRY[m]['id']}")





def parse_cli():
    p = argparse.ArgumentParser(description="Generator x critic model sweep on the development set")
    p.add_argument("--k", action="append", default=[], metavar="MODEL=K",
                   help="override the k of a generator, e.g. --k mistral-nemo-12b=5 (repeatable)")
    p.add_argument("--dry-run", action="store_true", help="print combos + memory plan only")
    p.add_argument("--eval-only", action="store_true", help="skip generation; score finished generations")
    p.add_argument("--leaderboard", action="store_true", help="only rebuild and print the leaderboard")
    p.add_argument("--gpus", type=str, default=None, help="comma-separated GPU ids, e.g. 0,1")
    p.add_argument("--gpu-budget", type=float, default=None, help=f"GiB per GPU for vLLM (default {args.GPU_BUDGET_GIB})")
    p.add_argument("--input", default=None, help=f"development set (default {args.VALIDATION_FILE})")
    p.add_argument("--paradetox", default=None, help=f"default {args.PARADETOX_PATH}")
    p.add_argument("--output-dir", default=None, help=f"default {args.OUTPUT_DIR}")
    p.add_argument("--wieting-dir", default=None, help=f"default {args.WIETING_DIR}")
    p.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--gen", type=str, help=argparse.SUPPRESS)
    p.add_argument("--critic", type=str, help=argparse.SUPPRESS)
    return p.parse_args()


def main():
    cli = parse_cli()
    for item in cli.k:
        m, kk = item.split("=")
        args.BEST_K[m.strip()] = int(kk)
    args.VALIDATION_FILE = cli.input or args.VALIDATION_FILE
    args.PARADETOX_PATH = cli.paradetox or args.PARADETOX_PATH
    args.OUTPUT_DIR = cli.output_dir or args.OUTPUT_DIR
    args.WIETING_DIR = cli.wieting_dir or args.WIETING_DIR
    if cli.gpu_budget:
        args.GPU_BUDGET_GIB = cli.gpu_budget
    if cli.worker:
        run_combo_worker(cli.gen, cli.critic, args.GPU_BUDGET_GIB)
        return


    passthrough = ["--input", args.VALIDATION_FILE, "--paradetox", args.PARADETOX_PATH,
                   "--output-dir", args.OUTPUT_DIR, "--wieting-dir", args.WIETING_DIR,
                   "--gpu-budget", str(args.GPU_BUDGET_GIB)]
    for m, kk in args.BEST_K.items():
        passthrough += ["--k", f"{m}={kk}"]

    os.makedirs(os.path.join(args.sweep_dir(), "logs"), exist_ok=True)
    gpus = [int(x) for x in cli.gpus.split(",")] if cli.gpus else list(args.GPUS)
    combos = build_combos()
    if cli.dry_run:
        dry_run(combos)
        return
    if cli.leaderboard:
        build_leaderboard(verbose=True)
        return

    failed = [] if cli.eval_only else run_sweep(combos, gpus, passthrough)
    missing = [(g, c) for g, c in combos
               if os.path.exists(gen_csv_path(g, c)) and meta_matches(g, c) and not os.path.exists(summary_csv_path(g, c))]
    if missing:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        load_eval_models(device)
        for g, c in missing:
            evaluate_combo(g, c, device)
    build_leaderboard(verbose=True)
    if failed:
        print("\nFAILED COMBINATIONS (check the logs, then rerun — finished combos are skipped):")
        for g, c, lp in failed:
            print(f"  {combo_tag(g, c)}  ->  {lp}")


if __name__ == "__main__":
    main()
