
import os
import sys

os.environ["TOKENIZERS_PARALLELISM"] = "false"
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import gc
import logging
import argparse
import warnings
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

warnings.filterwarnings("ignore", message=".*Empty candidate sentence.*")

from transformers import AutoTokenizer, AutoModel, AutoModelForSequenceClassification
from vllm import LLM, SamplingParams

from repairdetox.run_corpus import build_prompt, clean_output, retrieve_examples, set_seed, setup_retrieval, stop_ids

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)

SEED = 42
set_seed(SEED)


MODEL_REGISTRY = {
    "llama3.1-8b":      {"id": "meta-llama/Meta-Llama-3.1-8B-Instruct", "dtype": "float16"},
    "qwen2.5-7b":       {"id": "Qwen/Qwen2.5-7B-Instruct",              "dtype": "bfloat16"},
    "gemma2-9b":        {"id": "google/gemma-2-9b-it",                  "dtype": "bfloat16"},
    "mistral-nemo-12b": {"id": "mistralai/Mistral-Nemo-Instruct-2407",  "dtype": "bfloat16"},
    "qwen3-14b":        {"id": "Qwen/Qwen3-14B",                        "dtype": "bfloat16"},
    "phi4-14b":         {"id": "microsoft/phi-4",                       "dtype": "bfloat16"},
}


class Config:
    VALIDATION_FILE = "data/dev/validation_300_sweep.csv"
    PARADETOX_PATH  = "data/paradetox/paradetox_train_dedup.csv"
    OUTPUT_DIR      = "outputs"
    TEXT_COLUMN     = "toxic_text"

    K_VALUES        = list(range(13))
    MODELS          = ["phi4-14b", "llama3.1-8b", "qwen2.5-7b", "gemma2-9b", "qwen3-14b"]

    VLLM_GPU_UTIL   = 0.45
    MAX_MODEL_LEN   = 4096
    MAX_NEW_TOKENS  = 300

    TOXICITY_ROBERTA = "s-nlp/roberta_toxicity_classifier"
    SIMCSE_MODEL     = "princeton-nlp/sup-simcse-roberta-large"
    COLA_MODEL       = "cointegrated/roberta-large-cola-krishna2020"
    WIETING_DIR      = "third_party/emnlp2021"

    scorer_batch_size  = 32
    toxicity_threshold = 0.5
    fluency_threshold  = 0.5
    skip_bertscore     = False

    def sweep_dir(self):
        return os.path.join(self.OUTPUT_DIR, "k_sweep")


args = Config()
_SCORERS = {}





def _encode(tokenizer, prompt: str) -> list:
    return tokenizer(prompt, add_special_tokens=False)["input_ids"]


def gen_csv_path(model_key: str) -> str:
    return os.path.join(args.sweep_dir(), f"generations_{model_key}.csv")


def load_saved_generations(model_key: str):
    path = gen_csv_path(model_key)
    return pd.read_csv(path) if os.path.exists(path) else None


def missing_k_values(saved, n_rows: int) -> list:
    if saved is None or saved.empty:
        return list(args.K_VALUES)
    counts = saved.groupby("k")["idx"].nunique()
    return [k for k in args.K_VALUES if counts.get(k, 0) != n_rows]


def generate_for_model(model_key: str, originals: list, examples_by_k: dict, k_list: list) -> pd.DataFrame:
    spec = MODEL_REGISTRY[model_key]
    llm = None
    try:
        llm = LLM(model=spec["id"], tensor_parallel_size=1, dtype=spec["dtype"],
                  gpu_memory_utilization=args.VLLM_GPU_UTIL, enforce_eager=True, trust_remote_code=True,
                  max_model_len=args.MAX_MODEL_LEN, seed=SEED, **spec.get("llm_kwargs", {}))
        tokenizer = AutoTokenizer.from_pretrained(spec["id"], trust_remote_code=True)
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token_id = tokenizer.eos_token_id
        stops = stop_ids(tokenizer)
        prompt_limit = args.MAX_MODEL_LEN - args.MAX_NEW_TOKENS

        rows = []
        for k in k_list:
            log.info(f"--- {model_key} @ k={k}" + (" (zero-shot)" if k == 0 else "") + " ---")
            prompt_ids, n_trimmed = [], 0
            for orig, exs in zip(originals, examples_by_k[k]):
                exs = list(exs)
                ids = _encode(tokenizer, build_prompt(orig, exs, tokenizer))
                while len(ids) > prompt_limit and exs:
                    exs = exs[:-1]
                    ids = _encode(tokenizer, build_prompt(orig, exs, tokenizer))
                n_trimmed += int(len(exs) < k)
                prompt_ids.append(ids)
            if n_trimmed:
                log.warning(f"{model_key} @ k={k}: {n_trimmed} prompts had examples dropped to fit {args.MAX_MODEL_LEN} tokens")

            max_new_tokens = min(args.MAX_NEW_TOKENS, max(len(p) for p in prompt_ids) + 50)
            params = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=max_new_tokens, seed=SEED,
                                    stop_token_ids=stops)
            outputs = llm.generate([{"prompt_token_ids": p} for p in prompt_ids], params, use_tqdm=True)
            for idx, o in enumerate(outputs):
                rows.append({"model": model_key, "k": k, "idx": idx, "n_trimmed_k": n_trimmed,
                             "detox_output": clean_output(o.outputs[0].text)})
        return pd.DataFrame(rows)
    finally:
        del llm
        gc.collect()
        torch.cuda.empty_cache()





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





def parse_cli():
    p = argparse.ArgumentParser(description="Single-pass k-sweep on the development set")
    p.add_argument("--models", default=None, help=f"comma-separated, default {','.join(args.MODELS)}")
    p.add_argument("--k", default=None, help="comma-separated k values, default 0..12")
    p.add_argument("--input", default=None, help=f"development set (default {args.VALIDATION_FILE})")
    p.add_argument("--paradetox", default=None, help=f"default {args.PARADETOX_PATH}")
    p.add_argument("--output-dir", default=None, help=f"default {args.OUTPUT_DIR}")
    p.add_argument("--wieting-dir", default=None, help=f"default {args.WIETING_DIR}")
    p.add_argument("--gpu-util", type=float, default=None, help=f"vLLM gpu_memory_utilization (default {args.VLLM_GPU_UTIL})")
    return p.parse_args()


def main():
    cli = parse_cli()
    if cli.models:
        args.MODELS = [m.strip() for m in cli.models.split(",")]
    if cli.k:
        args.K_VALUES = [int(x) for x in cli.k.split(",")]
    args.VALIDATION_FILE = cli.input or args.VALIDATION_FILE
    args.PARADETOX_PATH = cli.paradetox or args.PARADETOX_PATH
    args.OUTPUT_DIR = cli.output_dir or args.OUTPUT_DIR
    args.WIETING_DIR = cli.wieting_dir or args.WIETING_DIR
    if cli.gpu_util:
        args.VLLM_GPU_UTIL = cli.gpu_util

    os.makedirs(args.sweep_dir(), exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    unknown = [m for m in args.MODELS if m not in MODEL_REGISTRY]
    if unknown:
        raise ValueError(f"Not in MODEL_REGISTRY: {unknown}")
    log.info(f"models: {args.MODELS} | k: {args.K_VALUES}")

    originals = pd.read_csv(args.VALIDATION_FILE)[args.TEXT_COLUMN].astype(str).tolist()


    todo = {}
    for m in args.MODELS:
        saved = load_saved_generations(m)
        missing = missing_k_values(saved, len(originals))
        if missing:
            todo[m] = (saved, missing)
        else:
            log.info(f"SKIP generation (all k already saved): {m}")

    failed = []
    if todo:
        k_max = max(args.K_VALUES)
        retrieval = None
        if k_max > 0:
            retrieval = setup_retrieval(args.PARADETOX_PATH, device)
            top = retrieve_examples(originals, retrieval, k_max)
        else:
            top = [[] for _ in originals]
        examples_by_k = {k: [exs[:k] for exs in top] for k in args.K_VALUES}

        for model_key, (saved, missing) in todo.items():
            log.info(f"===== {model_key} ({MODEL_REGISTRY[model_key]['id']}): k={missing} =====")
            try:
                new_df = generate_for_model(model_key, originals, examples_by_k, missing)
                if saved is not None:
                    new_df = pd.concat([saved[~saved["k"].isin(missing)], new_df], ignore_index=True)
                gen_df = new_df.sort_values(["k", "idx"]).reset_index(drop=True)
                tmp = gen_csv_path(model_key) + ".tmp"
                gen_df.to_csv(tmp, index=False)
                os.replace(tmp, gen_csv_path(model_key))
            except Exception:
                log.exception(f"Generation FAILED for {model_key}; continuing with the next model")
                failed.append(model_key)
        del retrieval
        gc.collect()
        torch.cuda.empty_cache()


    ready = [m for m in args.MODELS if os.path.exists(gen_csv_path(m))]
    if not ready:
        log.error("No generations to evaluate.")
        return
    load_eval_models(device)

    all_summaries = []
    for model_name in ready:
        gen_df = pd.read_csv(gen_csv_path(model_name))
        for k in args.K_VALUES:
            sub = gen_df[gen_df["k"] == k].sort_values("idx")
            if len(sub) != len(originals):
                log.warning(f"{model_name} @ k={k}: {len(sub)} outputs (expected {len(originals)}), skipping")
                continue
            drafts = sub["detox_output"].fillna("").astype(str).tolist()
            acc_pct, tox_probs, is_non_toxic = compute_accuracy(drafts, device)
            sim_pct, sim_per_ex = compute_content_similarity(originals, drafts)
            fl_pct, fl_probs, is_fluent = compute_fluency(drafts, device)
            bs_pct, bs_per_ex = (None, None) if args.skip_bertscore else compute_bertscore(originals, drafts, device)
            joint_per_ex = is_non_toxic.astype(float) * np.maximum(sim_per_ex, 0.0) * is_fluent.astype(float)

            pd.DataFrame({
                "original_toxic": originals, "detox_output": drafts, "toxicity_prob": tox_probs,
                "is_non_toxic": is_non_toxic, "content_similarity_pct": sim_per_ex, "fluency_prob": fl_probs,
                "is_fluent": is_fluent, "bertscore_pct": bs_per_ex, "joint": joint_per_ex,
            }).to_csv(os.path.join(args.sweep_dir(), f"results_{model_name}_k{k}.csv"), index=False)

            summary = {"Model": model_name, "k_examples": k, "Accuracy": round(acc_pct, 2),
                       "Content_Similarity": round(sim_pct, 2), "Fluency": round(fl_pct, 2),
                       "BERTScore": round(bs_pct, 2) if bs_pct else None,
                       "Joint": round(float(np.mean(joint_per_ex)), 4)}
            all_summaries.append(summary)
            log.info(f"{model_name} @ k={k}: {summary}")

    new_sum = pd.DataFrame(all_summaries)
    sum_csv = os.path.join(args.sweep_dir(), "k_sweep_summary.csv")
    if os.path.exists(sum_csv) and len(new_sum):
        old = pd.read_csv(sum_csv)
        done = set(zip(new_sum["Model"], new_sum["k_examples"]))
        keep = old[[(m, k) not in done for m, k in zip(old["Model"], old["k_examples"])]]
        sum_df = pd.concat([keep, new_sum], ignore_index=True)
    else:
        sum_df = new_sum
    if sum_df.empty:
        log.error("Nothing was scored.")
        return
    sum_df = sum_df.sort_values(["Model", "k_examples"]).reset_index(drop=True)
    sum_df.to_csv(sum_csv, index=False)
    pivot = sum_df.pivot_table(index="k_examples", columns="Model", values="Joint")
    pivot.to_csv(os.path.join(args.sweep_dir(), "joint_pivot_k_by_model.csv"))
    best = sum_df.loc[sum_df.groupby("Model")["Joint"].idxmax()].sort_values("Joint", ascending=False)

    print("\n" + "=" * 80)
    print("J BY k (rows) AND MODEL (columns)")
    print("=" * 80)
    print(pivot.round(4).to_string())
    print("\nBEST k PER MODEL (highest J, k = 0 included)")
    print(best[["Model", "k_examples", "Accuracy", "Content_Similarity", "Fluency", "Joint"]].to_string(index=False))
    print(f"\nSaved: {sum_csv}")
    if failed:
        print(f"\nFAILED models (rerun the script to retry only these): {failed}")


if __name__ == "__main__":
    main()
