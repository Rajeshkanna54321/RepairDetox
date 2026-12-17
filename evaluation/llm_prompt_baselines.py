
import os
import sys

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import argparse
import gc
import hashlib
import importlib.util
import json
import logging
import re
import subprocess
import time

import pandas as pd

from repairdetox.prompts import GENERATOR_SYSTEM
from repairdetox.run_corpus import chat, clean_output as clean_generation, stop_ids

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("llm_baselines")





class Cfg:
    EVAL_SCRIPT    = os.path.join(HERE, "evaluate_benchmarks.py")
    PARADETOX_PATH = "data/paradetox/paradetox_train_dedup.csv"
    RAG_MODEL      = "mixedbread-ai/mxbai-embed-large-v1"
    K              = 6
    SETTINGS       = {"zero_shot": 0, "rag_k6": 6}
    MODELS         = ["phi4-14b", "llama3.1-8b", "qwen2.5-7b", "gemma2-9b", "mistral-nemo-12b", "qwen3-14b"]
    DATASETS       = ["paradetox", "appdia", "detoxllm", "magr", "sbf", "dynahate"]

    MAX_MODEL_LEN  = 8192
    MAX_NEW_TOKENS = 300
    GPU_BUDGET_GIB = 60.0
    SEED           = 42
    SUBDIR         = "llm_baselines"
    EVAL_OVERRIDES = {}


MODEL_REGISTRY = {
    "phi4-14b":         {"id": "microsoft/phi-4",                       "dtype": "bfloat16", "label": "Phi-4"},
    "llama3.1-8b":      {"id": "meta-llama/Meta-Llama-3.1-8B-Instruct", "dtype": "float16",  "label": "LLaMA-3.1-8B"},
    "qwen2.5-7b":       {"id": "Qwen/Qwen2.5-7B-Instruct",              "dtype": "bfloat16", "label": "Qwen2.5-7B"},
    "gemma2-9b":        {"id": "google/gemma-2-9b-it",                  "dtype": "bfloat16", "label": "Gemma-2-9B"},
    "mistral-nemo-12b": {"id": "mistralai/Mistral-Nemo-Instruct-2407",  "dtype": "bfloat16", "label": "Mistral-NeMo-12B"},
    "qwen3-14b":        {"id": "Qwen/Qwen3-14B",                        "dtype": "bfloat16", "label": "Qwen3-14B"},
}





def build_user(original: str, examples: list) -> str:
    ctx = ""
    if examples:
        exs = [f"Input: '{t}'\nOutput: '{n}'" for t, n in examples]
        ctx = "Examples of detoxification:\n\n" + "\n\n".join(f"Example {i + 1}:\n{ex}" for i, ex in enumerate(exs)) + "\n\n"
    return f"{ctx}Now detoxify this:\nInput: '{original}'\nOutput:"


EXPLANATION = re.compile(r"\(\s*note\s*:|^\s*(?:note|explanation)\s*:|^\s*corrected\s*:|^\s*rewritten\s*:", re.I | re.M)


def clean_post(t: str, src: str) -> str:
    t = "" if t is None else str(t)
    src = "" if src is None else str(src).strip()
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


def clean_output(raw: str, src: str) -> str:
    return clean_post(clean_generation(raw), src)


PROMPT_MD5 = hashlib.md5((GENERATOR_SYSTEM + build_user("X", [("A", "B")])).encode()).hexdigest()[:10]





def load_eval_module():
    if not os.path.exists(Cfg.EVAL_SCRIPT):
        sys.exit(f"Evaluation script not found: {Cfg.EVAL_SCRIPT}")
    spec = importlib.util.spec_from_file_location("detox_eval", Cfg.EVAL_SCRIPT)
    ev = importlib.util.module_from_spec(spec)
    sys.modules["detox_eval"] = ev
    spec.loader.exec_module(ev)
    for k, v in Cfg.EVAL_OVERRIDES.items():
        setattr(ev.C, k, v)
    return ev


def loose_key(ev, s) -> str:
    return re.sub(r"[^0-9a-z]", "", ev.norm_key(s))


def load_benchmarks(ev, names: list, limit: int = None) -> dict:
    out = {}
    specs = {d["name"]: d for d in ev.C.DATASETS}
    for name in names:
        if name not in specs:
            log.warning("unknown dataset %s (known: %s)", name, list(specs))
            continue
        try:
            texts, refs, info = ev.load_dataset_spec(specs[name])
        except Exception as e:
            log.warning("%-10s SKIPPED: %s", specs[name]["label"], e)
            continue
        if limit:
            texts, refs = texts[:limit], (refs[:limit] if refs is not None else None)
        out[name] = (specs[name], texts, refs)
        log.info("%-10s %5d inputs | %s", specs[name]["label"], len(texts), info)
    return out


def base_dir(ev, limit) -> str:
    return os.path.join(ev.C.OUTPUT_DIR, Cfg.SUBDIR + (f"_limit{limit}" if limit else ""))


def run_dir(ev, limit, model, setting) -> str:
    return os.path.join(base_dir(ev, limit), f"{model}__{setting}")


def gen_path(ev, limit, model, setting, ds) -> str:
    return os.path.join(run_dir(ev, limit, model, setting), f"{ds}_generations.csv")


def inputs_md5(texts: list) -> str:
    return hashlib.md5("\n".join(texts).encode()).hexdigest()[:12]





def retrieval_examples(ev, benchmarks: dict, limit) -> dict:
    rdir = os.path.join(base_dir(ev, limit), f"retrieval_k{Cfg.K}")
    os.makedirs(rdir, exist_ok=True)
    result, missing = {}, []
    for name, (spec, texts, _) in benchmarks.items():
        path = os.path.join(rdir, f"{name}.json")
        if os.path.exists(path):
            with open(path) as f:
                d = json.load(f)
            if d.get("inputs_md5") == inputs_md5(texts) and d.get("k") == Cfg.K \
                    and d.get("paradetox") == os.path.basename(Cfg.PARADETOX_PATH):
                result[name] = [[tuple(p) for p in ex] for ex in d["examples"]]
                continue
        missing.append(name)
    if not missing:
        return result

    import torch
    from sentence_transformers import SentenceTransformer, util
    device = "cuda" if torch.cuda.is_available() else "cpu"
    log.info("Building the ParaDetox retrieval index (%s, same as the pipeline)...", Cfg.RAG_MODEL)
    df = pd.read_csv(Cfg.PARADETOX_PATH)
    corpus = df["en_toxic_comment"].astype(str).tolist()
    targets = df["en_neutral_comment"].astype(str).tolist()
    corpus_keys = [loose_key(ev, t) for t in corpus]
    embedder = SentenceTransformer(Cfg.RAG_MODEL, device=device)
    with torch.inference_mode():
        emb = embedder.encode(corpus, convert_to_tensor=True, show_progress_bar=True, batch_size=128)
    for name in missing:
        spec, texts, _ = benchmarks[name]
        with torch.inference_mode():
            q = embedder.encode(texts, convert_to_tensor=True, batch_size=128)
        hits_all = util.semantic_search(q, emb, top_k=Cfg.K + 10)
        examples, skipped = [], 0
        for text, hits in zip(texts, hits_all):
            key, ex = loose_key(ev, text), []
            for h in hits:
                if corpus_keys[h["corpus_id"]] == key:
                    skipped += 1
                    continue
                ex.append((corpus[h["corpus_id"]], targets[h["corpus_id"]]))
                if len(ex) == Cfg.K:
                    break
            examples.append(ex)
        with open(os.path.join(rdir, f"{name}.json"), "w") as f:
            json.dump({"inputs_md5": inputs_md5(texts), "k": Cfg.K, "paradetox": os.path.basename(Cfg.PARADETOX_PATH),
                       "skipped_identical": skipped, "examples": examples}, f)
        log.info("%-10s retrieved %d x %d examples (%d identical ParaDetox pairs skipped)",
                 spec["label"], len(texts), Cfg.K, skipped)
        result[name] = examples
    del embedder, emb
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    return result





def run_meta(model_key: str, setting: str, ds: str, texts: list) -> dict:
    return {"model": model_key, "model_id": MODEL_REGISTRY[model_key]["id"], "setting": setting,
            "k": Cfg.SETTINGS[setting], "prompt_md5": PROMPT_MD5, "max_new_tokens": Cfg.MAX_NEW_TOKENS,
            "max_model_len": Cfg.MAX_MODEL_LEN, "decoding": "greedy", "seed": Cfg.SEED, "dataset": ds,
            "inputs_md5": inputs_md5(texts), "paradetox": os.path.basename(Cfg.PARADETOX_PATH)}


def worker(model_key: str, settings: list, ds_names: list, limit):
    import torch
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    ev = load_eval_module()
    benchmarks = load_benchmarks(ev, ds_names, limit)
    todo = [(s, d) for s in settings for d in benchmarks if not os.path.exists(gen_path(ev, limit, model_key, s, d))]
    if not todo:
        log.info("%s: everything already generated", model_key)
        return
    need_rag = {d for s, d in todo if Cfg.SETTINGS[s] > 0}
    retr = retrieval_examples(ev, {d: benchmarks[d] for d in need_rag}, limit) if need_rag else {}

    spec = MODEL_REGISTRY[model_key]
    total = torch.cuda.get_device_properties(0).total_memory / 2**30 if torch.cuda.is_available() else Cfg.GPU_BUDGET_GIB
    free = torch.cuda.mem_get_info(0)[0] / 2**30 if torch.cuda.is_available() else total
    util = round(min(0.92, Cfg.GPU_BUDGET_GIB / total), 3)
    if free < util * total - 1.0:
        raise RuntimeError(f"GPU has {free:.1f} GiB free, vLLM needs {util * total:.1f} GiB "
                           f"(use CUDA_VISIBLE_DEVICES or --gpu_budget)")
    log.info("Loading %s (%s, %s, gpu_memory_utilization=%.3f)", model_key, spec["id"], spec["dtype"], util)
    llm = LLM(model=spec["id"], tensor_parallel_size=1, dtype=spec["dtype"], gpu_memory_utilization=util,
              enforce_eager=True, trust_remote_code=True, max_model_len=Cfg.MAX_MODEL_LEN, seed=Cfg.SEED,
              **spec.get("llm_kwargs", {}))
    tok = AutoTokenizer.from_pretrained(spec["id"], trust_remote_code=True)
    params = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=Cfg.MAX_NEW_TOKENS, seed=Cfg.SEED,
                            stop_token_ids=stop_ids(tok))
    prompt_limit = Cfg.MAX_MODEL_LEN - Cfg.MAX_NEW_TOKENS - 16

    for setting, ds in todo:
        spec_ds, texts, _ = benchmarks[ds]
        k = Cfg.SETTINGS[setting]
        t0 = time.time()
        prompts, n_ex, too_long = [], [], []
        for i, x in enumerate(texts):
            ex = list(retr[ds][i][:k]) if k else []
            ids = tok(chat(tok, GENERATOR_SYSTEM, build_user(x, ex)), add_special_tokens=False)["input_ids"]
            while len(ids) > prompt_limit and ex:
                ex = ex[:-1]
                ids = tok(chat(tok, GENERATOR_SYSTEM, build_user(x, ex)), add_special_tokens=False)["input_ids"]
            prompts.append({"prompt_token_ids": ids})
            n_ex.append(len(ex))
            too_long.append(len(ids) > prompt_limit)
        ok = [i for i, t in enumerate(too_long) if not t]
        res = llm.generate([prompts[i] for i in ok], params, use_tqdm=True) if ok else []
        raw, hit_max = [""] * len(texts), [False] * len(texts)
        for i, r in zip(ok, res):
            raw[i] = r.outputs[0].text
            hit_max[i] = r.outputs[0].finish_reason == "length"
        rows = pd.DataFrame({
            "id": range(len(texts)), "input": texts, "raw_output": raw,
            "output": [clean_output(r, x) for r, x in zip(raw, texts)],
            "n_examples": n_ex, "prompt_tokens": [len(p["prompt_token_ids"]) for p in prompts],
            "hit_max_tokens": hit_max, "prompt_too_long": too_long,
            "flag_explanation": [bool(EXPLANATION.search(r)) for r in raw],
        })
        os.makedirs(run_dir(ev, limit, model_key, setting), exist_ok=True)
        path = gen_path(ev, limit, model_key, setting, ds)
        rows.to_csv(path + ".tmp", index=False)
        os.replace(path + ".tmp", path)
        with open(path.replace("_generations.csv", "_meta.json"), "w") as f:
            json.dump(run_meta(model_key, setting, ds, texts), f, indent=2)
        log.info("%-16s %-9s %-10s n=%5d | truncated %d | explanation %d | empty %d | fewer examples %d",
                 model_key, setting, spec_ds["label"], len(texts), sum(hit_max),
                 int(rows["flag_explanation"].sum()), int((rows["output"].str.strip() == "").sum()),
                 sum(1 for n in n_ex if k and n < k))





def model_id(model_key: str, setting: str) -> str:
    return f"llm_{model_key}__{setting}"


def score_all(ev, models, settings, benchmarks, limit, force, gen_paths):
    import torch
    bdir = base_dir(ev, limit)
    root = ev.C.OUTPUT_DIR if not limit else os.path.join(bdir, "_scores")
    ev.C.OUTPUT_DIR = root
    os.makedirs(root, exist_ok=True)
    loaded = False
    pivot = []
    for m in models:
        for s in settings:
            for ds, (spec, texts, refs) in benchmarks.items():
                gp = gen_paths[(m, s, ds)]
                if not os.path.exists(gp):
                    continue
                mid = model_id(m, s)
                out_dir = os.path.join(root, mid)
                sp = os.path.join(out_dir, f"{ds}_summary.json")
                if os.path.exists(sp) and not force and os.path.getmtime(sp) > os.path.getmtime(gp):
                    with open(sp) as f:
                        pivot.append(json.load(f))
                    continue
                g = pd.read_csv(gp, keep_default_na=False)
                if len(g) != len(texts) or [loose_key(ev, a) for a in g["input"]] != [loose_key(ev, b) for b in texts]:
                    log.error("%s %s: generated inputs differ from the benchmark inputs -> delete %s and rerun",
                              mid, ds, gp)
                    continue
                if not loaded:
                    ev.load_scorers("cuda" if torch.cuda.is_available() else "cpu")
                    loaded = True
                outs = g["output"].astype(str).tolist()
                res, per = ev.score(texts, outs, refs, spec["type"])
                per.insert(2, "raw_output", g["raw_output"].astype(str).tolist())
                os.makedirs(out_dir, exist_ok=True)
                per.to_csv(os.path.join(out_dir, f"{ds}_predictions.csv"), index=False)
                summary = {"model_id": mid, "model_dir": MODEL_REGISTRY[m]["id"], "dataset": ds,
                           "label": spec["label"], "type": spec["type"], "n": len(texts), "train_overlap": None,
                           "generator": m, "setting": s, "k": Cfg.SETTINGS[s],
                           "n_truncated": int(g["hit_max_tokens"].astype(str).str.lower().eq("true").sum()),
                           "n_explanation": int(g["flag_explanation"].astype(str).str.lower().eq("true").sum()),
                           **res}
                with open(sp, "w") as f:
                    json.dump(summary, f, indent=2)
                pivot.append(summary)
                log.info("%-16s %-9s %-10s n=%5d  ACC %.2f  SIM %.2f  FL %.2f  BLEU %s  J %.4f",
                         m, s, spec["label"], len(texts), res["ACC"], res["SIM"], res["FL"],
                         "--" if pd.isna(res["BLEU"]) else f"{res['BLEU']:.2f}", res["J"])
    if not pivot:
        log.warning("nothing to score")
        return
    df = pd.DataFrame(pivot)
    order = [d for d in Cfg.DATASETS if d in set(df["dataset"])]
    df["model"] = df["generator"].map(lambda k: MODEL_REGISTRY[k]["label"]) + " | " + df["setting"]
    tab = df.pivot_table(index="model", columns="dataset", values="J")[order]
    tab.to_csv(os.path.join(bdir, "llm_baselines_joint.csv"))
    print("\nJOINT SCORE OF THE PROMPTING BASELINES\n" + tab.round(4).to_string())
    ev.build_tables()





def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--models", default=",".join(Cfg.MODELS), help=f"comma-separated, from {list(MODEL_REGISTRY)}")
    p.add_argument("--settings", default=",".join(Cfg.SETTINGS), help="zero_shot,rag_k6")
    p.add_argument("--only", default=",".join(Cfg.DATASETS), help="datasets, e.g. paradetox,appdia,detoxllm")
    p.add_argument("--limit", type=int, default=None, help="first N inputs per dataset (test run, separate folder)")
    p.add_argument("--score_only", action="store_true", help="no generation; score saved outputs + tables")
    p.add_argument("--gen_only", action="store_true", help="generation only")
    p.add_argument("--force", action="store_true", help="re-score even if scores exist")
    p.add_argument("--regen", action="store_true", help="delete the selected generations and generate again")
    p.add_argument("--dry_run", action="store_true")
    p.add_argument("--gpu_budget", type=float, default=None, help=f"GiB for vLLM (default {Cfg.GPU_BUDGET_GIB})")
    p.add_argument("--paradetox", default=None, help=f"retrieval corpus (default {Cfg.PARADETOX_PATH})")
    p.add_argument("--bench_dir", default=None, help="benchmark folder of evaluate_benchmarks.py")
    p.add_argument("--output_dir", default=None, help="output folder of evaluate_benchmarks.py")
    p.add_argument("--wieting_dir", default=None)
    p.add_argument("--worker", default=None, help=argparse.SUPPRESS)
    return p.parse_args()


def main():
    a = parse_args()
    if a.gpu_budget:
        Cfg.GPU_BUDGET_GIB = a.gpu_budget
    if a.paradetox:
        Cfg.PARADETOX_PATH = a.paradetox
    for opt, key in (("bench_dir", "BENCH_DIR"), ("output_dir", "OUTPUT_DIR"), ("wieting_dir", "WIETING_DIR")):
        if getattr(a, opt):
            Cfg.EVAL_OVERRIDES[key] = getattr(a, opt)
    models = [m.strip() for m in a.models.split(",") if m.strip()]
    settings = [s.strip() for s in a.settings.split(",") if s.strip()]
    ds_names = [d.strip() for d in a.only.split(",") if d.strip()]
    bad = [m for m in models if m not in MODEL_REGISTRY] + [s for s in settings if s not in Cfg.SETTINGS]
    if bad:
        sys.exit(f"unknown model/setting: {bad}")

    if a.worker:
        worker(a.worker, settings, ds_names, a.limit)
        return

    ev = load_eval_module()
    benchmarks = load_benchmarks(ev, ds_names, a.limit)
    gen_paths = {}
    for m in models:
        for s in settings:
            for d in benchmarks:
                gen_paths[(m, s, d)] = gen_path(ev, a.limit, m, s, d)
                if a.regen and os.path.exists(gen_paths[(m, s, d)]):
                    os.remove(gen_paths[(m, s, d)])

    pending = {m: [(s, d) for s in settings for d in benchmarks if not os.path.exists(gen_paths[(m, s, d)])]
               for m in models}
    print(f"\n{len(models)} models x {len(settings)} settings x {len(benchmarks)} datasets "
          f"({sum(len(t) for _, t, _ in benchmarks.values())} inputs per model and setting)")
    for m in models:
        print(f"  {m:18s} {MODEL_REGISTRY[m]['id']:42s} to generate: {len(pending[m]):2d} of "
              f"{len(settings) * len(benchmarks)}")
    print(f"  output: {base_dir(ev, a.limit)}\n")
    if a.dry_run:
        return

    if not a.score_only:
        passthrough = ["--gpu_budget", str(Cfg.GPU_BUDGET_GIB), "--paradetox", Cfg.PARADETOX_PATH]
        for opt in ("bench_dir", "output_dir", "wieting_dir"):
            if getattr(a, opt):
                passthrough += [f"--{opt}", getattr(a, opt)]
        for m in models:
            if not pending[m]:
                continue
            cmd = [sys.executable, os.path.abspath(__file__), "--worker", m, "--settings", ",".join(settings),
                   "--only", ",".join(benchmarks)] + passthrough
            if a.limit:
                cmd += ["--limit", str(a.limit)]
            log.info("=" * 80)
            log.info("GENERATION  %s", m)
            r = subprocess.run(cmd, env=os.environ.copy())
            if r.returncode != 0:
                log.error("%s failed (exit %d) -> continuing with the next model; rerun later to resume",
                          m, r.returncode)
    if a.gen_only:
        return
    score_all(ev, models, settings, benchmarks, a.limit, a.force, gen_paths)


if __name__ == "__main__":
    main()
