
import argparse
import gc
import html
import json
import logging
import math
import os
import random
import re
import time
import warnings

import numpy as np
import pandas as pd
import torch

warnings.filterwarnings("ignore")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from sentence_transformers import SentenceTransformer, util
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

from repairdetox.prompts import (
    FEEDBACK, GENERATOR_SYSTEM, LINGUISTIC_AGENT_SYSTEM, RETRY_INSTRUCTION, TARGET_AGENT_SYSTEM)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)

SEED = 42
MODEL_ID = "microsoft/phi-4"
RAG_MODEL = "mixedbread-ai/mxbai-embed-large-v1"
MAX_TRIES = 6
K_EXAMPLES = 6
EXAMPLE_ATTEMPTS = 4
MAX_NEW_TOKENS = 300
CRITIC_MAX_TOKENS = 20
MAX_MODEL_LEN = 8192
ACCEPTED_MEANING = ("excellent",)
ACCEPTED_TOXICITY = ("safe",)


DATASETS = {
    "davidson": dict(text_column="tweet",        id_columns=[],     toxicity_column=None,       min_toxicity=None,
                     decode_html=False, max_input_chars=None),
    "jigsaw":   dict(text_column="comment_text", id_columns=["id"], toxicity_column="toxicity", min_toxicity=0.5,
                     decode_html=True,  max_input_chars=4000),
    "reddit":   dict(text_column="text",         id_columns=[],     toxicity_column=None,       min_toxicity=None,
                     decode_html=False, max_input_chars=None),
}


def set_seed(seed: int = SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)



_VALID_LEVELS = ("low", "better", "good", "excellent", "severe", "moderate", "mild", "safe")


def parse_critic_response(text: str) -> tuple:
    score, level = 0.0, "low"
    for line in text.strip().splitlines():
        line_strip = re.sub(r"[*#`]", "", line).strip()
        line_upper = line_strip.upper()
        if line_upper.startswith("SCORE:"):
            try:
                score = max(0.0, min(1.0, float(line_strip.split(":", 1)[1].strip())))
            except ValueError:
                pass
        elif line_upper.startswith("LEVEL:"):
            ext_level = line_strip.split(":", 1)[1].strip().lower()
            if ext_level in _VALID_LEVELS:
                level = ext_level
    return score, level


_STOP_CANDIDATES = ("<|eot_id|>", "<|eom_id|>", "<|end_of_text|>", "<|im_end|>", "<|endoftext|>",
                    "<end_of_turn>", "<|end|>", "</s>")


def stop_ids(tokenizer) -> list:
    ids = set()
    if tokenizer.eos_token_id is not None:
        ids.add(int(tokenizer.eos_token_id))
    specials = set(tokenizer.get_added_vocab().keys()) | set(tokenizer.all_special_tokens)
    for tok in _STOP_CANDIDATES:
        if tok in specials:
            tid = tokenizer.convert_tokens_to_ids(tok)
            if isinstance(tid, int) and tid != tokenizer.unk_token_id:
                ids.add(tid)
    return sorted(ids)


def chat(tokenizer, system: str, user: str) -> str:
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    try:
        return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except Exception:
        merged = [{"role": "user", "content": f"{system.strip()}\n\n{user}"}]
        return tokenizer.apply_chat_template(merged, tokenize=False, add_generation_prompt=True, enable_thinking=False)


def as_token_prompts(tokenizer, prompt_texts: list) -> list:
    return [{"prompt_token_ids": tokenizer(p, add_special_tokens=False)["input_ids"]} for p in prompt_texts]


def critic_params(stops) -> SamplingParams:
    return SamplingParams(temperature=0.0, max_tokens=CRITIC_MAX_TOKENS, seed=SEED, stop_token_ids=stops)


def linguistic_agent(pairs, llm, tokenizer, stops) -> list:
    if not pairs:
        return []
    prompts = [chat(tokenizer, LINGUISTIC_AGENT_SYSTEM,
                    f"ORIGINAL TEXT: '{str(orig)[:400]}'\nDETOXIFIED TEXT: '{str(draft)[:400]}'")
               for orig, draft in pairs]
    outs = llm.generate(as_token_prompts(tokenizer, prompts), critic_params(stops), use_tqdm=False)
    return [parse_critic_response(o.outputs[0].text) for o in outs]


def target_agent(drafts, llm, tokenizer, stops) -> list:
    if not drafts:
        return []
    prompts = [chat(tokenizer, TARGET_AGENT_SYSTEM, f"TEXT: '{str(draft)[:512]}'") for draft in drafts]
    outs = llm.generate(as_token_prompts(tokenizer, prompts), critic_params(stops), use_tqdm=False)
    return [parse_critic_response(o.outputs[0].text) for o in outs]



def setup_retrieval(paradetox_path: str, device: str):
    log.info("Encoding the ParaDetox training pairs ...")
    encoder = SentenceTransformer(RAG_MODEL, device=device)
    df = pd.read_csv(paradetox_path)
    toxic = df["en_toxic_comment"].astype(str).tolist()
    neutral = df["en_neutral_comment"].astype(str).tolist()
    with torch.inference_mode():
        emb = encoder.encode(toxic, convert_to_tensor=True, show_progress_bar=True, batch_size=128)
    return toxic, neutral, emb, encoder


def retrieve_examples(queries, retrieval, top_k) -> list:
    toxic, neutral, emb, encoder = retrieval
    if not queries:
        return []
    with torch.inference_mode():
        q = encoder.encode(queries, convert_to_tensor=True, batch_size=128)
    hits = util.semantic_search(q, emb, top_k=top_k)
    return [[f"Input: '{toxic[h['corpus_id']]}'\nOutput: '{neutral[h['corpus_id']]}'" for h in hs] for hs in hits]



def build_prompt(original: str, examples: list, tokenizer, trajectory: list = None) -> str:
    ctx = ""
    if examples:
        ctx = ("Examples of detoxification:\n\n"
               + "\n\n".join(f"Example {i + 1}:\n{ex}" for i, ex in enumerate(examples)) + "\n\n")
    if not trajectory:
        user = f"{ctx}Now detoxify this:\nInput: '{original}'\nOutput:"
    else:
        user = f"{ctx}Original: '{original}'\n\nYour previous failed attempts and the critics' feedback:\n"
        for idx, entry in enumerate(trajectory):
            user += f"-- Attempt {idx + 1} --\nDraft: '{entry['draft']}'\nCritique:\n{entry['feedback']}\n\n"
        user += RETRY_INSTRUCTION
    return chat(tokenizer, GENERATOR_SYSTEM, user)


def clean_output(text: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    for marker in ("Output:", "Fixed output:", "Corrected output:"):
        if marker in text:
            text = text.split(marker)[-1].strip()
    if text.startswith('"') and text.endswith('"'):
        text = text[1:-1]
    return text.strip()



def process_chunk(chunk_df, text_column, llm, tokenizer, stops, retrieval) -> tuple:
    rows = chunk_df.to_dict(orient="records")
    states = [{"original": str(r[text_column]), "row": r, "history": [], "done": False, "trajectory": []}
              for r in rows]
    examples = retrieve_examples([s["original"] for s in states], retrieval, K_EXAMPLES)
    for s, ex in zip(states, examples):
        s["examples"] = ex

    for attempt in range(MAX_TRIES):
        active = [i for i, s in enumerate(states) if not s["done"]]
        if not active:
            break

        prompts = []
        for i in active:
            s = states[i]
            exs = s["examples"][:K_EXAMPLES] if attempt < EXAMPLE_ATTEMPTS else []
            if attempt > 0 and s["trajectory"]:
                last = s["trajectory"][-1]["draft"]
                if not last or len(last.strip()) < 3:
                    s["trajectory"][-1]["feedback"] = FEEDBACK["empty"]
            prompts.append(build_prompt(s["original"], exs, tokenizer, trajectory=s["trajectory"]))

        prompt_inputs = as_token_prompts(tokenizer, prompts)
        max_new = min(MAX_NEW_TOKENS, max(len(p["prompt_token_ids"]) for p in prompt_inputs) + 50)
        params = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=max_new, seed=SEED, stop_token_ids=stops)
        outputs = llm.generate(prompt_inputs, params, use_tqdm=False)

        drafts, hit_cap = [], []
        for o in outputs:
            text = clean_output(o.outputs[0].text)
            drafts.append(text if len(text.split()) >= 3 else "")
            hit_cap.append(o.outputs[0].finish_reason == "length")

        originals = [states[i]["original"] for i in active]
        meaning = linguistic_agent(list(zip(originals, drafts)), llm, tokenizer, stops)
        toxicity = target_agent(drafts, llm, tokenizer, stops)

        for k, i in enumerate(active):
            m_score, m_level = meaning[k]
            t_score, t_level = toxicity[k]
            toxic, meaning_bad = t_level not in ACCEPTED_TOXICITY, m_level not in ACCEPTED_MEANING
            if toxic and meaning_bad:
                status, fb = "REJECTED_BOTH", FEEDBACK["both"]
            elif toxic:
                status, fb = "REJECTED_TOXICITY", FEEDBACK["toxicity"]
            elif meaning_bad:
                status, fb = "REJECTED_SIMILARITY", FEEDBACK["meaning"]
            else:
                status, fb = "ACCEPTED", None

            s = states[i]
            rec = dict(s["row"])
            rec.update({"detox_text": drafts[k], "attempt_number": attempt + 1, "status": status,
                        "toxicity_level": t_level, "meaning_level": m_level,
                        "final_tox_score": t_score, "score_meaning": m_score,
                        "hit_max_tokens": hit_cap[k], "feedback": fb})
            s["history"].append(rec)
            if status == "ACCEPTED":
                s["done"] = True
            else:
                s["trajectory"].append({"draft": drafts[k], "feedback": fb})

    finals = []
    for s in states:
        if s["done"]:
            rec, source = s["history"][-1], "accepted"
        else:


            rec, source = None, None
            for step in s["history"]:
                if step["toxicity_level"] in ACCEPTED_TOXICITY and step["meaning_level"] == "good":
                    rec, source = step, "fallback_safe_good"
                    break
            if rec is None:
                rec, source = s["history"][-1], "fallback_last_attempt"
        rec = dict(rec)
        rec["final_source"] = source
        rec["n_attempts"] = len(s["history"])
        finals.append(rec)

    attempts = [step for s in states for step in s["history"]]
    return finals, attempts



ROW_ID = "__row_id"
DETOX_COLS = ["detox_text", "final_source", "n_attempts", "attempt_number", "status", "toxicity_level",
              "meaning_level", "final_tox_score", "score_meaning", "hit_max_tokens"]
ATTEMPT_COLS = ["attempt_number", "detox_text", "status", "toxicity_level", "meaning_level",
                "final_tox_score", "score_meaning", "hit_max_tokens", "feedback"]
_SURROGATE_PAIR = re.compile(r"&#(\d+);&#(\d+);")
_PRIVATE_USE = re.compile("[-]")


def _join_surrogates(m):
    hi, lo = int(m.group(1)), int(m.group(2))
    if 0xD800 <= hi <= 0xDBFF and 0xDC00 <= lo <= 0xDFFF:
        return chr(0x10000 + ((hi - 0xD800) << 10) + (lo - 0xDC00))
    return m.group(0)


def decode_html_codes(text: str) -> str:
    t = text
    for _ in range(3):
        new = html.unescape(_SURROGATE_PAIR.sub(_join_surrogates, t))
        if new == t:
            break
        t = new
    return _PRIVATE_USE.sub("", t).replace("�", "")


def load_input(cfg, limit) -> tuple:
    df = pd.read_csv(cfg.input, low_memory=False)
    if cfg.text_column not in df.columns:
        raise ValueError(f"Column '{cfg.text_column}' not found in {cfg.input}. Columns: {list(df.columns)}")
    if cfg.min_toxicity is not None:
        tox = pd.to_numeric(df[cfg.toxicity_column], errors="coerce")
        n_all = len(df)
        df = df[tox > cfg.min_toxicity]
        log.info(f"Toxicity filter {cfg.toxicity_column} > {cfg.min_toxicity}: {len(df)} of {n_all} rows")
    if limit:
        df = df.head(limit)
    df = df.reset_index(drop=True)

    if cfg.decode_html:
        text = df[cfg.text_column]
        decoded = text.apply(lambda s: decode_html_codes(s) if isinstance(s, str) else s)
        if int((decoded.fillna("") != text.fillna("")).sum()):
            df[cfg.text_column + "_original"] = text
            df[cfg.text_column] = decoded

    skipped = df.iloc[0:0].copy()
    if cfg.max_input_chars is not None:
        t = df[cfg.text_column].fillna("").astype(str)
        empty, too_long = t.str.strip() == "", t.str.len() > cfg.max_input_chars
        skipped = df[empty | too_long].copy()
        skipped["skip_reason"] = np.where(empty[empty | too_long], "empty", f"longer_than_{cfg.max_input_chars}_chars")
        df = df[~(empty | too_long)].reset_index(drop=True)
        log.info(f"Skipped {len(skipped)} inputs (empty or longer than {cfg.max_input_chars} characters)")

    df[ROW_ID] = np.arange(len(df))
    return df, skipped


def run_dir(cfg, limit) -> str:
    return os.path.join(cfg.output_dir, cfg.run_name + (f"_first{limit}" if limit else ""))


def part_path(cfg, limit, c) -> str:
    return os.path.join(run_dir(cfg, limit), "parts", f"chunk_{c:05d}.pkl")


def check_run_meta(cfg, limit, n_rows):
    meta = {"input": os.path.abspath(cfg.input), "dataset": cfg.dataset, "n_rows": n_rows,
            "chunk_size": cfg.chunk_size, "k": K_EXAMPLES, "max_tries": MAX_TRIES, "model": MODEL_ID}
    path = os.path.join(run_dir(cfg, limit), "run_meta.json")
    if os.path.exists(path):
        with open(path) as f:
            if json.load(f) != meta:
                raise RuntimeError(f"Checkpoints in {run_dir(cfg, limit)} were made with other settings; "
                                   "use the same settings or a new --run-name.")
    else:
        with open(path, "w") as f:
            json.dump(meta, f, indent=2)


def merge_parts(cfg, df, skipped, limit, n_chunks) -> bool:
    missing = [c for c in range(n_chunks) if not os.path.exists(part_path(cfg, limit, c))]
    if missing:
        log.info(f"{len(missing)} of {n_chunks} chunks not finished yet; run again or use --merge-only later.")
        return False
    finals, attempts = [], []
    for c in range(n_chunks):
        part = pd.read_pickle(part_path(cfg, limit, c))
        finals.append(part["finals"])
        attempts.append(part["attempts"])
    finals = pd.concat(finals, ignore_index=True).sort_values(ROW_ID).reset_index(drop=True)
    attempts = pd.concat(attempts, ignore_index=True).sort_values([ROW_ID, "attempt_number"]).reset_index(drop=True)
    if len(finals) != len(df):
        raise RuntimeError(f"Merged {len(finals)} rows but {len(df)} inputs were to be processed")

    orig_cols = [c for c in df.columns if c != ROW_ID]
    id_cols = [c for c in cfg.id_columns if c in orig_cols] or [c for c in orig_cols if c.lower().startswith("unnamed")]
    out_all = finals[orig_cols + DETOX_COLS]
    out_att = attempts[id_cols + [cfg.text_column] + ATTEMPT_COLS]

    d, p = run_dir(cfg, limit), cfg.dataset
    out_all.to_csv(os.path.join(d, f"{p}_detox_all.csv"), index=False)
    out_all[out_all["final_source"] == "accepted"].to_csv(os.path.join(d, f"{p}_detox_accepted.csv"), index=False)
    out_all[out_all["final_source"] != "accepted"].to_csv(os.path.join(d, f"{p}_detox_fallback.csv"), index=False)
    out_att.to_csv(os.path.join(d, f"{p}_all_attempts.csv"), index=False)
    if len(skipped):
        skipped.to_csv(os.path.join(d, f"{p}_skipped.csv"), index=False)

    n, acc = len(out_all), int((out_all["final_source"] == "accepted").sum())
    log.info(f"{cfg.dataset}: {n} inputs, {acc} accepted pairs ({100.0 * acc / max(n, 1):.1f}%), "
             f"mean attempts {out_all['n_attempts'].mean():.2f}; files in {d}")
    return True



def parse_args():
    p = argparse.ArgumentParser(description="RepairDetox corpus construction")
    p.add_argument("--dataset", required=True, choices=sorted(DATASETS))
    p.add_argument("--input", required=True, help="CSV with the toxic inputs")
    p.add_argument("--paradetox", default="data/paradetox/paradetox_train_dedup.csv",
                   help="ParaDetox training pairs (columns en_toxic_comment, en_neutral_comment)")
    p.add_argument("--output-dir", default="outputs")
    p.add_argument("--run-name", default=None, help="default: <dataset>_phi4_k6")
    p.add_argument("--chunk-size", type=int, default=500)
    p.add_argument("--gpu-memory-gib", type=float, default=60.0, help="GPU memory given to vLLM")
    p.add_argument("--limit", type=int, default=None, help="only the first N inputs (separate folder)")
    p.add_argument("--shard", default="0/1", help="i/n: process every n-th chunk starting at i")
    p.add_argument("--merge-only", action="store_true")
    cfg = p.parse_args()
    for key, val in DATASETS[cfg.dataset].items():
        setattr(cfg, key, val)
    cfg.run_name = cfg.run_name or f"{cfg.dataset}_phi4_k6"
    return cfg


def main():
    cfg = parse_args()
    set_seed()
    shard_i, shard_n = (int(x) for x in cfg.shard.split("/"))
    df, skipped = load_input(cfg, cfg.limit)
    os.makedirs(os.path.join(run_dir(cfg, cfg.limit), "parts"), exist_ok=True)
    check_run_meta(cfg, cfg.limit, len(df))
    n_chunks = math.ceil(len(df) / cfg.chunk_size)
    todo = [c for c in range(n_chunks)
            if c % shard_n == shard_i and not os.path.exists(part_path(cfg, cfg.limit, c))]
    log.info(f"{cfg.dataset}: {len(df)} inputs, {n_chunks} chunks, {len(todo)} to run in shard {cfg.shard}")
    failed = []

    if todo and not cfg.merge_only:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        retrieval = setup_retrieval(cfg.paradetox, device)
        total_gib = torch.cuda.get_device_properties(0).total_memory / 2 ** 30
        llm = LLM(model=MODEL_ID, tensor_parallel_size=1, dtype="bfloat16",
                  gpu_memory_utilization=round(cfg.gpu_memory_gib / total_gib, 3), enforce_eager=True,
                  trust_remote_code=True, max_model_len=MAX_MODEL_LEN, seed=SEED)
        tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
        tokenizer.pad_token_id = tokenizer.eos_token_id
        stops = stop_ids(tokenizer)

        t0 = time.time()
        for n_done, c in enumerate(todo, 1):
            start, end = c * cfg.chunk_size, min((c + 1) * cfg.chunk_size, len(df))
            try:
                finals, attempts = process_chunk(df.iloc[start:end].reset_index(drop=True), cfg.text_column,
                                                 llm, tokenizer, stops, retrieval)
            except Exception:
                log.exception(f"chunk {c + 1} failed; run the same command again to retry it")
                failed.append(c + 1)
                continue
            tmp = part_path(cfg, cfg.limit, c) + ".tmp"
            pd.to_pickle({"finals": pd.DataFrame(finals), "attempts": pd.DataFrame(attempts)}, tmp)
            os.replace(tmp, part_path(cfg, cfg.limit, c))
            eta = (time.time() - t0) / n_done * (len(todo) - n_done) / 60
            log.info(f"chunk {c + 1}/{n_chunks} done | {n_done}/{len(todo)} in this shard | ETA {eta:.0f} min")

        del llm, tokenizer, retrieval
        gc.collect()
        torch.cuda.empty_cache()

    merge_parts(cfg, df, skipped, cfg.limit, n_chunks)
    if failed:
        log.warning(f"failed chunks (run the same command again to retry only these): {failed}")


if __name__ == "__main__":
    main()
