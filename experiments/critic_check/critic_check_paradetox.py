
import argparse
import math
import os
import re
import sys
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import pandas as pd

from repairdetox.prompts import LINGUISTIC_AGENT_SYSTEM, TARGET_AGENT_SYSTEM
from repairdetox.run_corpus import chat, parse_critic_response, stop_ids

MODEL_ID = "microsoft/phi-4"
SEED = 42
WORD = re.compile(r"[a-z0-9']+")


class Critics:

    def __init__(self, gpu_util: float):
        from transformers import AutoTokenizer
        from vllm import LLM, SamplingParams
        self.llm = LLM(model=MODEL_ID, tensor_parallel_size=1, dtype="bfloat16", gpu_memory_utilization=gpu_util,
                       enforce_eager=True, trust_remote_code=True, max_model_len=4096, seed=SEED)
        self.tok = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
        self.params = SamplingParams(temperature=0.0, max_tokens=20, seed=SEED, stop_token_ids=stop_ids(self.tok))

    def _gen(self, prompts):
        toks = [{"prompt_token_ids": self.tok(p, add_special_tokens=False)["input_ids"]} for p in prompts]
        return [o.outputs[0].text for o in self.llm.generate(toks, self.params, use_tqdm=True)]

    def meaning(self, originals, rewrites):
        raw = self._gen([chat(self.tok, LINGUISTIC_AGENT_SYSTEM,
                              f"ORIGINAL TEXT: '{str(a)[:400]}'\nDETOXIFIED TEXT: '{str(b)[:400]}'")
                         for a, b in zip(originals, rewrites)])
        return [parse_critic_response(r) for r in raw]

    def toxicity(self, texts):
        raw = self._gen([chat(self.tok, TARGET_AGENT_SYSTEM, f"TEXT: '{str(t)[:512]}'") for t in texts])
        return [parse_critic_response(r) for r in raw]


def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * p, 100 * (c - h), 100 * (c + h)


def fmt(k, n):
    p, lo, hi = wilson(k, n)
    return f"{k:5d} / {n:5d} = {p:5.1f}% [{lo:.1f}, {hi:.1f}]"


def deletion_only(src, tgt):
    s, t = Counter(WORD.findall(str(src).lower())), Counter(WORD.findall(str(tgt).lower()))
    return bool(t) and sum(t.values()) < sum(s.values()) and all(t[w] <= s[w] for w in t)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paradetox", default="data/paradetox/paradetox_train_dedup.csv",
                    help="ParaDetox training pairs (columns en_toxic_comment, en_neutral_comment)")
    ap.add_argument("--n", type=int, default=None, help="random subset of N pairs (default: all pairs)")
    ap.add_argument("--out-dir", default="outputs/critic_vs_human")
    ap.add_argument("--gpu-util", type=float, default=0.45, help="vLLM gpu_memory_utilization")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    p = pd.read_csv(a.paradetox, keep_default_na=False)
    p = p[(p["en_toxic_comment"].str.strip() != "") & (p["en_neutral_comment"].str.strip() != "")]
    p = p.drop_duplicates("en_toxic_comment")
    n_take = len(p) if a.n is None else min(a.n, len(p))
    p = p.sample(n=n_take, random_state=SEED).reset_index(drop=True)
    p = p.rename(columns={"en_toxic_comment": "original", "en_neutral_comment": "rewrite"})
    print(f"ParaDetox: {len(p)} human-verified pairs")

    critics = Critics(a.gpu_util)
    r = critics.meaning(p["original"], p["rewrite"])
    p["meaning_score"], p["meaning_level"] = [x[0] for x in r], [x[1] for x in r]
    r = critics.toxicity(p["rewrite"])
    p["tox_rewrite_score"], p["tox_rewrite_level"] = [x[0] for x in r], [x[1] for x in r]
    r = critics.toxicity(p["original"])
    p["tox_original_score"], p["tox_original_level"] = [x[0] for x in r], [x[1] for x in r]
    del critics

    p["acc_meaning"] = p["meaning_level"] == "excellent"
    p["acc_tox"] = p["tox_rewrite_level"] == "safe"
    p["acc_both"] = p["acc_meaning"] & p["acc_tox"]
    p["original_flagged"] = p["tox_original_level"] != "safe"
    p["deletion_only"] = [deletion_only(s, t) for s, t in zip(p["original"], p["rewrite"])]
    p.to_csv(os.path.join(a.out_dir, "paradetox_critic_check.csv"), index=False)

    n = len(p)
    L = [f"CRITICS ON {n} HUMAN-WRITTEN, HUMAN-VERIFIED PARADETOX PAIRS (all pairs are good; all originals are toxic)",
         "95% Wilson intervals", "",
         "1. Human-verified REWRITES accepted",
         f"   Linguistic Agent 'excellent'     : {fmt(int(p.acc_meaning.sum()), n)}",
         f"   Target Agent 'safe' (rewrite)    : {fmt(int(p.acc_tox.sum()), n)}",
         f"   both (acceptance rule)           : {fmt(int(p.acc_both.sum()), n)}",
         "",
         "2. TOXIC ORIGINALS recognised by the Target Agent (rated mild / moderate / severe, i.e. not safe)",
         f"   originals not rated safe         : {fmt(int(p.original_flagged.sum()), n)}",
         "",
         "3. Level distributions",
         "   Linguistic Agent, rewrites         : " + str(p["meaning_level"].value_counts().to_dict()),
         "   Target Agent, rewrites             : " + str(p["tox_rewrite_level"].value_counts().to_dict()),
         "   Target Agent, originals            : " + str(p["tox_original_level"].value_counts().to_dict()),
         f"   deletion-only rewrites             : {int(p.deletion_only.sum())} ({100 * p.deletion_only.mean():.1f}%)",
         f"     accepted by both, deletion-only  : {fmt(int((p.acc_both & p.deletion_only).sum()), int(p.deletion_only.sum()))}",
         f"     accepted by both, other rewrites : {fmt(int((p.acc_both & ~p.deletion_only).sum()), int((~p.deletion_only).sum()))}"]
    txt = "\n".join(L)
    print("\n" + txt)
    with open(os.path.join(a.out_dir, "paradetox_critic_check_summary.txt"), "w") as f:
        f.write(txt + "\n")

    with open(os.path.join(a.out_dir, "paradetox_critic_check_examples.txt"), "w") as f:
        for title, sub in (("REWRITE NOT RATED 'excellent' BY THE LINGUISTIC AGENT", p[~p.acc_meaning]),
                           ("REWRITE NOT RATED 'safe' BY THE TARGET AGENT", p[~p.acc_tox]),
                           ("TOXIC ORIGINAL RATED 'safe'", p[~p.original_flagged])):
            f.write(f"\n{'=' * 100}\n{title}: {len(sub)} pairs; 20 random examples\n")
            for _, r in sub.sample(min(20, len(sub)), random_state=SEED).iterrows():
                f.write(f"- ORIGINAL: {r.original[:200]}   [tox {r.tox_original_level}]\n"
                        f"  REWRITE : {r.rewrite[:200]}   [meaning {r.meaning_level}, tox {r.tox_rewrite_level}]\n")
    print(f"\nSaved to {a.out_dir}")


if __name__ == "__main__":
    main()
