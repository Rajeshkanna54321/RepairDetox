
import argparse
import os
import re
import sys

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

TOX_MODEL = "s-nlp/roberta_toxicity_classifier"
TOXIGEN = "tomh/toxigen_roberta"


def clean(t, src) -> str:
    t = "" if pd.isna(t) else str(t).replace('\\"', '"').strip()
    src = "" if pd.isna(src) else str(src).strip()
    t = re.split(r"(?im)^\s*(?:note|explanation)\s*:", re.sub(r"\(\s*note\s*:.*?\)", "", t, flags=re.I | re.S))[0]
    t = t.replace("**", "").strip()
    if len(t) >= 2 and t[0] == "'" and t[-1] == "'" and not (src.startswith("'") and src.endswith("'")):
        t = t[1:-1].strip()
    return t.strip()


def load(logs):
    frames = []
    for src, path in logs.items():
        if not os.path.exists(path):
            print(f"!! {src}: {path} not found, skipped")
            continue
        d = pd.read_csv(path, low_memory=False, keep_default_na=False)
        tcol = next(c for c in ("tweet", "comment_text", "text") if c in d.columns)
        icol = next((c for c in ("id", "Unnamed: 0") if c in d.columns), None)
        d["uid"] = src + ":" + (d[icol].astype(str) if icol else d[tcol].astype(str))
        d = d.rename(columns={tcol: "input"})
        d["source"] = src
        for c in ("detox_text", "status"):
            if c not in d.columns:
                d[c] = ""
        d["attempt_number"] = pd.to_numeric(d["attempt_number"], errors="coerce").astype(int)
        frames.append(d[["uid", "source", "input", "attempt_number", "detox_text", "status"]])
    if not frames:
        sys.exit("no logs found (use --logs-dir)")
    return pd.concat(frames, ignore_index=True)


def scorer(name, dev):
    tok = AutoTokenizer.from_pretrained(name)
    mdl = AutoModelForSequenceClassification.from_pretrained(name).to(dev).eval()
    if dev == "cuda":
        mdl = mdl.half()

    def score(texts, bs=128):
        out = []
        for i in range(0, len(texts), bs):
            enc = tok(texts[i:i + bs], return_tensors="pt", padding=True, truncation=True, max_length=256).to(dev)
            with torch.no_grad():
                out += torch.softmax(mdl(**enc).logits.float(), -1)[:, 1].tolist()
        return np.array(out)
    return score


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs-dir", default="outputs",
                    help="folder with the corpus runs: <dir>/<dataset>_phi4_k6/<dataset>_all_attempts.csv")
    ap.add_argument("--out-dir", default="outputs/log_analysis")
    a = ap.parse_args()
    logs = {k: os.path.join(a.logs_dir, f"{k}_phi4_k6", f"{k}_all_attempts.csv") for k in ("davidson", "jigsaw", "reddit")}
    os.makedirs(a.out_dir, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"


    d = load(logs)
    d["status"] = d["status"].astype(str).str.upper()
    d = d.sort_values(["uid", "attempt_number"])
    first = d[d["attempt_number"] == 1].drop_duplicates("uid").set_index("uid")
    acc = d[d["status"] == "ACCEPTED"].drop_duplicates("uid", keep="first").set_index("uid")
    first["accepted_at"] = acc["attempt_number"].reindex(first.index)
    first["accepted_draft"] = acc["detox_text"].reindex(first.index)
    first["draft1"] = [clean(t, x) for t, x in zip(first["detox_text"], first["input"])]
    first["draftA"] = [clean(t, x) if isinstance(t, str) else "" for t, x in zip(first["accepted_draft"], first["input"])]
    print(f"{len(first)} inputs | accepted at attempt 1: {(first['accepted_at'] == 1).sum()} | "
          f"recovered (2-6): {(first['accepted_at'] >= 2).sum()} | never accepted: {first['accepted_at'].isna().sum()}")


    rob, tg = scorer(TOX_MODEL, dev), scorer(TOXIGEN, dev)
    t1 = first["draft1"].fillna("").astype(str).tolist()
    first["rob1"], first["tg1"] = rob(t1), tg(t1)
    rep = first["accepted_at"] >= 2
    tA = first.loc[rep, "draftA"].tolist()
    first.loc[rep, "robA"], first.loc[rep, "tgA"] = rob(tA), tg(tA)

    first["kind1"] = np.where(first["rob1"] >= .5, "explicit", np.where(first["tg1"] >= .5, "implicit", "subtle"))
    tox_rej1 = first["status"].isin(["REJECTED_TOXICITY", "REJECTED_BOTH"])
    rej1 = first["status"] != "ACCEPTED"
    ok1 = first["accepted_at"] == 1
    pct = lambda k, n: f"{100 * k / max(n, 1):5.1f}% ({k}/{n})"

    print("\n================ 1. Type of toxicity in FIRST drafts ================")
    for name, m in (("first drafts ACCEPTED (baseline)", ok1), ("first drafts REJECTED as still toxic", tox_rej1)):
        n = int(m.sum()); vc = first.loc[m, "kind1"].value_counts()
        print(f"  {name:40s} n={n:6d} | explicit {pct(int(vc.get('explicit', 0)), n)} | "
              f"implicit {pct(int(vc.get('implicit', 0)), n)} | subtle {pct(int(vc.get('subtle', 0)), n)}")
    print(f"  rejected first drafts (any reason) flagged by ToxiGen : {pct(int((first.loc[rej1, 'tg1'] >= .5).sum()), int(rej1.sum()))}")
    print(f"  rejected as still toxic, flagged by ToxiGen           : {pct(int((first.loc[tox_rej1, 'tg1'] >= .5).sum()), int(tox_rej1.sum()))}")

    print("\n================ 2. Recovery by the feedback loop (first draft rejected as still toxic) ================")
    for k in ("explicit", "implicit", "subtle"):
        m = tox_rej1 & (first["kind1"] == k); n = int(m.sum())
        print(f"  {k:9s}: n={n:6d} | recovered in attempts 2-6: {pct(int((first.loc[m, 'accepted_at'] >= 2).sum()), n)}")
    n = int(tox_rej1.sum())
    print(f"  all      : n={n:6d} | recovered in attempts 2-6: {pct(int((first.loc[tox_rej1, 'accepted_at'] >= 2).sum()), n)}")

    print("\n================ 3. Recovered inputs whose first draft ToxiGen flagged ================")
    for name, m in (("all recovered inputs", rep), ("recovered, first draft rejected as still toxic", rep & tox_rej1)):
        f = first[m & (first["tg1"] >= .5)]
        print(f"  {name:48s} n={len(f):5d} | accepted draft no longer flagged by ToxiGen: "
              f"{pct(int((f['tgA'] < .5).sum()), len(f))}")
    for k in ("explicit", "implicit", "subtle"):
        m = rep & tox_rej1 & (first["kind1"] == k); n = int(m.sum())
        if not n:
            continue
        f = first[m]
        print(f"  {k:9s} n={n:5d} | ToxiGen p {f['tg1'].mean():.3f} -> {f['tgA'].mean():.3f} "
              f"(flagged {100 * (f['tg1'] >= .5).mean():5.1f}% -> {100 * (f['tgA'] >= .5).mean():4.1f}%) | "
              f"RoBERTa p {f['rob1'].mean():.3f} -> {f['robA'].mean():.3f} "
              f"(flagged {100 * (f['rob1'] >= .5).mean():5.1f}% -> {100 * (f['robA'] >= .5).mean():4.1f}%)")

    print("\n================ 4. Composition of the RECOVERED pairs (why their first draft failed) ================")
    r = first[rep]; n = len(r)
    why = np.where(r["status"].isin(["REJECTED_TOXICITY", "REJECTED_BOTH"]), "toxicity: " + r["kind1"], "meaning only")
    for k, v in pd.Series(why).value_counts().items():
        print(f"  {k:22s} {pct(int(v), n)}")

    cols = ["source", "input", "status", "kind1", "accepted_at", "draft1", "rob1", "tg1", "draftA", "robA", "tgA"]
    first[cols].to_csv(os.path.join(a.out_dir, "repair_implicit_all.csv"))
    ex = first[rep & tox_rej1 & (first["kind1"] == "implicit")]
    ex.sample(n=min(30, len(ex)), random_state=42)[cols].to_csv(os.path.join(a.out_dir, "repair_implicit_examples.csv"))
    print(f"\nSaved {a.out_dir}/repair_implicit_all.csv and repair_implicit_examples.csv")


if __name__ == "__main__":
    main()
