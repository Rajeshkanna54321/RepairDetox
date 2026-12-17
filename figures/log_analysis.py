
import argparse
import os
import re
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import pandas as pd

LOGS = {k: f"outputs/{k}_phi4_k6/{k}_all_attempts.csv" for k in ("davidson", "jigsaw", "reddit")}
OUT = "outputs/log_analysis"
TOX_MODEL = "s-nlp/roberta_toxicity_classifier"
WIETING_DIR = "third_party/emnlp2021"
N_CRITIC_SAMPLE = 3000
SEED = 42
STATUS = ["ACCEPTED", "REJECTED_TOXICITY", "REJECTED_SIMILARITY", "REJECTED_BOTH"]
STATUS_LABEL = {"ACCEPTED": "accepted", "REJECTED_TOXICITY": "rejected: still toxic",
                "REJECTED_SIMILARITY": "rejected: meaning changed", "REJECTED_BOTH": "rejected: both"}
COLORS = {"ACCEPTED": "#009E73", "REJECTED_TOXICITY": "#D55E00", "REJECTED_SIMILARITY": "#0072B2",
          "REJECTED_BOTH": "#CC79A7"}


def clean(t, src) -> str:
    t = "" if pd.isna(t) else str(t).replace('\\"', '"').strip()
    src = "" if pd.isna(src) else str(src).strip()
    t = re.split(r"(?im)^\s*(?:note|explanation)\s*:", re.sub(r"\(\s*note\s*:.*?\)", "", t, flags=re.I | re.S))[0]
    t = t.replace("**", "").strip()
    if len(t) >= 2 and t[0] == "'" and t[-1] == "'" and not (src.startswith("'") and src.endswith("'")):
        t = t[1:-1].strip()
    return t.strip()


def load():
    frames = []
    for src, path in LOGS.items():
        if not os.path.exists(path):
            print(f"!! {src}: {path} not found, skipped")
            continue
        d = pd.read_csv(path, low_memory=False, keep_default_na=False)
        tcol = next(c for c in ("tweet", "comment_text", "text") if c in d.columns)
        icol = next((c for c in ("id", "Unnamed: 0") if c in d.columns), None)
        d["uid"] = src + ":" + (d[icol].astype(str) if icol else d[tcol].astype(str))
        d = d.rename(columns={tcol: "input"})
        d["source"] = src
        for c in ("detox_text", "status", "toxicity_level", "meaning_level", "final_tox_score", "score_meaning",
                  "feedback"):
            if c not in d.columns:
                d[c] = ""
        d["attempt_number"] = pd.to_numeric(d["attempt_number"], errors="coerce").astype(int)
        for c in ("final_tox_score", "score_meaning"):
            d[c] = pd.to_numeric(d[c], errors="coerce")
        frames.append(d[["uid", "source", "input", "attempt_number", "detox_text", "status", "toxicity_level",
                         "meaning_level", "final_tox_score", "score_meaning", "feedback"]])
    if not frames:
        sys.exit("no logs found (use --logs-dir)")
    return pd.concat(frames, ignore_index=True)



def flow(d):
    t = d.groupby(["attempt_number", "status"]).size().unstack(fill_value=0).reindex(columns=STATUS, fill_value=0)
    t["pending"] = t.sum(axis=1)
    t["accept_rate_%"] = (100 * t["ACCEPTED"] / t["pending"]).round(2)
    for s in STATUS[1:]:
        t[f"{s}_%"] = (100 * t[s] / t["pending"]).round(2)
    t.to_csv(os.path.join(OUT, "flow_per_attempt.csv"))
    print("\nSTATUS PER ATTEMPT (all sources)\n" + t.to_string())
    by_src = d.groupby(["source", "attempt_number"])["status"].apply(lambda s: round(100 * (s == "ACCEPTED").mean(), 2))
    print("\nACCEPTANCE RATE (%) PER ATTEMPT AND SOURCE\n" + by_src.unstack().to_string())

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw={"width_ratios": [1.25, 1]})
    ax = axes[0]
    x = t.index.values
    ax.axvspan(0.5, 4.5, color="#EEF6EF", zorder=0)
    ax.text(2.5, 0.97, "with retrieved examples", ha="center", va="top", fontsize=8, color="#2F7A47",
            transform=ax.get_xaxis_transform())
    bottom = np.zeros(len(x))
    for s in STATUS:
        v = t[s].values / 1000
        ax.bar(x, v, bottom=bottom, color=COLORS[s], width=0.7, label=STATUS_LABEL[s], zorder=2)
        bottom += v
    for xi, tot in zip(x, t["pending"].values):
        ax.text(xi, tot / 1000, f"{tot:,}", ha="center", va="bottom", fontsize=7.5)
    ax.set_ylim(0, t["pending"].max() / 1000 * 1.15)
    ax.set_xlabel("Attempt $t$"); ax.set_ylabel("Inputs (thousands)")
    ax.set_title("Outcome of each attempt", fontsize=10.5)
    ax.set_xticks(x)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=7.5, frameon=False, loc="upper right")
    ax = axes[1]
    ax.axvspan(0.5, 4.5, color="#EEF6EF", zorder=0)
    ax.plot(x, t["accept_rate_%"].values, "-o", color="#009E73", lw=2, ms=5, label="accepted", zorder=3)
    for s in STATUS[1:]:
        ax.plot(x, t[f"{s}_%"].values, "-o", color=COLORS[s], lw=1.4, ms=4, label=STATUS_LABEL[s], zorder=3)
    ax.set_xlabel("Attempt $t$"); ax.set_ylabel("Share of pending inputs (%)")
    ax.set_title("Rates among inputs still pending", fontsize=10.5)
    ax.set_xticks(x)
    ax.grid(alpha=0.3, lw=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"fig_attempt_flow.{ext}"), dpi=300, bbox_inches="tight")
    print(f"Figure: {OUT}/fig_attempt_flow.pdf")



def critics(d):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    s = d[d["detox_text"].astype(str).str.strip() != ""].sample(n=min(N_CRITIC_SAMPLE, len(d)), random_state=SEED).copy()
    s["draft"] = [clean(t, x) for t, x in zip(s["detox_text"], s["input"])]
    tok = AutoTokenizer.from_pretrained(TOX_MODEL)
    mdl = AutoModelForSequenceClassification.from_pretrained(TOX_MODEL).eval()
    torch.set_num_threads(max(1, (os.cpu_count() or 4) // 2))
    probs = []
    for i in range(0, len(s), 32):
        enc = tok(s["draft"].iloc[i:i + 32].tolist(), return_tensors="pt", padding=True, truncation=True, max_length=256)
        with torch.no_grad():
            probs += torch.softmax(mdl(**enc).logits.float(), -1)[:, 1].tolist()
    s["p_toxic_roberta"] = probs
    sys.path.insert(0, os.path.join(WIETING_DIR, "metric"))
    from wieting_similarity.similarity_evaluator import SimilarityEvaluator
    sim = SimilarityEvaluator(model_path=os.path.join(WIETING_DIR, "models", "sim", "sim.pt"),
                              tokenizer_path=os.path.join(WIETING_DIR, "models", "sim", "sim.sp.30k.model"), gpu=False)
    s["sim_wieting"] = [float(v) for v in sim.find_similarity_batched(s["input"].tolist(), s["draft"].tolist(), batch_size=32)]
    s.to_csv(os.path.join(OUT, "critic_check_sample.csv"), index=False)

    tox_order = ["safe", "mild", "moderate", "severe"]
    mean_order = ["low", "better", "good", "excellent"]
    a = s.groupby("toxicity_level")["p_toxic_roberta"].agg(["count", "mean", "median"]).reindex(tox_order)
    b = s.groupby("meaning_level")["sim_wieting"].agg(["count", "mean", "median"]).reindex(mean_order)
    from scipy.stats import spearmanr
    r1 = spearmanr(s["final_tox_score"], s["p_toxic_roberta"], nan_policy="omit")
    r2 = spearmanr(s["score_meaning"], s["sim_wieting"], nan_policy="omit")
    safe = s["toxicity_level"] == "safe"
    agree = ((s["p_toxic_roberta"] < 0.5) == safe).mean()
    print(f"\nCRITIC CHECK on {len(s)} random drafts")
    print("Target Agent level vs RoBERTa p(toxic)\n" + a.round(3).to_string())
    print(f"  Spearman(critic score, RoBERTa p) = {r1.correlation:.3f} (p={r1.pvalue:.1e});"
          f" agreement safe <-> p<0.5: {100 * agree:.1f}%")
    print(f"  RoBERTa non-toxic rate: drafts rated safe {100 * (s.loc[safe, 'p_toxic_roberta'] < .5).mean():.1f}% | "
          f"not safe {100 * (s.loc[~safe, 'p_toxic_roberta'] < .5).mean():.1f}%")
    print("Linguistic Agent level vs Wieting similarity\n" + b.round(3).to_string())
    print(f"  Spearman(critic score, Wieting SIM) = {r2.correlation:.3f} (p={r2.pvalue:.1e})")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.4))
    for ax, col, order, metric, title, ylab, color in [
        (axes[0], "toxicity_level", tox_order, "p_toxic_roberta", "Target Agent", "RoBERTa $p$(toxic)", "#D55E00"),
        (axes[1], "meaning_level", mean_order, "sim_wieting", "Linguistic Agent", "Wieting similarity", "#0072B2")]:
        data = [s.loc[s[col] == lv, metric].dropna().values for lv in order]
        keep = [i for i, v in enumerate(data) if len(v)]
        bp = ax.boxplot([data[i] for i in keep], widths=0.55, patch_artist=True, showfliers=False,
                        medianprops={"color": "black", "lw": 1.4})
        for patch in bp["boxes"]:
            patch.set_facecolor(color); patch.set_alpha(0.35); patch.set_edgecolor(color)
        ax.set_xticks(range(1, len(keep) + 1))
        ax.set_xticklabels([f"{order[i]}\n(n={len(data[i])})" for i in keep], fontsize=8.5)
        ax.set_title(f"{title} level", fontsize=10.5); ax.set_ylabel(ylab)
        ax.grid(axis="y", alpha=0.3, lw=0.6); ax.spines[["top", "right"]].set_visible(False)
    axes[0].axhline(0.5, color="#888888", ls=":", lw=1)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"fig_critic_check.{ext}"), dpi=300, bbox_inches="tight")
    print(f"Figure: {OUT}/fig_critic_check.pdf")



def examples(d):
    d = d.drop_duplicates(["uid", "attempt_number"])
    first = d[d["attempt_number"] == 1].drop_duplicates("uid").set_index("uid")
    acc = d[d["status"] == "ACCEPTED"].sort_values("attempt_number").drop_duplicates("uid").set_index("uid")
    m = acc[["attempt_number"]].join(first[["status", "input"]], how="inner")
    m = m[(m["attempt_number"] >= 2) & (m["status"] != "ACCEPTED")]
    n_words = m["input"].astype(str).str.split().str.len()
    m = m[(n_words >= 8) & (n_words <= 30) & ~m["input"].astype(str).str.contains("http")]
    pick = list(m.sample(n=min(25, len(m)), random_state=SEED).index) if len(m) else []
    out = []
    for u in pick:
        inp = str(first.loc[u, "input"])
        for _, r in d[d["uid"] == u].sort_values("attempt_number").iterrows():
            out.append({"uid": u, "input": inp, "attempt": r["attempt_number"], "draft": clean(r["detox_text"], inp),
                        "status": r["status"], "toxicity_level": r["toxicity_level"], "meaning_level": r["meaning_level"]})
    pd.DataFrame(out).to_csv(os.path.join(OUT, "table1_candidates.csv"), index=False)
    print(f"\n{len(m)} inputs were rejected at attempt 1 and accepted later (8-30 words); "
          f"25 random ones with full trajectories: {OUT}/table1_candidates.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", nargs="?", default="all", choices=["flow", "critics", "examples", "all"])
    ap.add_argument("--logs-dir", default=None,
                    help="folder with the corpus runs (default outputs): <dir>/<dataset>_phi4_k6/<dataset>_all_attempts.csv")
    ap.add_argument("--out-dir", default=None, help=f"default {OUT}")
    ap.add_argument("--wieting-dir", default=None, help=f"default {WIETING_DIR}")
    a = ap.parse_args()
    if a.logs_dir:
        LOGS = {k: os.path.join(a.logs_dir, f"{k}_phi4_k6", f"{k}_all_attempts.csv") for k in LOGS}
    OUT = a.out_dir or OUT
    WIETING_DIR = a.wieting_dir or WIETING_DIR
    os.makedirs(OUT, exist_ok=True)
    data = load()
    print(f"loaded {len(data)} attempts of {data['uid'].nunique()} inputs")
    if a.what in ("flow", "all"):
        flow(data)
    if a.what in ("examples", "all"):
        examples(data)
    if a.what in ("critics", "all"):
        critics(data)
