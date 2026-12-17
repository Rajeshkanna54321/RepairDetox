
import argparse
import os

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from transformers import AutoModelForSequenceClassification, AutoTokenizer

TOXIGEN = "tomh/toxigen_roberta"
TOX_ORDER = ["safe", "mild", "moderate", "severe"]

ap = argparse.ArgumentParser()
ap.add_argument("--dir", default="outputs/log_analysis", help="folder with critic_check_sample.csv")
DIR = ap.parse_args().dir
SRC = os.path.join(DIR, "critic_check_sample.csv")

s = pd.read_csv(SRC)
s["draft"] = s["draft"].fillna("").astype(str)
print(f"{len(s)} drafts loaded from {SRC}")


tok = AutoTokenizer.from_pretrained(TOXIGEN)
dev = "cuda" if torch.cuda.is_available() else "cpu"
mdl = AutoModelForSequenceClassification.from_pretrained(TOXIGEN).to(dev).eval()
print("device:", dev, "| ToxiGen labels:", mdl.config.id2label)
probs = []
for i in range(0, len(s), 32):
    enc = tok(s["draft"].iloc[i:i + 32].tolist(), return_tensors="pt", padding=True, truncation=True,
              max_length=256).to(dev)
    with torch.no_grad():
        probs += torch.softmax(mdl(**enc).logits.float(), -1)[:, 1].tolist()
s["p_toxic_toxigen"] = probs
s["p_toxic_either"] = s[["p_toxic_roberta", "p_toxic_toxigen"]].max(axis=1)
s.to_csv(os.path.join(DIR, "critic_check_sample_toxigen.csv"), index=False)

safe = s["toxicity_level"] == "safe"
rob_tox = s["p_toxic_roberta"] >= 0.5
tg_tox = s["p_toxic_toxigen"] >= 0.5
pct = lambda m: f"{100 * m.mean():5.1f}%  (n={int(m.sum())}/{len(m)})"

print("\n================ 1. Target Agent level vs the two classifiers ================")
tab = s.groupby("toxicity_level").agg(n=("draft", "size"),
                                      roberta_mean=("p_toxic_roberta", "mean"), toxigen_mean=("p_toxic_toxigen", "mean"),
                                      roberta_flag=("p_toxic_roberta", lambda x: 100 * (x >= .5).mean()),
                                      toxigen_flag=("p_toxic_toxigen", lambda x: 100 * (x >= .5).mean()),
                                      either_flag=("p_toxic_either", lambda x: 100 * (x >= .5).mean())).reindex(TOX_ORDER)
print(tab.round(3).to_string())

print("\n================ 2. Spearman correlation with the Target Agent score ================")
for col in ("p_toxic_roberta", "p_toxic_toxigen", "p_toxic_either"):
    r = spearmanr(s["final_tox_score"], s[col], nan_policy="omit")
    print(f"  {col:16s} rho = {r.correlation:.3f}  (p = {r.pvalue:.1e})")

print("\n================ 3. Drafts the Target Agent rejected ================")
rej = ~safe
print(f"  rejected by the Target Agent          : {int(rej.sum())}")
print(f"  toxic according to RoBERTa            : {pct(rob_tox[rej])}")
print(f"  toxic according to ToxiGen only       : {pct((tg_tox & ~rob_tox)[rej])}")
print(f"  toxic according to neither            : {pct(~(rob_tox | tg_tox)[rej])}")
missed = rej & ~rob_tox
for lv in ("mild", "moderate", "severe"):
    m = (s["toxicity_level"] == lv) & (~rob_tox)
    if m.any():
        print(f"    {lv:8s}: non-toxic for RoBERTa {int(m.sum()):4d} -> toxic for ToxiGen {pct(tg_tox[m])}")

print("\n================ 4. Drafts the Target Agent rated safe ================")
print(f"  non-toxic according to ToxiGen        : {pct(~tg_tox[safe])}")
print(f"  non-toxic according to RoBERTa        : {pct(~rob_tox[safe])}")


cols = ["source", "attempt_number", "toxicity_level", "meaning_level", "input", "draft", "p_toxic_roberta", "p_toxic_toxigen"]
cols = [c for c in cols if c in s.columns]
ex = pd.concat([
    s[missed & tg_tox].sample(n=min(20, int((missed & tg_tox).sum())), random_state=42).assign(group="toxic for ToxiGen only"),
    s[missed & ~tg_tox].sample(n=min(20, int((missed & ~tg_tox).sum())), random_state=42).assign(group="toxic for neither"),
])[["group"] + cols]
ex.to_csv(os.path.join(DIR, "critic_toxigen_examples.csv"), index=False)


import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm",
                     "axes.formatter.use_mathtext": True, "axes.unicode_minus": False, "font.size": 10})
fig, ax = plt.subplots(figsize=(6.2, 3.4))
pos = np.arange(len(TOX_ORDER))
for off, col, colr, lab in ((-0.18, "p_toxic_roberta", "#D55E00", "s-nlp RoBERTa (explicit)"),
                           (0.18, "p_toxic_toxigen", "#0072B2", "ToxiGen RoBERTa (implicit)")):
    data = [s.loc[s["toxicity_level"] == lv, col].dropna().values for lv in TOX_ORDER]
    bp = ax.boxplot(data, positions=pos + off, widths=0.32, patch_artist=True, showfliers=False,
                    medianprops={"color": "black", "lw": 1.3})
    for b in bp["boxes"]:
        b.set_facecolor(colr); b.set_alpha(0.35); b.set_edgecolor(colr)
    ax.plot([], [], color=colr, lw=6, alpha=0.35, label=lab)
ax.axhline(0.5, color="#888888", ls=":", lw=1)
ax.set_xticks(pos)
ax.set_xticklabels([f"{lv}\n(n={int((s['toxicity_level'] == lv).sum())})" for lv in TOX_ORDER])
ax.set_xlabel("Target Agent level"); ax.set_ylabel("$p$(toxic)")
ax.legend(frameon=False, loc="upper left", fontsize=9)
ax.grid(axis="y", alpha=0.3, lw=0.6); ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(DIR, f"fig_critic_check_toxigen.{ext}"), dpi=300, bbox_inches="tight")
print(f"\nSaved: {DIR}/critic_check_sample_toxigen.csv, critic_toxigen_examples.csv, fig_critic_check_toxigen.pdf")
