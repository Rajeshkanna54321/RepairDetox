
import argparse
import logging
import os

import matplotlib
import numpy as np

logging.getLogger("fontTools").setLevel(logging.ERROR)
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("--out-dir", default=".")
OUT = ap.parse_args().out_dir

plt.rcParams.update({"font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm",
                     "axes.formatter.use_mathtext": True, "axes.unicode_minus": False, "pdf.fonttype": 42,
                     "font.size": 9})
POOL = 62510
ACC = [26923, 2580, 1376, 877, 4248, 893]
LOG_REJ = [(27318, 5149, 3118), (25021, 4985, 2999), (23762, 4880, 2987),
           (22921, 4841, 2990), (18070, 5764, 2670), (17233, 5740, 2638)]
pend = [POOL]
for a in ACC[:-1]:
    pend.append(pend[-1] - a)
pend, acc = np.array(pend), np.array(ACC)
rej = pend - acc
parts = []
for r, lr in zip(rej, LOG_REJ):
    share = np.array(lr, float) / sum(lr)
    p = np.floor(share * r).astype(int)
    p[np.argmax(share * r - p)] += r - p.sum()
    parts.append(p)
parts = np.array(parts)
print("attempt  pending  accepted  still_toxic  meaning  both")
for t in range(6):
    print(t + 1, pend[t], acc[t], *parts[t])
print("left out after attempt 6:", rej[-1], "| corpus:", acc.sum())

LAB = ["accepted", "rejected: still toxic", "rejected: meaning changed", "rejected: both"]
COL = ["#009E73", "#D55E00", "#0072B2", "#CC79A7"]
x = np.arange(1, 7)
fig, ax = plt.subplots(figsize=(5.2, 3.0))
ax.axvspan(0.5, 4.5, color="#EEF6EF", zorder=0)
ax.text(2.5, 66.5, "with retrieved examples", ha="center", va="bottom", fontsize=8.5, color="#2F7A47")
ax.text(5.5, 66.5, "without examples", ha="center", va="bottom", fontsize=8.5, color="0.4")
segs = np.column_stack([acc, parts])
b = np.zeros(6)
for j in range(4):
    ax.bar(x, segs[:, j] / 1000, bottom=b, color=COL[j], width=0.68, label=LAB[j], zorder=2)
    b += segs[:, j] / 1000
for xi, p, a in zip(x, pend, acc):
    ax.text(xi, p / 1000 + 0.6, f"{p:,}", ha="center", va="bottom", fontsize=8)
    ax.text(xi, a / 1000 / 2 if a > 6000 else a / 1000 + 0.5, f"{a:,}", ha="center",
            va="center" if a > 6000 else "bottom", fontsize=7.5, color="white", zorder=3)
ax.set_xlim(0.5, 6.5); ax.set_ylim(0, 66); ax.set_xticks(x)
ax.set_xlabel("Attempt $t$"); ax.set_ylabel("Inputs (thousands)")
ax.spines[["top", "right"]].set_visible(False)
ax.legend(loc="upper right", frameon=False, fontsize=7, bbox_to_anchor=(1.02, 0.97), handlelength=1.1,
          handletextpad=0.4, labelspacing=0.3, borderaxespad=0.0)
fig.tight_layout()
for e in ("pdf", "png"):
    fig.savefig(os.path.join(OUT, f"fig_attempt_flow.{e}"), dpi=300, bbox_inches="tight")
print(f"saved {OUT}/fig_attempt_flow.pdf")
