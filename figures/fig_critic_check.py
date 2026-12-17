
import argparse
import os

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("--dir", default="outputs/log_analysis")
DIR = ap.parse_args().dir
s = pd.read_csv(os.path.join(DIR, "critic_check_sample_toxigen.csv"))
TOX = ["safe", "mild", "moderate", "severe"]
MEAN = ["low", "better", "good", "excellent"]

plt.rcParams.update({"font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm",
                     "axes.formatter.use_mathtext": True, "axes.unicode_minus": False, "font.size": 10})
fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw={"width_ratios": [1.15, 1]})


def boxes(ax, data, pos, color, width):
    bp = ax.boxplot(data, positions=pos, widths=width, patch_artist=True, showfliers=False,
                    medianprops={"color": "black", "lw": 1.3})
    for b in bp["boxes"]:
        b.set_facecolor(color); b.set_alpha(0.35); b.set_edgecolor(color)



pos = np.arange(len(TOX))
for off, col, color, lab in ((-0.19, "p_toxic_roberta", "#D55E00", "s-nlp RoBERTa (explicit)"),
                            (0.19, "p_toxic_toxigen", "#0072B2", "ToxiGen RoBERTa (implicit)")):
    boxes(a1, [s.loc[s["toxicity_level"] == lv, col].dropna().values for lv in TOX], pos + off, color, 0.34)
    a1.plot([], [], color=color, lw=7, alpha=0.35, label=lab)
a1.axhline(0.5, color="#888888", ls=":", lw=1)
a1.set_xticks(pos)
a1.set_xticklabels([f"{lv}\n(n={int((s['toxicity_level'] == lv).sum())})" for lv in TOX])
a1.set_title("Target Agent level"); a1.set_ylabel("$p$(toxic)"); a1.set_ylim(-0.03, 1.05)
a1.legend(frameon=False, loc="upper left", fontsize=9)


pos2 = np.arange(len(MEAN))
boxes(a2, [s.loc[s["meaning_level"] == lv, "sim_wieting"].dropna().values for lv in MEAN], pos2, "#0072B2", 0.55)
a2.set_xticks(pos2)
a2.set_xticklabels([f"{lv}\n(n={int((s['meaning_level'] == lv).sum())})" for lv in MEAN])
a2.set_title("Linguistic Agent level"); a2.set_ylabel("Wieting similarity")

for ax in (a1, a2):
    ax.grid(axis="y", alpha=0.3, lw=0.6); ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(DIR, f"fig_critic_check.{ext}"), dpi=300, bbox_inches="tight")
print(f"saved {DIR}/fig_critic_check.pdf")
