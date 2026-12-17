
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

ap = argparse.ArgumentParser()
ap.add_argument("--out-dir", default=".")
OUT = ap.parse_args().out_dir

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm",
    "pdf.fonttype": 42, "ps.fonttype": 42,
    "axes.formatter.use_mathtext": True, "axes.unicode_minus": False,
    "font.size": 8.5, "axes.labelsize": 9, "axes.titlesize": 10,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8.5,
})


D = {
 "DetoxLLM": {
  "ft": {"ParaDetox": (74.76, 80.17), "DetoxLLM": (95.18, 57.77), "ParaDeHate": (92.46, 72.47)},
  "zs": {"Phi-4": (96.96, 64.79), "Gemma-2-9B": (97.17, 62.08), "LLaMA-3.1-8B": (93.72, 65.43),
         "Mistral-NeMo-12B": (84.61, 75.27), "Qwen2.5-7B": (90.16, 70.90), "Qwen3-14B": (72.04, 82.39)},
  "k6": {"Phi-4": (92.98, 74.82), "Gemma-2-9B": (89.32, 74.81), "LLaMA-3.1-8B": (85.44, 77.80),
         "Mistral-NeMo-12B": (75.92, 81.62), "Qwen2.5-7B": (70.47, 82.71), "Qwen3-14B": (64.71, 86.41)},
  "ours": {"BART-base": (89.11, 80.79), "BART-large": (94.21, 76.90)}},
 "ParaDetox": {
  "ft": {"ParaDetox": (90.16, 85.77), "DetoxLLM": (95.38, 59.06), "ParaDeHate": (91.06, 72.79)},
  "zs": {"Phi-4": (97.76, 66.24), "Gemma-2-9B": (98.96, 65.86), "LLaMA-3.1-8B": (92.70, 70.04),
         "Mistral-NeMo-12B": (86.29, 75.92), "Qwen2.5-7B": (91.51, 72.13), "Qwen3-14B": (85.54, 80.76)},
  "k6": {"Phi-4": (95.98, 76.31), "Gemma-2-9B": (95.08, 75.92), "LLaMA-3.1-8B": (93.14, 78.46),
         "Mistral-NeMo-12B": (86.89, 81.11), "Qwen2.5-7B": (83.16, 82.06), "Qwen3-14B": (87.48, 83.54)},
  "ours": {"BART-base": (95.13, 77.62), "BART-large": (96.17, 75.91)}},
 "APPDIA": {
  "ft": {"ParaDetox": (79.90, 84.37), "DetoxLLM": (92.46, 53.04), "ParaDeHate": (94.47, 67.42)},
  "zs": {"Phi-4": (99.50, 55.73), "Gemma-2-9B": (99.00, 52.31), "LLaMA-3.1-8B": (94.97, 60.31),
         "Mistral-NeMo-12B": (88.94, 70.14), "Qwen2.5-7B": (89.45, 66.65), "Qwen3-14B": (76.88, 77.58)},
  "k6": {"Phi-4": (94.97, 69.74), "Gemma-2-9B": (93.47, 67.97), "LLaMA-3.1-8B": (87.94, 71.87),
         "Mistral-NeMo-12B": (82.91, 78.59), "Qwen2.5-7B": (83.92, 77.77), "Qwen3-14B": (79.40, 80.47)},
  "ours": {"BART-base": (93.80, 75.95), "BART-large": (96.82, 72.51)}},
}


STY = {
 "zs":   dict(marker="o", s=22, facecolors="white", edgecolors="#0072B2", linewidths=0.9, alpha=0.75, zorder=2),
 "k6":   dict(marker="^", s=24, c="#56B4E9", edgecolors="#0072B2", linewidths=0.5, alpha=0.75, zorder=2),
 "ft":   dict(marker="s", s=40, c="#E69F00", edgecolors="black", linewidths=0.6, zorder=3),
 "ours": dict(marker="*", s=150, c="#D55E00", edgecolors="black", linewidths=0.6, zorder=4),
}
LEGEND = {"ft": "Fine-tuned baselines", "zs": "Prompted LLMs, zero-shot",
          "k6": "Prompted LLMs, $k=6$ retrieved", "ours": "RepairDetox (BART, ours)"}


NAMES = {("ft", "ParaDetox"): "ParaDetox", ("ft", "DetoxLLM"): "DetoxLLM", ("ft", "ParaDeHate"): "ParaDeHate",
         ("k6", "Phi-4"): "Phi-4 ($k$=6)", ("ours", "BART-base"): "BART-base", ("ours", "BART-large"): "BART-large"}

POS = {
 "DetoxLLM":  {("ft", "ParaDetox"): (67.5, 70.5), ("ft", "DetoxLLM"): (49.5, 90.5), ("ft", "ParaDeHate"): (57.0, 81.0),
               ("k6", "Phi-4"): (58.0, 101.3), ("ours", "BART-base"): (82.0, 85.0), ("ours", "BART-large"): (79.5, 99.5)},
 "ParaDetox": {("ft", "ParaDetox"): (79.0, 72.0), ("ft", "DetoxLLM"): (49.5, 90.5), ("ft", "ParaDeHate"): (54.5, 84.0),
               ("k6", "Phi-4"): (81.5, 98.0), ("ours", "BART-base"): (81.5, 94.8), ("ours", "BART-large"): (81.5, 101.2)},
 "APPDIA":    {("ft", "ParaDetox"): (69.0, 73.0), ("ft", "DetoxLLM"): (49.5, 87.5), ("ft", "ParaDeHate"): (54.5, 84.5),
               ("k6", "Phi-4"): (57.5, 101.2), ("ours", "BART-base"): (79.5, 96.0), ("ours", "BART-large"): (77.5, 100.6)},
}

XLIM, YLIM = (48, 90), (62, 101.5)
fig, axes = plt.subplots(1, 3, figsize=(6.48, 3.4), sharey=True)
S = np.linspace(XLIM[0], XLIM[1], 300)

for ax, (bench, groups) in zip(axes, D.items()):

    for v in (0.6, 0.7):
        acc = 100 * v / (S / 100)
        m = (acc <= YLIM[1]) & (acc >= YLIM[0])
        ax.plot(S[m], acc[m], ls=(0, (4, 3)), lw=0.6, c="0.65", zorder=0)
        ax.text(S[m][-1] - 0.4, acc[m][-1] + 0.8, f"{v:.1f}", fontsize=7.5, color="0.5", ha="right")
    for g in ("zs", "k6", "ft", "ours"):
        xs = [sim for (_, sim) in groups[g].values()]
        ys = [acc for (acc, _) in groups[g].values()]
        ax.scatter(xs, ys, **STY[g])
        for name, (acc, sim) in groups[g].items():
            if (g, name) in NAMES:
                tx, ty = POS[bench][(g, name)]
                ax.annotate(NAMES[(g, name)], xy=(sim, acc), xytext=(tx, ty), textcoords="data",
                            fontsize=7.8, ha="left", va="center", zorder=6,
                            arrowprops=dict(arrowstyle="-", lw=0.45, color="0.35", shrinkA=0, shrinkB=4))
    ax.set_title(bench)
    ax.set_xlim(*XLIM); ax.set_ylim(*YLIM)
    ax.set_xticks([50, 60, 70, 80, 90])
    ax.set_xlabel("Content similarity (SIM)")
    ax.grid(True, lw=0.3, c="0.9"); ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
axes[0].set_ylabel("Style transfer accuracy (ACC)")

handles = []
for g in ("ft", "zs", "k6", "ours"):
    st = STY[g]
    handles.append(Line2D([], [], ls="", marker=st["marker"], markersize={"ours": 11}.get(g, 6),
                          markerfacecolor=st.get("c", st.get("facecolors")),
                          markeredgecolor=st.get("edgecolors"), markeredgewidth=0.7, label=LEGEND[g]))
handles.append(Line2D([], [], ls=(0, (4, 3)), lw=0.7, c="0.6", label=r"Equal ACC$\times$SIM"))
fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.01),
           handletextpad=0.3, columnspacing=1.0)
fig.tight_layout(rect=(0, 0.13, 1, 1), w_pad=0.8)
fig.savefig(os.path.join(OUT, "fig_acc_sim_tradeoff.pdf"))
fig.savefig(os.path.join(OUT, "fig_acc_sim_tradeoff.png"), dpi=300)
print(f"saved {OUT}/fig_acc_sim_tradeoff.pdf / .png")
