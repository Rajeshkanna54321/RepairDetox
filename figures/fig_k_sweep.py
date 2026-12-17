
import argparse
import logging
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter
import pandas as pd

logging.getLogger("fontTools").setLevel(logging.ERROR)

OUT_DIR     = "outputs/k_sweep"
DEFAULT_CSV = os.path.join(OUT_DIR, "k_sweep_summary.csv")
OUT_NAME    = "fig_k_sweep_joint_by_model"
K_MAX       = 12


MODELS = [
    ("phi4-14b",         "Phi-4 (14B)",      "#2a78d6", "o"),
    ("gemma2-9b",        "Gemma-2-9B",       "#eb6834", "s"),
    ("llama3.1-8b",      "LLaMA-3.1-8B",     "#1baf7a", "^"),
    ("qwen2.5-7b",       "Qwen2.5-7B",       "#eda100", "D"),
    ("qwen3-14b",        "Qwen3-14B",        "#e87ba4", "v"),
    ("mistral-nemo-12b", "Mistral-NeMo-12B", "#6250d6", "P"),
]
INK, INK_2, GRID = "#0b0b0b", "#52514e", "#e4e3df"


TEXTWIDTH_IN = 468.0 / 72.27
FIG_HEIGHT_IN = 3.3
FS_LABEL, FS_TICK = 10, 9




def load(csv_path):
    if not os.path.exists(csv_path):
        raise SystemExit(f"CSV not found: {csv_path} (run experiments/k_sweep/k_sweep.py first, or use --csv)")
    print(f"Reading CSV: {csv_path}")
    return pd.read_csv(csv_path)


def paper_style(usetex: bool):
    rc = {
        "font.size": FS_LABEL, "axes.labelsize": FS_LABEL, "xtick.labelsize": FS_TICK,
        "ytick.labelsize": FS_TICK, "legend.fontsize": FS_TICK,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 3, "ytick.major.size": 3, "xtick.direction": "out", "ytick.direction": "out",
        "axes.edgecolor": INK_2, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
        "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.pad_inches": 0.02,
    }
    if usetex:
        rc.update({"text.usetex": True, "font.family": "serif", "font.serif": ["Computer Modern Roman"],
                   "text.latex.preamble": r"\usepackage{amsmath}"})
    else:
        rc.update({"font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm",
                   "axes.formatter.use_mathtext": True, "axes.unicode_minus": False})
    plt.rcParams.update(rc)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", default=DEFAULT_CSV, help=f"k-sweep summary (default: {DEFAULT_CSV})")
    p.add_argument("--prompt", default="v1", help="if the CSV has a Prompt column: keep this version (default v1)")
    p.add_argument("--kmin", type=int, default=0, help="0 = include the zero-shot point (default), 1 = old figure")
    p.add_argument("--kmax", type=int, default=K_MAX)
    p.add_argument("--out", default=OUT_DIR)
    p.add_argument("--usetex", action="store_true", help="typeset all text with LaTeX (needs latex installed)")
    a = p.parse_args()
    paper_style(a.usetex)

    df = load(a.csv)
    df["Model"] = df["Model"].astype(str).str.strip()
    for col in ("k_examples", "Joint", "Accuracy", "Content_Similarity", "Fluency"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    if "Prompt" in df.columns and a.prompt:
        df["Prompt"] = df["Prompt"].astype(str).str.strip()
        df = df[df["Prompt"] == a.prompt]

    df = df.dropna(subset=["k_examples", "Joint"])
    df["k_examples"] = df["k_examples"].astype(int)
    df = df[(df["k_examples"] >= a.kmin) & (df["k_examples"] <= a.kmax)]

    dups = df.duplicated(subset=["Model", "k_examples"], keep=False)
    if dups.any():
        print(f"Warning: found {dups.sum()} duplicate (Model, k_examples) rows; keeping last occurrence.")
        df = df.drop_duplicates(subset=["Model", "k_examples"], keep="last")

    df = df.sort_values(["Model", "k_examples"]).reset_index(drop=True)
    has_zero = a.kmin == 0 and (df["k_examples"] == 0).any()
    if a.kmin == 0 and not has_zero:
        print("Note: no k = 0 rows found -> plotting k >= 1 only")
    kmin = 0 if has_zero else max(1, a.kmin)

    present = [m for m in MODELS if m[0] in set(df["Model"])]
    unknown = sorted(set(df["Model"]) - {m[0] for m in MODELS})
    if unknown:
        print(f"Skipped (not in MODELS list): {unknown}")


    best = {m[0]: df.loc[df["Model"] == m[0], "Joint"].max() for m in present}
    present.sort(key=lambda m: -best[m[0]])

    fig, ax = plt.subplots(figsize=(TEXTWIDTH_IN, FIG_HEIGHT_IN))
    for key, label, colour, marker in present:
        d = df[df["Model"] == key].reset_index(drop=True)
        d1 = d[d["k_examples"] >= 1].reset_index(drop=True)
        ax.plot(d1["k_examples"], d1["Joint"], color=colour, lw=1.4, marker=marker, ms=4.5,
                markeredgecolor="white", markeredgewidth=0.6, label=label, zorder=3)
        d0 = d[d["k_examples"] == 0]
        if has_zero and len(d0) and len(d1):
            j0 = float(d0["Joint"].iloc[0])
            j1 = float(d1.loc[d1["k_examples"] == d1["k_examples"].min(), "Joint"].iloc[0])
            ax.plot([0, d1["k_examples"].min()], [j0, j1], color=colour, lw=1.0, ls=(0, (1.5, 1.5)), zorder=2)
            ax.plot([0], [j0], color=colour, marker=marker, ms=4.5, markeredgecolor="white",
                    markeredgewidth=0.6, ls="none", zorder=3)
        kb = d.loc[d["Joint"].idxmax()]
        ax.plot(kb["k_examples"], kb["Joint"], marker=marker, ms=9, mfc="none", mec=colour, mew=1.1, zorder=4)

    if has_zero:
        ax.axvline(0.5, color=INK_2, lw=0.6, ls=(0, (4, 3)), zorder=1)
    ax.set_xlabel(r"Number of retrieved examples ($k$)")
    ax.set_ylabel("Joint score")
    ax.set_xticks(range(kmin, a.kmax + 1))
    ax.set_xlim(kmin - 0.4, a.kmax + 0.4)
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax.grid(axis="y", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=len(present), frameon=False,
              handlelength=2.2, columnspacing=1.4, handletextpad=0.5, borderaxespad=0.2)
    fig.tight_layout()

    os.makedirs(a.out, exist_ok=True)
    pdf = os.path.join(a.out, f"{OUT_NAME}_k{kmin}-{a.kmax}.pdf")
    png = os.path.join(a.out, f"{OUT_NAME}_k{kmin}-{a.kmax}.png")
    fig.savefig(pdf)
    fig.savefig(png, dpi=600)
    print(f"Saved: {pdf}\nSaved: {png}")
    print(r"LaTeX: \includegraphics[width=\linewidth]{" + os.path.basename(pdf) + "}  (full width keeps the font sizes exact)")


    piv = df.pivot_table(index="k_examples", columns="Model", values="Joint")[[m[0] for m in present]]
    piv.columns = [m[1] for m in present]
    print("\nJoint score (rows = k):")
    print(piv.round(4).to_string())
    if has_zero:
        print("\nZero-shot (k = 0) vs one example (k = 1):")
        for key, label, _, _ in present:
            d = df[df["Model"] == key].set_index("k_examples")
            if 0 in d.index and 1 in d.index:
                r0, r1 = d.loc[0], d.loc[1]
                print(f"  {label:<18} J {r0['Joint']:.4f} -> {r1['Joint']:.4f} | ACC {r0['Accuracy']:.2f} -> "
                      f"{r1['Accuracy']:.2f} | SIM {r0['Content_Similarity']:.2f} -> {r1['Content_Similarity']:.2f}")
    print("\nBest k per model (%d <= k <= %d):" % (kmin, a.kmax))
    for key, label, _, _ in present:
        d = df[df["Model"] == key].reset_index(drop=True)
        r = d.loc[d["Joint"].idxmax()]
        print(f"  {label:<18} k = {int(r['k_examples']):>2}   Joint {r['Joint']:.4f}   "
              f"(ACC {r['Accuracy']:.2f}, SIM {r['Content_Similarity']:.2f}, FL {r['Fluency']:.2f})")


if __name__ == "__main__":
    main()
