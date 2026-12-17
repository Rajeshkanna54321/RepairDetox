
import argparse
import glob
import json
import os
import re
import sys

import numpy as np
import pandas as pd

DATASETS = {"detoxllm": "explicit", "paradetox": "explicit", "appdia": "explicit",
            "magr": "implicit", "sbf": "implicit", "dynahate": "implicit"}
TABLES = {"explicit": ["detoxllm", "paradetox", "appdia"], "implicit": ["magr", "sbf", "dynahate"]}
OURS = {"BART-large (ours)": r"^bart_large__accepted$", "BART-base (ours)": r"^bart_base__accepted$"}
OURS_AVG = "bart_large__accepted"
B = 10000
SEED_PER_SET, SEED_AVG = 42, 0



def pick(cols, patterns):
    for p in patterns:
        for c in cols:
            if re.fullmatch(p, c, flags=re.I):
                return c
    for p in patterns:
        for c in cols:
            if re.search(p, c, flags=re.I):
                return c
    return None


def per_output(df, kind):
    cols = list(df.columns)
    tox = pick(cols, [r"p_toxic_roberta", r"p_tox.*roberta", r"tox.*prob"] if kind == "explicit"
               else [r"p_hate_toxigen", r"p_.*toxigen", r"toxigen.*prob"])
    sim = pick(cols, [r"sim", r"sim_wieting", r"wieting", r"similarity"])
    fl = pick(cols, [r"p_acceptable", r"p_fluent", r"fl", r"fluency", r"cola.*", r"accept.*"])
    if tox is None or sim is None or fl is None:
        return None, dict(tox=tox, sim=sim, fl=fl, cols=cols)
    acc = (pd.to_numeric(df[tox], errors="coerce") < 0.5).astype(float)
    s = pd.to_numeric(df[sim], errors="coerce").clip(lower=0).fillna(0)
    if s.max() > 1.5:
        s = s / 100
    flb = (pd.to_numeric(df[fl], errors="coerce") >= 0.5).astype(float)
    return (acc * s * flb).values, dict(tox=tox, sim=sim, fl=fl)


def joint_main(path):
    return pd.read_csv(path)["joint_main"].to_numpy(float)


def find_groups(eval_dir, datasets):
    groups = {}
    for d in sorted(glob.glob(os.path.join(eval_dir, "*"))):
        if not os.path.isdir(d):
            continue
        if not all(os.path.exists(os.path.join(d, f"{ds}_predictions.csv")) for ds in datasets):
            continue
        groups.setdefault(re.sub(r"__seed_\d+$", "", os.path.basename(d)), []).append(d)
    return groups



def per_testset(eval_dir, groups):
    rng = np.random.default_rng(SEED_PER_SET)
    rows, check = [], []
    for ds, kind in DATASETS.items():
        J = {}
        for name, dirs in groups.items():
            runs = []
            for d in dirs:
                df = pd.read_csv(os.path.join(d, f"{ds}_predictions.csv"), keep_default_na=False)
                j, info = per_output(df, kind)
                if j is None:
                    sys.exit(f"!! columns not found in {d}/{ds}_predictions.csv: {info}")
                runs.append(j)
                sj = os.path.join(d, f"{ds}_summary.json")
                if os.path.exists(sj):
                    with open(sj) as f:
                        ref = json.load(f).get("J")
                    if ref is not None:
                        check.append((name, ds, float(np.mean(j)), float(ref)))
            if len({len(r) for r in runs}) != 1:
                sys.exit(f"!! {name} {ds}: runs have different lengths")
            J[name] = np.mean(runs, axis=0)
        n = {len(v) for v in J.values()}
        if len(n) != 1:
            sys.exit(f"!! {ds}: systems have different numbers of outputs: { {k: len(v) for k, v in J.items()} }")
        n = n.pop()
        idx = rng.integers(0, n, size=(B, n))
        ours = {lab: next((k for k in J if re.match(rx, k)), None) for lab, rx in OURS.items()}
        for name, v in J.items():
            bs = v[idx].mean(1)
            lo, hi = np.percentile(bs, [2.5, 97.5])
            row = {"dataset": ds, "system": name, "n": n, "J": round(v.mean(), 4), "CI_low": round(lo, 4),
                   "CI_high": round(hi, 4)}
            for lab, o in ours.items():
                if o is None or o == name:
                    row[f"diff vs {lab}"], row[f"p ({lab} better)"] = None, None
                    continue
                d = J[o] - v
                row[f"diff vs {lab}"] = round(d.mean(), 4)
                row[f"p ({lab} better)"] = round(float((d[idx].mean(1) <= 0).mean()), 4)
            rows.append(row)
    R = pd.DataFrame(rows)
    R.to_csv(os.path.join(eval_dir, "significance_per_testset.csv"), index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
    print("\n" + R.to_string(index=False))
    if check:
        C = pd.DataFrame(check, columns=["system", "dataset", "J_recomputed", "J_stored"])
        C["J_stored"] = np.where(C.J_stored > 1.5, C.J_stored / 100, C.J_stored)
        print(f"\nCheck: max |J_recomputed - J_stored| = {np.abs(C.J_recomputed - C.J_stored).max():.4f} "
              f"over {len(C)} runs (should be ~0)")



def load_avg(groups, system, ts):
    runs = []
    for d in groups[system]:
        p = os.path.join(d, f"{ts}_predictions.csv")
        if not os.path.exists(p):
            return None
        runs.append(joint_main(p))
    if len({len(r) for r in runs}) != 1:
        return None
    return np.mean(runs, axis=0)


def avg_j_bootstrap(ours, other, n=B, seed=SEED_AVG):
    rng = np.random.default_rng(seed)
    obs = np.mean([o.mean() for o in ours]) - np.mean([t.mean() for t in other])
    worse = 0
    for _ in range(n):
        d = []
        for o, t in zip(ours, other):
            idx = rng.integers(0, len(o), len(o))
            d.append(o[idx].mean() - t[idx].mean())
        if np.mean(d) <= 0:
            worse += 1
    return obs, worse / n


def avg_j(eval_dir, eval_groups):
    rows = []
    for table, sets in TABLES.items():
        if OURS_AVG not in eval_groups:
            sys.exit(f"{OURS_AVG}: no prediction files")
        ours = [load_avg(eval_groups, OURS_AVG, ts) for ts in sets]
        if any(o is None for o in ours):
            print(f"{OURS_AVG}: missing files for {sets} -> {table} skipped")
            continue
        print(f"\n===== {table} test sets: {', '.join(sets)} =====")
        print(f"{OURS_AVG} ({len(eval_groups[OURS_AVG])} seeds): Avg J = {np.mean([o.mean() for o in ours]):.4f}")
        print(f"{'System':<45}{'seeds':>6}{'Avg J':>8}{'diff':>9}{'p':>8}  sig")
        for system in eval_groups:
            if system == OURS_AVG:
                continue
            other = [load_avg(eval_groups, system, ts) for ts in sets]
            if any(t is None for t in other) or any(len(o) != len(t) for o, t in zip(ours, other)):
                continue
            diff, p = avg_j_bootstrap(ours, other)
            avg = np.mean([t.mean() for t in other])
            print(f"{system:<45}{len(eval_groups[system]):>6}{avg:>8.4f}{diff:>9.4f}{p:>8.4f}  {'*' if p < 0.05 else ''}")
            rows.append({"tests": table, "system": system, "seeds": len(eval_groups[system]), "avg_J": round(avg, 4),
                         "diff_vs_bart_large": round(diff, 4), "p": round(p, 4), "significant": p < 0.05})
    pd.DataFrame(rows).to_csv(os.path.join(eval_dir, "significance_avg_j.csv"), index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval_dir", default="outputs/eval_benchmarks")
    ap.add_argument("--list", action="store_true", help="show the detected systems and columns, then stop")
    a = ap.parse_args()

    groups = find_groups(a.eval_dir, DATASETS)
    print(f"{len(groups)} systems with predictions on all six test sets:")
    for k, v in groups.items():
        print(f"  {k:<45s} seeds/runs: {len(v)}")
    if not groups:
        sys.exit("no complete systems found")
    if a.list:
        first = next(iter(groups.values()))[0]
        for ds, kind in DATASETS.items():
            print(f"{ds}: columns used -> {per_output(pd.read_csv(os.path.join(first, f'{ds}_predictions.csv')), kind)[1]}")
        return
    per_testset(a.eval_dir, groups)

    all_groups = {}
    for d in sorted(glob.glob(os.path.join(a.eval_dir, "*"))):
        if os.path.isdir(d):
            all_groups.setdefault(re.sub(r"__seed_\d+$", "", os.path.basename(d)), []).append(d)
    avg_j(a.eval_dir, all_groups)
    print(f"\nSaved: {a.eval_dir}/significance_per_testset.csv, significance_avg_j.csv")


if __name__ == "__main__":
    main()
