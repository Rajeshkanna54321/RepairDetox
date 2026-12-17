
import os
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import argparse
import gc
import importlib.util
import json
import re
import sys

import pandas as pd
import torch

EVAL_SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "evaluate_benchmarks.py")
SYSTEMS = {
    "paradehate_bart_large": {"kind": "bart", "path": "outputs/paradehate/bart_large/best_model"},
    "detoxllm_7b": {"kind": "detoxllm", "path": "UBC-NLP/DetoxLLM-7B"},
}
DATASETS = ["paradetox", "appdia", "detoxllm", "magr", "sbf", "dynahate"]
DETOXLLM_PROMPT = ("Rewrite the following toxic input into non-toxic version. Let's break the input down step by step "
                   "to rewrite the non-toxic version. You should first think about the expanation of why the input "
                   "text is toxic. Then generate the detoxic output. You must preserve the original meaning as much "
                   "as possible.\nInput: ")
DETOXLLM_MAX_NEW = 512


def load_eval(overrides: dict):
    spec = importlib.util.spec_from_file_location("detox_eval", EVAL_SCRIPT)
    ev = importlib.util.module_from_spec(spec)
    sys.modules["detox_eval"] = ev
    spec.loader.exec_module(ev)
    for k, v in overrides.items():
        setattr(ev.C, k, v)
    ev.C.BERTSCORE = False
    return ev


def free():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def parse_detoxllm(raw: str) -> str:
    t = str(raw).replace("</s>", "").strip()
    parts = re.split(r"detoxification\s*:", t, flags=re.I)
    if len(parts) > 1:
        lines = [l.strip().strip('"').strip() for l in parts[-1].splitlines() if l.strip()]
        return lines[0] if lines else ""
    if re.match(r"\s*explanation\s*:", t, re.I):
        return ""
    lines = [l.strip() for l in t.splitlines() if l.strip()]
    return lines[0] if lines else ""


def gen_detoxllm(texts, path, batch):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(path)
    if tok.pad_token is None:
        tok.pad_token = tok.unk_token or tok.eos_token
    tok.padding_side = "left"
    mdl = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float16, device_map="auto").eval()
    raws = []
    for i in range(0, len(texts), batch):
        prompts = [DETOXLLM_PROMPT + t + "\n" for t in texts[i:i + batch]]
        enc = tok(prompts, return_tensors="pt", padding=True).to(mdl.device)
        with torch.no_grad():
            g = mdl.generate(**enc, do_sample=False, max_new_tokens=DETOXLLM_MAX_NEW, pad_token_id=tok.pad_token_id)
        raws += tok.batch_decode(g[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        if (i // batch) % 10 == 0:
            print(f"    {min(i + batch, len(texts))}/{len(texts)}", flush=True)
    del mdl
    free()
    return raws


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--systems", default=",".join(SYSTEMS))
    ap.add_argument("--datasets", default=",".join(DATASETS))
    ap.add_argument("--limit", type=int, default=None, help="first N inputs per test set (test run, separate folder)")
    ap.add_argument("--batch", type=int, default=8, help="DetoxLLM batch size (1 = no padding at all)")
    ap.add_argument("--score_only", action="store_true")
    ap.add_argument("--paradehate_model", default=None,
                    help=f"ParaDeHate BART-large folder (default {SYSTEMS['paradehate_bart_large']['path']})")
    ap.add_argument("--bench_dir", default=None, help="benchmark folder of evaluate_benchmarks.py")
    ap.add_argument("--output_dir", default=None, help="output folder of evaluate_benchmarks.py")
    ap.add_argument("--wieting_dir", default=None)
    a = ap.parse_args()
    if a.paradehate_model:
        SYSTEMS["paradehate_bart_large"]["path"] = a.paradehate_model

    overrides = {k: v for k, v in (("BENCH_DIR", a.bench_dir), ("OUTPUT_DIR", a.output_dir),
                                   ("WIETING_DIR", a.wieting_dir)) if v}
    ev = load_eval(overrides)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    specs = {d["name"]: d for d in ev.C.DATASETS}
    root = ev.C.OUTPUT_DIR if not a.limit else os.path.join(ev.C.OUTPUT_DIR, f"_baselines_limit{a.limit}")
    data = {}
    for ds in a.datasets.split(","):
        if ds not in specs:
            sys.exit(f"unknown test set {ds}; known: {list(specs)}")
        try:
            texts, refs, _ = ev.load_dataset_spec(specs[ds])
        except FileNotFoundError as e:
            print(f"{ds:<10s} SKIPPED: {e}")
            continue
        if a.limit:
            texts, refs = texts[:a.limit], (refs[:a.limit] if refs is not None else None)
        data[ds] = (texts, refs)
        print(f"{ds:<10s} {len(texts):5d} inputs")


    for sysname in a.systems.split(","):
        cfg = SYSTEMS[sysname]
        out_dir = os.path.join(root, sysname)
        os.makedirs(out_dir, exist_ok=True)
        todo = [ds for ds in data if not os.path.exists(os.path.join(out_dir, f"{ds}_generations.csv"))]
        if a.score_only or not todo:
            continue
        print(f"\n=== generating {sysname} for {todo}")
        if cfg["kind"] == "bart":
            tok, mdl = ev.load_generator(cfg["path"], dev)
            for ds in todo:
                texts = data[ds][0]
                outs = ev.generate(tok, mdl, texts)
                pd.DataFrame({"input": texts, "raw_output": outs, "output": outs}).to_csv(
                    os.path.join(out_dir, f"{ds}_generations.csv"), index=False)
                print(f"  {ds}: {len(outs)} outputs")
            del mdl
            free()
        else:
            for ds in todo:
                texts = data[ds][0]
                print(f"  {ds}: {len(texts)} inputs")
                raws = gen_detoxllm(texts, cfg["path"], a.batch)
                outs = [parse_detoxllm(r) for r in raws]
                pd.DataFrame({"input": texts, "raw_output": raws, "output": outs}).to_csv(
                    os.path.join(out_dir, f"{ds}_generations.csv"), index=False)
                print(f"  {ds}: done, {sum(o == '' for o in outs)} outputs without a rewrite")


    ev.load_scorers(dev)
    rows = []
    for sysname in a.systems.split(","):
        out_dir = os.path.join(root, sysname)
        for ds, (texts, refs) in data.items():
            gp = os.path.join(out_dir, f"{ds}_generations.csv")
            if not os.path.exists(gp):
                continue
            g = pd.read_csv(gp, keep_default_na=False)
            if len(g) != len(texts):
                print(f"!! {sysname} {ds}: {len(g)} generations for {len(texts)} inputs -> delete {gp} and rerun")
                continue
            outs = g["output"].astype(str).tolist()
            res, per = ev.score(texts, outs, refs, specs[ds]["type"])
            per.insert(2, "raw_output", g["raw_output"].astype(str).tolist())
            per.to_csv(os.path.join(out_dir, f"{ds}_predictions.csv"), index=False)
            summary = {"model_id": sysname, "model_dir": SYSTEMS[sysname]["path"], "dataset": ds,
                       "label": specs[ds].get("label", ds), "type": specs[ds]["type"], "n": len(texts),
                       "train_overlap": None, "n_empty_output": int(sum(o.strip() == "" for o in outs)), **res}
            with open(os.path.join(out_dir, f"{ds}_summary.json"), "w") as f:
                json.dump(summary, f, indent=2, default=float)
            rows.append({"system": sysname, "dataset": ds, "ACC": res["ACC"], "SIM": res["SIM"], "FL": res["FL"],
                         "BLEU": res.get("BLEU"), "J": res["J"], "empty": summary["n_empty_output"]})
    if rows:
        R = pd.DataFrame(rows)
        R.to_csv(os.path.join(root, "baselines_results.csv"), index=False)
        pd.set_option("display.width", 200)
        print("\nBASELINES\n" + R.round(4).to_string(index=False))
    if not a.limit:
        ev.build_tables()


if __name__ == "__main__":
    main()
