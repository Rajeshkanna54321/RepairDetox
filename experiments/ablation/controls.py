
import os
import sys
import argparse

os.environ["TOKENIZERS_PARALLELISM"] = "false"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ablation as ab

FB_GENERIC = "Your previous attempt was rejected. Try again."

_ORIG_PROCESS = ab.process_chunk
_ORIG_ALL_RUNS = ab.all_runs
CFG = {"temperature": 0.7, "top_p": 0.95}


def control_runs():
    t = CFG["temperature"]
    tag = "" if t == 0.7 else f"-t{t:g}"
    return [
        {"name": f"control-resample{tag}__critics-both", "rag": "k6", "schedule": "first_four",
         "critics": "both", "mode": "resample", "temperature": t, "top_p": CFG["top_p"]},
        {"name": "control-generic-feedback__critics-both", "rag": "k6", "schedule": "first_four",
         "critics": "both", "mode": "generic"},
    ]


def all_runs_with_controls():
    return _ORIG_ALL_RUNS() + control_runs()


def process_chunk(texts, ids, run, llm, tokenizer, stops, retrieval):
    mode = run.get("mode")
    if mode is None:
        return _ORIG_PROCESS(texts, ids, run, llm, tokenizer, stops, retrieval)
    a = ab.args
    states = [{"id": i, "original": t, "done": False, "trajectory": [], "examples": []} for i, t in zip(ids, texts)]
    for s, ex in zip(states, ab.retrieve_examples(texts, retrieval, a.K_EXAMPLES)):
        s["examples"] = ex

    prompt_limit = a.MAX_MODEL_LEN - a.MAX_NEW_TOKENS - 16
    attempts = []
    for attempt in range(a.MAX_TRIES):
        active = [s for s in states if not s["done"]]
        if not active:
            break
        prompts, n_ex = [], []
        for s in active:
            if mode == "resample":
                exs, traj = s["examples"][:a.K_EXAMPLES], None
            else:
                exs = ab.examples_for_attempt(run, attempt, s["examples"])
                if attempt > 0 and s["trajectory"]:
                    last = s["trajectory"][-1]["draft"]
                    if not last or len(last.strip()) < 3:
                        s["trajectory"][-1]["feedback"] = ab.FB_EMPTY
                traj = s["trajectory"]
            prompt = ab.build_prompt(s["original"], exs, tokenizer, trajectory=traj)
            while traj and len(tokenizer(prompt, add_special_tokens=False)["input_ids"]) > prompt_limit:
                traj = traj[1:]
                ab.GEN_STATS["prompts_trimmed"] += 1
                prompt = ab.build_prompt(s["original"], exs, tokenizer, trajectory=traj)
            prompts.append(prompt)
            n_ex.append(len(exs))

        prompt_inputs = ab.as_token_prompts(tokenizer, prompts)
        lens = [len(p["prompt_token_ids"]) for p in prompt_inputs]
        fits = [n <= prompt_limit for n in lens]
        ab.GEN_STATS["prompts_skipped_too_long"] += fits.count(False)
        ok_lens = [n for n, f in zip(lens, fits) if f] or [0]
        max_new = min(a.MAX_NEW_TOKENS, max(ok_lens) + 50)
        if mode == "resample" and attempt > 0:
            params = ab.SamplingParams(temperature=run["temperature"], top_p=run["top_p"], max_tokens=max_new,
                                       seed=ab.SEED + attempt, stop_token_ids=stops)
        else:
            params = ab.SamplingParams(temperature=0.0, top_p=1.0, max_tokens=max_new, seed=ab.SEED,
                                       stop_token_ids=stops)
        ok_inputs = [p for p, f in zip(prompt_inputs, fits) if f]
        ok_outs = iter(llm.generate(ok_inputs, params, use_tqdm=False) if ok_inputs else [])
        drafts, raws = [], []
        for f in fits:
            if not f:
                drafts.append(""); raws.append("")
                continue
            text = ab.clean_output(next(ok_outs).outputs[0].text)
            raws.append(text)
            drafts.append(text if len(text.split()) >= 3 else "")

        mres = ab.linguistic_agent([(s["original"], d) for s, d in zip(active, drafts)], llm, tokenizer, stops)
        tres = ab.target_agent(drafts, llm, tokenizer, stops)
        for s, d, raw, ne, (m_score, m_level), (t_score, t_level) in zip(active, drafts, raws, n_ex, mres, tres):
            status, fb = ab.decide(run, t_level, m_level)
            if status != "ACCEPTED":
                fb = FB_GENERIC if mode == "generic" else None
            attempts.append({"input_id": s["id"], "attempt_number": attempt + 1, "n_examples": ne,
                             "detox_text": d, "raw_output": raw, "status": status,
                             "toxicity_level": t_level, "meaning_level": m_level,
                             "final_tox_score": t_score, "score_meaning": m_score, "feedback": fb})
            if status == "ACCEPTED":
                s["done"] = True
            elif mode == "generic":
                s["trajectory"].append({"draft": d, "feedback": fb})
    return attempts


def main():
    p = argparse.ArgumentParser(description="Control runs on the development set (independent drafts, generic feedback)")
    p.add_argument("--eval-only", action="store_true")
    p.add_argument("--temperature", type=float, default=0.7, help="sampling temperature of control-resample")

    p.add_argument("--input", default=None)
    p.add_argument("--build-dev", action="store_true")
    p.add_argument("--paradetox", default=None)
    p.add_argument("--output-dir", default=None)
    p.add_argument("--run-name", default=None)
    p.add_argument("--wieting-dir", default=None)
    p.add_argument("--gpu-budget", type=float, default=None)
    cli = p.parse_args()
    CFG["temperature"] = cli.temperature
    ab.apply_cli(cli)

    ab.process_chunk = process_chunk
    ab.all_runs = all_runs_with_controls
    for r in control_runs():
        ab.LABELS[r["name"]] = ("Control: independent drafts (T=%g, no feedback or memory)" % r["temperature"]
                                if r["mode"] == "resample" else "Control: generic feedback ('Try again.')")

    if not os.path.exists(ab.args.INPUT_FILE):
        sys.exit(f"{ab.args.INPUT_FILE} not found (use --input, or --build-dev to rebuild it)")
    texts, refs, _ = ab.read_inputs(limit=None)

    if not cli.eval_only:
        todo = [r for r in control_runs() if not ab.run_finished(None, r, len(texts))]
        print(f"{2 - len(todo)}/2 control runs already finished, {len(todo)} to generate.")
        if todo:
            ab.generate_runs(todo, texts, limit=None)
    ab.evaluate_all(limit=None, texts=texts, refs=refs)


if __name__ == "__main__":
    main()
