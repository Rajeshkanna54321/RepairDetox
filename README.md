# RepairDetox

Code for **"RepairDetox: A Multi-Agent Iterative Refinement Framework with Critic Feedback for Text Detoxification"**
(Rajesh Kanna M R, Shalini Dangi, Bhavesh Agrawal, Ranveer Singh, Nagendra Kumar; under review).

> **Content warning:** the data and examples contain offensive language.

RepairDetox builds a parallel detoxification corpus with one open-weight LLM (Phi-4, 14B) in three roles:
a **generator** rewrites a toxic input using the most similar ParaDetox pairs as examples, and two **critics**
check every draft: the **Linguistic Agent** (meaning preservation) and the **Target Agent** (residual toxicity).
A draft is accepted only if it is rated *excellent* and *safe*. A rejected draft is not discarded: the generator
receives its earlier drafts and a fixed message naming the failed check, and tries again (at most six attempts).
The resulting corpus (36,261 pairs after filtering; 32,634 / 1,813 / 1,814 train / val / test) is used to
fine-tune BART.

## Released data and models (Hugging Face)

| Resource | Link |
|---|---|
| Corpus (train / validation / test splits) | [RAJESHKANNA21/RepairDetox-corpus](https://huggingface.co/datasets/RAJESHKANNA21/RepairDetox-corpus) |
| BART-large model | [RAJESHKANNA21/RepairDetox-bart-large](https://huggingface.co/RAJESHKANNA21/RepairDetox-bart-large) |
| BART-base model | [RAJESHKANNA21/RepairDetox-bart-base](https://huggingface.co/RAJESHKANNA21/RepairDetox-bart-base) |

The corpus is gated: accept the terms on the dataset page, then log in once with `hf auth login`.
The fine-tuning script downloads the splits automatically.

### Use a released model

```python
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

name = "RAJESHKANNA21/RepairDetox-bart-large"   # or RAJESHKANNA21/RepairDetox-bart-base
tok = AutoTokenizer.from_pretrained(name)
model = AutoModelForSeq2SeqLM.from_pretrained(name)

out = model.generate(**tok("this is the dumbest idea i have ever heard", return_tensors="pt"), max_new_tokens=64)
print(tok.decode(out[0], skip_special_tokens=True))
```

## Repository structure

```
repairdetox/          corpus construction
  prompts.py            generator and critic prompts, feedback messages (Appendix A)
  run_corpus.py         generator + critics + feedback loop for Davidson, Jigsaw and Reddit
  combine.py            merges the three runs, cleans the rewrites, removes duplicate inputs
finetune/
  finetune_bart.py      BART-base / BART-large on the released splits (training, model selection, evaluation),
                        including the training-data experiments of Table 10
evaluation/
  evaluate_benchmarks.py      ACC / SIM / FL / J (+ BLEU, BERTScore) on the six test sets
  llm_prompt_baselines.py     six prompted LLMs, zero-shot and with k = 6 retrieved examples
  run_baselines.py            ParaDeHate (BART-large) and DetoxLLM-7B baselines
  significance.py             paired bootstrap tests of the main tables
experiments/
  k_sweep/k_sweep.py          single-pass sweep over the number of retrieved examples k
  model_sweep/model_sweep.py  generator x critic sweep (36 combinations)
  ablation/ablation.py        ablation of the pipeline on the 500-input sample
  ablation/controls.py        control runs: independent drafts, generic feedback
  critic_check/               critics vs. external classifiers and vs. human-verified ParaDetox pairs
  data_effect/repair_implicit_check.py  implicit toxicity of the rejected first drafts (Section 5.4)
figures/
  fig_k_sweep.py              Figure 2
  fig_attempt_flow.py         Figure 3
  fig_acc_sim_tradeoff.py     Figure 4
  fig_critic_check.py         Figure 5
  log_analysis.py             statistics from the attempt logs
human_evaluation/
  guidelines.md               rating guidelines of the human evaluation (Appendix E)
data/
  preprocessing/              scripts that rebuild the input pool from the original datasets
  sources/reddit_kept_ids.csv IDs of the Reddit comments kept after the LLaMA filter
  paradetox/paradetox_train_dedup.csv  ParaDetox training pairs (retrieval examples)
  dev/dev500_seed42.csv       500-input sample of the ablation study
  dev/validation_300_sweep.csv  300-input development set of the k-sweep and the model sweep
  results/                    k-sweep summary and critic-check samples (Figure 5, Table 11)
```

## Setup

```bash
conda create -n repairdetox python=3.10 -y && conda activate repairdetox
pip install -r requirements.txt
hf auth login                      # needed for the gated corpus
# Wieting similarity model (content similarity, SIM)
git clone https://github.com/s-nlp/detox third_party/detox
ln -s detox/emnlp2021 third_party/emnlp2021     # then download the SIM model as described in that repository
```

All scripts are run from the repository root. Generation uses vLLM on one GPU (an 80 GB A100 was used);
fine-tuning and evaluation fit on smaller GPUs.

### Original datasets and benchmarks

The original datasets are not included in this repository. Download them from their sources and rebuild the
input pool with the scripts in `data/preprocessing/` (see `data/preprocessing/README.md`):

| Dataset | Source |
|---|---|
| Jigsaw Unintended Bias in Toxicity Classification | Kaggle (CC0) |
| Davidson et al. (2017) | https://github.com/t-davidson/hate-speech-and-offensive-language (MIT) |
| Reddit, Qian et al. (2019) | https://github.com/jing-qian/A-Benchmark-Dataset-for-Learning-to-Intervene-in-Online-Hate-Speech |

The benchmark test sets are not included either:

| File (expected path) | Source |
|---|---|
| `data/benchmarks/appdia_test.tsv`, `detoxllm_test.csv`, `magr_test.csv`, `sbf_test.csv`, `dynahate_test.csv` | the test sets of APPDIA, DetoxLLM, MAgr, SBF and DynaHate |
| `data/benchmarks/paradetox_test.txt` (+ `paradetox_test_refs.tsv`) | **not public**: available from the ParaDetox authors on request. Without it, the ParaDetox test set is skipped and everything else runs. |

## Reproducing the paper

### Fine-tuning on the released splits (Tables 6 and 7)

```bash
# three seeds per model
python finetune/finetune_bart.py --size large --seed 42
python finetune/finetune_bart.py --size large --seed 43
python finetune/finetune_bart.py --size large --seed 44
python finetune/finetune_bart.py --size base  --seed 42
python finetune/finetune_bart.py --size base  --seed 43
python finetune/finetune_bart.py --size base  --seed 44

python finetune/finetune_bart.py --summarize       # mean ± std over the seeds
```

Options of `finetune_bart.py`:

| Option | Meaning |
|---|---|
| `--size base / large` | BART-base or BART-large |
| `--seed N` | training seed (the data split does not change) |
| `--train_set NAME` | training data of Table 10 (see below); validation and test stay the same |
| `--train_fraction F` | train on share F (e.g. 0.25) of the train split; validation and test stay the same |
| `--splits PATH` | local folder with `train.csv`, `val.csv`, `test.csv` instead of Hugging Face |
| `--rebuild_splits` | rebuild the splits from a corpus CSV (`--data`) instead of using the released splits |
| `--data_only` | load the data, print the counts and stop |

### Training-data experiments (Table 10)

All runs use BART-base and the same validation and test splits; subsets are drawn with seed 42.

```bash
# feedback loop
python finetune/finetune_bart.py --size base --train_set first_attempt_only        # without loop (attempt-1 pairs)
python finetune/finetune_bart.py --size base --train_set repaired_only             # recovered pairs only
python finetune/finetune_bart.py --size base --train_set first_attempt_same_size   # attempt-1 pairs, same number
# source and amount of data
python finetune/finetune_bart.py --size base --train_set same_size_paradetox       # human-written ParaDetox pairs
python finetune/finetune_bart.py --size base --train_set same_size_ours            # our pairs, same number
python finetune/finetune_bart.py --size base --train_fraction 0.25
python finetune/finetune_bart.py --size base --train_fraction 0.5
python finetune/finetune_bart.py --size base --train_fraction 0.75
```

### Evaluation and baselines

```bash
python evaluation/evaluate_benchmarks.py --all
python evaluation/evaluate_benchmarks.py --model s-nlp/bart-base-detox       # official ParaDetox model
python evaluation/llm_prompt_baselines.py
python evaluation/run_baselines.py
python evaluation/significance.py
```

### Analyses

```bash
python experiments/k_sweep/k_sweep.py                    # Figure 2, Table B.3
python experiments/model_sweep/model_sweep.py            # Table 3
python experiments/ablation/ablation.py                  # Table 12
python experiments/ablation/controls.py
python figures/log_analysis.py critics
python experiments/data_effect/repair_implicit_check.py
python experiments/critic_check/critic_toxigen_check.py  # Figure 5
python experiments/critic_check/critic_check_paradetox.py   # Table 11
```

### Building the corpus from scratch (optional)

First rebuild the input pool from the original datasets (`data/preprocessing/README.md`), then:

```bash
python -m repairdetox.run_corpus --dataset davidson --input data/sources/davidson_toxic_only_decoded.csv
python -m repairdetox.run_corpus --dataset jigsaw   --input data/sources/jigsaw_toxic_scored.csv
python -m repairdetox.run_corpus --dataset reddit   --input data/sources/qian2019_reddit_toxic_above_0.5.csv
python -m repairdetox.combine                     # -> data/corpus/combined_accepted.csv
```

Every generation step uses greedy decoding with seed 42; runs are resumable (finished chunks are skipped).

## License

Code: MIT. The corpus on Hugging Face is released under CC BY-NC-SA 4.0 for research use only; the toxic
inputs remain under the terms of their original datasets (Jigsaw, Davidson et al., Qian et al.).

## Citation

```bibtex
@misc{kanna2026repairdetox,
  title  = {RepairDetox: A Multi-Agent Iterative Refinement Framework with Critic Feedback for Text Detoxification},
  author = {Rajesh Kanna M R and Shalini Dangi and Bhavesh Agrawal and Ranveer Singh and Nagendra Kumar},
  year   = {2026},
  note   = {Under review},
  url    = {https://github.com/Rajeshkanna54321/RepairDetox}
}
```
