# Data preparation

These scripts build the three toxic input pools used by RepairDetox
(Section 3.2 and Table 2 of the paper). Run them from the repository root;
all outputs are written to `data/sources/`.

| Script | Source | Output (input of `run_corpus.py`) | Unique texts |
|---|---|---|---|
| `prepare_jigsaw.py` | Jigsaw Unintended Bias in Toxicity Classification (Kaggle, `all_data.csv`) | `jigsaw_toxic_scored.csv` | 35,710 |
| `prepare_davidson.py` | Davidson et al. (2017), `labeled_data.csv` (downloaded automatically) | `davidson_toxic_only_decoded.csv` | 20,608 |
| `prepare_reddit.py` | Qian et al. (2019), `qian2019en_reddit.csv` | `qian2019_reddit_toxic_above_0.5.csv` | 6,192 |
| **Total** | | | **62,510** |

## Usage

```bash
# Jigsaw: download all_data.csv from Kaggle first
python data/preprocessing/prepare_jigsaw.py --raw path/to/all_data.csv

# Davidson: downloads labeled_data.csv from the official repository
python data/preprocessing/prepare_davidson.py

# Reddit: needs a GPU for the LLaMA and RoBERTa steps
python data/preprocessing/prepare_reddit.py --raw path/to/qian2019en_reddit.csv
# exact set used in the paper (skips the LLaMA step):
python data/preprocessing/prepare_reddit.py --raw path/to/qian2019en_reddit.csv \
    --kept-ids data/sources/reddit_kept_ids.csv
```

After the three scripts, run `build_input_pool.py`, which removes texts that
already occur in an earlier dataset (order: Davidson, Jigsaw, Reddit) and gives
the final counts above:

```bash
python data/preprocessing/build_input_pool.py --dir data/sources
```

Each script removes repeated texts at the end (`dedup_utils.py`: identical after decoding HTML entities, Unicode normalisation,
lowercasing and collapsing whitespace). Use `--keep-duplicates` to
skip this step.

## Notes

- The LLaMA-3.1-8B-Instruct step of `prepare_reddit.py` requires access to the
  gated model on Hugging Face (`huggingface-cli login`).
- The Davidson output keeps `davidson_index`, the row of each tweet in the
  original `labeled_data.csv`. In the released corpus, Davidson pairs contain
  this index instead of the tweet text.
- The source datasets are not redistributed here; download them from their
  original locations and follow their licences.
