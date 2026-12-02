# Dense MoE DistilBERT for binary toxic speech classification

Code and results for "Dense Mixture-of-Experts DistilBERT for Binary Toxic Speech Classification Across Explicit and Implicit Hate Corpora".

## Contents

| File | What it is |
|---|---|
| `original_pipeline.py` | Original training and evaluation code for the main DistilBERT and DistilBERT-MoE results (Table 2), run on Google Colab |
| `reviewer_round2_experiments.py` | Seed-controlled re-run (Section 5.6): data audit, TF-IDF + SVM baseline, all heads and control heads, freezing variants, per-class metrics, routing statistics, inference timing |
| `tost_analysis.py` | Reproduces every TOST value in Section 5.2 and Table 5 from the fold scores in Tables 3 and 4 (numpy and scipy only) |
| `results/runs.jsonl` | One line per trained model and fold (re-run) |
| `results/summary.json` | Means, standard deviations, per-class metrics, confusion matrices, routing statistics and paired TOST for the re-run |
| `results/data_audit.json` | Duplicate and near-duplicate counts and HatEval source splits |
| `results/environment.json` | Software versions and GPU of the re-run |
| `sample_ids_folds_Davidson.csv`, `sample_ids_folds_HatEval.csv` | Source identifier, label and fold of every sampled tweet |

## Data

- Davidson et al. (2017): https://github.com/t-davidson/hate-speech-and-offensive-language
- HatEval via TweetEval "hate": https://huggingface.co/datasets/cardiffnlp/tweet_eval

Both scripts download the data themselves. All sampling and fold assignment use seed 42.

## Reproducing

- `python tost_analysis.py` runs in seconds on any machine.
- `reviewer_round2_experiments.py` needs a GPU (about 5 hours on one NVIDIA T4). It saves after every run and can be restarted.
