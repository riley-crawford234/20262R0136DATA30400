#!/usr/bin/env bash
# Reproduce the final Kaggle submission from microsoft/mpnet-base.
# Needs data/catalog.json, data/train_gold.json and data/test_queries.json.
# Each step prints only counts, losses and Recall@K, never review text.
set -euo pipefail
PYTHON="${PYTHON:-python}"

# 1. Fine-tune with in-batch negatives (3-epoch schedule), validate the epoch-2 checkpoint.
"$PYTHON" train_mpnet.py --epoch 2

# 2. Second round with hard negatives mined by the epoch-2 model; validate its epoch 2.
"$PYTHON" train_mpnet_hard.py

# 3. Write the Kaggle CSV: outputs/mpnet_base_hard_submission/2026952048_final.csv
"$PYTHON" train_mpnet_hard.py --submit

# Optional ablation: Kaggle CSV for the first-round model alone.
# "$PYTHON" train_mpnet.py --epoch 2 --submit
