#!/usr/bin/env bash
# Reproduce the final Kaggle submission from microsoft/mpnet-base.
# Needs data/catalog.json, data/train_gold.json and data/test_queries.json.
# Each step prints only counts, losses and Recall@K, never review text.
#
# If the released checkpoint is unzipped into outputs/ (see README), training is
# skipped and this script only validates and writes the CSV (about 20 minutes, measured on a fresh clone).
# Otherwise it trains both stages first (about 4.5 hours on a 4 GB laptop GPU).
set -euo pipefail
PYTHON="${PYTHON:-python}"

if [ ! -f outputs/mpnet_base_hard/epoch_2/model.safetensors ]; then
    # 1. Fine-tune with in-batch negatives (3-epoch schedule), validate the epoch-2 checkpoint.
    "$PYTHON" train_mpnet.py --epoch 2
fi

# 2. Hard-negative round from the epoch-2 model (skipped if already trained); validate its epoch 2.
"$PYTHON" train_mpnet_hard.py

# 3. Write the Kaggle CSV: outputs/mpnet_base_hard_submission/2026952048_final.csv
"$PYTHON" train_mpnet_hard.py --submit

# Optional ablation: Kaggle CSV for the first-round model alone (needs stage 1 trained).
# "$PYTHON" train_mpnet.py --epoch 2 --submit
