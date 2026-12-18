# 20262R0136DATA30400: Which Product Are These Reviews About?

DATA304 (Big Data Analysis, Korea University) final project. Each query is five reviews of one
product. The system returns the 10 most likely product IDs from a 50,000-product catalog and is scored
by Recall@10.

**Final system:** a bi-encoder fine-tuned from `microsoft/mpnet-base` in two stages.

1. A list-wise contrastive loss with 63 in-batch negatives.
2. A second round that adds one hard negative mined by the stage-1 model.

Queries are read up to 512 wordpieces. On the 1,000-query validation split it scores 65.9% Recall@10.

## Requirements

- Python 3.11, PyTorch 2.10.0 (CUDA 12.8), transformers 5.27.0, numpy 2.0.1, tqdm 4.70.1, rank_bm25 0.2.2
- An NVIDIA GPU. A 4 GB laptop GPU works. The full pipeline took about 4.5 hours on an RTX 3050 Ti.

```
pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
pip install transformers==5.27.0 numpy==2.0.1 tqdm==4.70.1 rank_bm25==0.2.2
```

## Data

The data is not in this repository. Put the three course files in `data/`:

```
data/catalog.json        50,000 products (item_id, title, store, features, description, ...)
data/train_gold.json     20,000 labeled queries (five reviews + correct item_id)
data/test_queries.json   19,858 test queries
```

## Reproduce the final submission

Linux/macOS: `bash run_pipeline.sh`. Windows: `powershell -ExecutionPolicy Bypass -File run_pipeline.ps1`.
The Windows script retries a step after a crash and logs to `outputs/logs/mpnet_base_pipeline.log`.

The steps, which you can also run one at a time:

| Step | Command | Output |
|---|---|---|
| 1. Stage 1, in-batch negatives (3-epoch schedule) + validation of epoch 2 | `python train_mpnet.py --epoch 2` | `outputs/mpnet_base_ltr/epoch_{1,2,3}` |
| 2. Stage 2, hard negatives from the epoch-2 model (2 epochs) + validation | `python train_mpnet_hard.py` | `outputs/mpnet_base_hard/epoch_{1,2}` |
| 3. Kaggle CSV of the final model | `python train_mpnet_hard.py --submit` | `outputs/mpnet_base_hard_submission/2026952048_final.csv` |
| (optional) Kaggle CSV of the stage-1 model | `python train_mpnet.py --epoch 2 --submit` | `outputs/mpnet_base_ltr_submission/2026952048_final.csv` |

Notes:

- **Interruptions:** training saves progress every 100 steps (`progress.pt`). Rerunning a command continues from the last save.
- **Catalog vectors:** cached in `outputs/` under a name derived from the model weights, so they are only computed once per model.
- **Fixed settings:** all seeds are fixed (42). The validation split comes from `validation_sample` in `train_ltr.py`.
- **Validation and the Kaggle CSV:** both call the same ranking function.

## Trained checkpoints

The final checkpoint (`outputs/mpnet_base_hard/epoch_2`, 438 MB) is too large for GitHub.
Download: **[LINK TO BE ADDED]**. Put it at `outputs/mpnet_base_hard/epoch_2`, then step 3 alone writes the CSV.

## Validation results (1,000 queries)

| System | R@10 | R@50 | R@100 |
|---|---|---|---|
| BM25, title + features (`bm25_baseline.py`) | 13.2 | 29.4 | 35.8 |
| MPNet-base, stage 1 | 58.6 | 83.9 | 92.3 |
| MPNet-base, stage 2, 384-wordpiece queries | 64.5 | 86.3 | 93.5 |
| **MPNet-base, stage 2, 512-wordpiece queries (final)** | **65.9** | **88.4** | **94.8** |

Earlier experiments used other checkpoints, which we excluded or kept for comparison only. See the report for details.

- **GTE-ModernBERT and all-mpnet-base-v2:** excluded, because both were trained on Amazon QA pairs.
- **Contriever:** comparison only.
- **Their scripts:** `train_ltr.py`, `train_ltr_512.py`, `train_gte.py`, `gte_baseline.py`, `hybrid_retrieval.py`, `fusion.py` and `train_reranker.py` (an unfinished cross-encoder) are kept for the record.

## Files

- `bm25_baseline.py`: data loading, BM25 baseline
- `dense_baseline.py`: encoding and cached catalog vectors
- `train_mpnet.py`, `train_mpnet_hard.py`: the final two training stages
- `report/`: LaTeX report (ACM acmsmall), compile `main.tex` with `references.bib`

## Data privacy

No script prints review text. Only counts, losses and Recall@K are printed. The project makes no generative API calls.
