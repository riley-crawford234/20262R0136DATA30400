# 20262R0136DATA30400: Which Product Are These Reviews About?

DATA304 (Big Data Analysis, Korea University) final project. Each query is five reviews of one
product. The system returns the 10 most likely product IDs from a 50,000-product catalog and is scored
by Recall@10.

**Final system:** a bi-encoder fine-tuned from `microsoft/mpnet-base` in two stages.

1. A list-wise contrastive loss with 63 in-batch negatives.
2. A second round that adds one hard negative mined by the stage-1 model.

Queries are read up to 512 wordpieces. On the 1,000-query validation split it scores 65.9% Recall@10.

## Testing in four steps

1. Run `git lfs install`, then `git clone` this repository. The course data comes with it.
2. Install the packages listed under Requirements.
3. Download `final_model_bundle.zip` from [Google Drive](https://drive.google.com/file/d/14MP1VW7Q86E0Pr505uDpDJtPbERTMJVl/view?usp=sharing) and unzip it in the repository root.
4. Run `bash run_pipeline.sh`. With the model from step 3 in place, it skips training, prints the
   validation Recall@10 (65.9%), and writes the Kaggle CSV to
   `outputs/mpnet_base_hard_submission/2026952048_final.csv` (about 20 minutes, measured on a fresh clone).
   Without the model, the same script trains everything from scratch first (about 4.5 hours).

## Requirements

- Python 3.11, PyTorch 2.10.0 (CUDA 12.8), transformers 5.27.0, numpy 2.0.1, tqdm 4.70.1, rank_bm25 0.2.2
- An NVIDIA GPU. A 4 GB laptop GPU works. The full pipeline took about 4.5 hours on an RTX 3050 Ti.

```
pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
pip install transformers==5.27.0 numpy==2.0.1 tqdm==4.70.1 rank_bm25==0.2.2
```

## Data

The three course files are in `data/`, stored with Git LFS because they are large. Install Git LFS
(`git lfs install`, once per machine) **before** cloning, otherwise `data/` holds small pointer files
instead of the data. In an existing clone, `git lfs pull` fetches them.

```
data/catalog.json        50,000 products (item_id, title, store, features, description, ...)
data/train_gold.json     20,000 labeled queries (five reviews + correct item_id)
data/test_queries.json   19,858 test queries
```

## Quick check (no training, about 20 minutes)

Training takes about 4.5 hours, so the trained model is provided. Download `final_model_bundle.zip`
(592 MB) from Google Drive: https://drive.google.com/file/d/14MP1VW7Q86E0Pr505uDpDJtPbERTMJVl/view?usp=sharing

It contains:

- the final checkpoint, `outputs/mpnet_base_hard/epoch_2/`
- its precomputed catalog vectors, `outputs/mpnet_ltr_store_catalog_7b60cf7255c2bb41.pt`

Unzip it in the repository root. The paths inside the zip already start with `outputs/`. Then run:

```
bash run_pipeline.sh
```

It detects the downloaded checkpoint, skips training, and runs validation and the CSV export
(about 20 minutes in total, measured on a fresh clone). Or run the two steps one at a time:

| Command | What it does | Time on an RTX 3050 Ti laptop GPU |
|---|---|---|
| `python train_mpnet_hard.py` | Validation on the 1,000-query split: prints Recall@10 65.9%, @50 88.4%, @100 94.8% | 1.6 min (measured) |
| `python train_mpnet_hard.py --submit` | Writes `outputs/mpnet_base_hard_submission/2026952048_final.csv` | 13 min (measured) |

Neither command trains when the checkpoint is present.

- **Catalog vectors:** they are reused only if the checkpoint and catalog are byte-identical, since the cache key is a SHA-256 hash of both. Otherwise they are recomputed, which takes about 20 more minutes.
- **Checkpoint hash:** SHA-256 of `model.safetensors` is `078b6834cb26220acb99fc86be5d7933501b0e85b731118bc9c6ba08364c40a1`.
- **Submitted CSV:** my submission is also in `submission/2026952048_final.csv`, so the output can be compared with it.

## Reproduce from scratch (about 4.5 hours)

Linux/macOS: `bash run_pipeline.sh`. Windows: `powershell -ExecutionPolicy Bypass -File run_pipeline.ps1`.
`run_pipeline.sh` trains only when no checkpoint is present in `outputs/mpnet_base_hard/epoch_2/`,
so to retrain from scratch, do not unzip the model bundle.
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

## Validation results (1,000 queries)

| System | R@10 | R@50 | R@100 |
|---|---|---|---|
| BM25, title + features (`bm25_baseline.py`) | 13.2 | 29.4 | 35.8 |
| MPNet-base, stage 1 | 58.6 | 83.9 | 92.3 |
| MPNet-base, stage 2, 384-wordpiece queries | 64.5 | 86.3 | 93.5 |
| **MPNet-base, stage 2, 512-wordpiece queries (final)** | **65.9** | **88.4** | **94.8** |

Earlier experiments used other checkpoints, which I excluded or kept for comparison only. See the report for details.

- **GTE-ModernBERT and all-mpnet-base-v2:** excluded, because both were trained on Amazon QA pairs.
- **Contriever:** comparison only.
- **Their scripts:** `train_ltr.py`, `train_ltr_512.py`, `train_gte.py`, `gte_baseline.py`, `hybrid_retrieval.py`, `fusion.py` and `train_reranker.py` (an unfinished cross-encoder) are kept for the record.

## Model eligibility

The final model starts from `microsoft/mpnet-base`, which only had general masked and permuted
language-model pretraining (no Amazon data, no QA or retrieval fine-tuning):

- Hugging Face page: https://huggingface.co/microsoft/mpnet-base
- Official paper (pretraining data in Section 4): https://arxiv.org/abs/2004.09297
- Official code: https://github.com/microsoft/MPNet

I first built the model on `sentence-transformers/all-mpnet-base-v2`. Its model card does not
mention Amazon data, but I noticed that its official training configuration lists Amazon QA pairs
(`amazon-qa-train-pairs.jsonl.gz`):
https://huggingface.co/sentence-transformers/all-mpnet-base-v2/blob/main/data_config.json
The course does not allow checkpoints trained on Amazon data for QA or retrieval, so I retrained
both stages from `microsoft/mpnet-base`. The final submission uses only that model.

## Files

- `bm25_baseline.py`: data loading, BM25 baseline
- `dense_baseline.py`: encoding and cached catalog vectors
- `train_mpnet.py`, `train_mpnet_hard.py`: the final two training stages
- `submission/2026952048_final.csv`: the submitted Kaggle predictions (query and product IDs only)
- `run_pipeline.sh`, `run_pipeline.ps1`: run every training step in order

## Data privacy

No script prints review text. Only counts, losses and Recall@K are printed. The project makes no generative API calls.
