import argparse
import csv
import hashlib
import random

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

from bm25_baseline import DATA_DIR, load_json, query_text
from gte_baseline import (
    BATCH_SIZE,
    CUTOFFS,
    MODEL_NAME,
    encode,
    load_or_encode_catalog,
)
from train_ltr import validation_sample
from train_ltr_512 import dense_product_text, training_pairs

QUERY_MAX_LENGTH = 1024
CATALOG_MAX_LENGTH = 512
TRAIN_BATCH_SIZE = 4
LEARNING_RATE = 1e-5
TEMPERATURE = 0.05
TOP_K = 10

OUTPUTS_DIR = DATA_DIR.parent / "outputs"
CHECKPOINT_DIR = OUTPUTS_DIR / "gte_ltr_4k"
SUBMISSION_PATH = OUTPUTS_DIR / "gte_ltr" / "20262R0136DATA30400_2026952048.csv"


def embed_training_batch(texts, tokenizer, model, device, max_length):
    inputs = tokenizer(
        list(texts),
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    ).to(device)

    cls_vectors = model(**inputs).last_hidden_state[:, 0]
    return F.normalize(cls_vectors.float(), dim=1)


def train_one_epoch(pairs, tokenizer, model, device):
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    use_cuda = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)

    batches = range(0, len(pairs) - 1, TRAIN_BATCH_SIZE)
    progress = tqdm(batches, desc="Fine-tuning GTE")

    for start in progress:
        batch = pairs[start:start + TRAIN_BATCH_SIZE]
        queries, products = zip(*batch)
        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(
            device_type=device.type, dtype=torch.float16, enabled=use_cuda
        ):
            query_vectors = embed_training_batch(
                queries, tokenizer, model, device, QUERY_MAX_LENGTH
            )
            product_vectors = embed_training_batch(
                products, tokenizer, model, device, CATALOG_MAX_LENGTH
            )

        # Product i is the correct match for query i.
        logits = (query_vectors @ product_vectors.T) / TEMPERATURE
        targets = torch.arange(len(batch), device=device)
        loss = F.cross_entropy(logits, targets)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        progress.set_postfix(loss=f"{loss.item():.3f}")


def catalog_embeddings(item_ids, catalog_texts, tokenizer, model, device):
    model.eval()

    with (CHECKPOINT_DIR / "model.safetensors").open("rb") as weights:
        checkpoint_hash = hashlib.file_digest(weights, "sha256").hexdigest()

    return load_or_encode_catalog(
        item_ids,
        catalog_texts,
        tokenizer,
        model,
        device,
        model_key=f"fine-tuned-gte:{checkpoint_hash}",
        max_length=CATALOG_MAX_LENGTH,
    )


def evaluate(item_ids, catalog_vectors, validation, tokenizer, model, device):
    query_vectors = encode(
        [query_text(row) for row in validation],
        tokenizer,
        model,
        device,
        "Encoding validation queries",
        max_length=QUERY_MAX_LENGTH,
    )

    item_positions = {item_id: index for index, item_id in enumerate(item_ids)}
    hits = dict.fromkeys(CUTOFFS, 0)

    batches = range(0, len(validation), BATCH_SIZE)
    for start in tqdm(batches, desc="Ranking validation queries"):
        end = start + BATCH_SIZE
        scores = query_vectors[start:end] @ catalog_vectors.T
        rankings = scores.topk(max(CUTOFFS), dim=1).indices.tolist()

        for row, ranking in zip(validation[start:end], rankings, strict=True):
            correct = item_positions[row["item_id"]]
            for cutoff in CUTOFFS:
                hits[cutoff] += correct in ranking[:cutoff]

    for cutoff, count in hits.items():
        print(f"Recall@{cutoff}: {count}/{len(validation)} ({count / len(validation):.1%})")


def write_submission(item_ids, catalog_vectors, tokenizer, model, device):
    test_queries = load_json("test_queries.json")
    query_ids = [row["query_id"] for row in test_queries]

    if len(query_ids) != 19_858 or len(set(query_ids)) != 19_858:
        raise ValueError("Expected 19,858 unique test query IDs.")

    test_vectors = encode(
        [query_text(row) for row in test_queries],
        tokenizer,
        model,
        device,
        "Encoding test queries",
        max_length=QUERY_MAX_LENGTH,
    )

    SUBMISSION_PATH.parent.mkdir(parents=True, exist_ok=True)
    temp_path = SUBMISSION_PATH.with_suffix(".tmp")

    with temp_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(
            ["query_id"] + [f"item_id_{rank}" for rank in range(1, TOP_K + 1)]
        )

        batches = range(0, len(query_ids), BATCH_SIZE)
        for start in tqdm(batches, desc="Writing predictions"):
            end = start + BATCH_SIZE
            scores = test_vectors[start:end] @ catalog_vectors.T
            rankings = scores.topk(max(CUTOFFS), dim=1).indices[:, :TOP_K].tolist()

            for query_id, ranking in zip(query_ids[start:end], rankings, strict=True):
                writer.writerow([query_id, *(item_ids[index] for index in ranking)])

    temp_path.replace(SUBMISSION_PATH)
    print(f"Saved {len(query_ids):,} predictions to {SUBMISSION_PATH}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--submit",
        action="store_true",
        help="Export Kaggle predictions from the saved checkpoint.",
    )
    args = parser.parse_args()

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)

    weights_path = CHECKPOINT_DIR / "model.safetensors"
    has_checkpoint = weights_path.is_file()
    if args.submit and not has_checkpoint:
        raise FileNotFoundError(f"Missing trained checkpoint: {weights_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running on {device}", flush=True)

    catalog = load_json("catalog.json")
    item_ids = [product["item_id"] for product in catalog]
    catalog_texts = [dense_product_text(product) for product in catalog]

    if args.submit:
        if len(item_ids) != 50_000 or len(set(item_ids)) != 50_000:
            raise ValueError("Expected 50,000 unique catalog item IDs.")
    else:
        labeled_queries = load_json("train_gold.json")
        validation = validation_sample(labeled_queries)

    if has_checkpoint:
        print(f"Loading saved checkpoint from {CHECKPOINT_DIR}", flush=True)
        tokenizer = AutoTokenizer.from_pretrained(CHECKPOINT_DIR)
        model = AutoModel.from_pretrained(CHECKPOINT_DIR).to(device)
    else:
        catalog_text_by_id = dict(zip(item_ids, catalog_texts))
        pairs = training_pairs(labeled_queries, validation, catalog_text_by_id)
        print(f"Training pairs: {len(pairs):,}", flush=True)

        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        model = AutoModel.from_pretrained(MODEL_NAME, dtype=torch.float32).to(device)
        model.gradient_checkpointing_enable()
        train_one_epoch(pairs, tokenizer, model, device)

        CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
        tokenizer.save_pretrained(CHECKPOINT_DIR)
        model.save_pretrained(CHECKPOINT_DIR)
        print(f"Saved checkpoint to {CHECKPOINT_DIR}", flush=True)

    catalog_vectors = catalog_embeddings(
        item_ids, catalog_texts, tokenizer, model, device
    )

    if args.submit:
        write_submission(item_ids, catalog_vectors, tokenizer, model, device)
    else:
        evaluate(item_ids, catalog_vectors, validation, tokenizer, model, device)


if __name__ == "__main__":
    main()