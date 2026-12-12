import hashlib
import random

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

from bm25_baseline import DATA_DIR, load_json, product_text, query_text
from dense_baseline import BATCH_SIZE, MAX_LENGTH, encode, load_or_encode_catalog
from train_ltr import CHECKPOINT_DIR, validation_sample

TRAIN_QUERY_COUNT = 1000
PAIR_BATCH_SIZE = 8
SHORTLIST_SIZE = 20
NEGATIVE_POOL_SIZE = 100
RERANKER_DIR = DATA_DIR.parent / "outputs" / "contriever_reranker"


def retrieve_candidates(query_vectors, catalog_vectors, top_k):
    rankings = []
    for start in range(0, len(query_vectors), BATCH_SIZE):
        scores = query_vectors[start:start + BATCH_SIZE] @ catalog_vectors.T
        rankings.extend(scores.topk(top_k, dim=1).indices.tolist())
    return rankings


def pair_logits(queries, products, tokenizer, model, device):
    # Pass query and product as one paired input to the cross-encoder.
    inputs = tokenizer(
        list(queries),
        list(products),
        padding=True,
        truncation=True,
        max_length=MAX_LENGTH,
        return_tensors="pt",
    ).to(device)
    return model(**inputs).logits.squeeze(-1)


def train_reranker(pairs, tokenizer, model, device):
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
    use_cuda = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)

    batches = range(0, len(pairs), PAIR_BATCH_SIZE)
    progress = tqdm(batches, desc="Training cross-encoder")
    for start in progress:
        queries, products, labels = zip(*pairs[start:start + PAIR_BATCH_SIZE])
        targets = torch.tensor(labels, dtype=torch.float32, device=device)
        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(
            device_type=device.type, dtype=torch.float16, enabled=use_cuda
        ):
            logits = pair_logits(queries, products, tokenizer, model, device)
            loss = F.binary_cross_entropy_with_logits(logits, targets)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        progress.set_postfix(loss=f"{loss.item():.3f}")


@torch.inference_mode()
def rerank(query, candidates, catalog_texts, tokenizer, model, device):
    scores = []
    for start in range(0, len(candidates), PAIR_BATCH_SIZE):
        batch = candidates[start:start + PAIR_BATCH_SIZE]
        products = [catalog_texts[index] for index in batch]
        logits = pair_logits([query] * len(batch), products, tokenizer, model, device)
        scores.extend(logits.tolist())

    return [
        index
        for index, _ in sorted(
            zip(candidates, scores), key=lambda pair: pair[1], reverse=True
        )
    ]


def main():
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running on {device}", flush=True)

    catalog = load_json("catalog.json")
    labeled_queries = load_json("train_gold.json")
    validation = validation_sample(labeled_queries)
    validation_products = {row["item_id"] for row in validation}

    eligible = [
        row for row in labeled_queries if row["item_id"] not in validation_products
    ]
    training = random.Random(44).sample(eligible, TRAIN_QUERY_COUNT)

    item_ids = [product["item_id"] for product in catalog]
    positions = {item_id: i for i, item_id in enumerate(item_ids)}
    catalog_texts = [product_text(product) for product in catalog]
    training_texts = [query_text(row) for row in training]
    validation_texts = [query_text(row) for row in validation]

    # Stage 1: retrieve candidates with the saved fine-tuned bi-encoder.
    with (CHECKPOINT_DIR / "model.safetensors").open("rb") as weights:
        checkpoint_hash = hashlib.file_digest(weights, "sha256").hexdigest()

    tokenizer = AutoTokenizer.from_pretrained(CHECKPOINT_DIR)
    retriever = AutoModel.from_pretrained(CHECKPOINT_DIR).to(device).eval()
    catalog_vectors = load_or_encode_catalog(
        item_ids, catalog_texts, tokenizer, retriever, device,
        model_key=f"fine-tuned-contriever:{checkpoint_hash}",
    )
    training_vectors = encode(
        training_texts, tokenizer, retriever, device, "Encoding training queries"
    )
    validation_vectors = encode(
        validation_texts, tokenizer, retriever, device, "Encoding validation queries"
    )
    training_rankings = retrieve_candidates(
        training_vectors, catalog_vectors, NEGATIVE_POOL_SIZE
    )
    validation_rankings = retrieve_candidates(
        validation_vectors, catalog_vectors, SHORTLIST_SIZE
    )
    del retriever, catalog_vectors, training_vectors, validation_vectors

    pairs = []
    for row, text, candidates in zip(training, training_texts, training_rankings):
        correct_id = row["item_id"]
        negative = next(
            (
                index for index in candidates
                if item_ids[index] != correct_id
                and item_ids[index] not in validation_products
            ),
            None,
        )
        if negative is not None:
            pairs.append((text, catalog_texts[positions[correct_id]], 1.0))
            pairs.append((text, catalog_texts[negative], 0.0))

    if not pairs:
        raise RuntimeError("No training pairs could be built.")
    random.Random(45).shuffle(pairs)
    print(f"Training on {len(pairs):,} query-product pairs", flush=True)

    # Stage 2: train a joint query-product scorer.
    model = AutoModelForSequenceClassification.from_pretrained(
        CHECKPOINT_DIR, num_labels=1
    ).to(device)
    model.gradient_checkpointing_enable()
    train_reranker(pairs, tokenizer, model, device)

    model.save_pretrained(RERANKER_DIR)
    tokenizer.save_pretrained(RERANKER_DIR)
    model.eval()

    dense_hits = candidate_hits = reranked_hits = 0
    for row, text, candidates in tqdm(
        zip(validation, validation_texts, validation_rankings),
        total=len(validation),
        desc="Reranking validation queries",
    ):
        correct = positions[row["item_id"]]
        dense_hits += correct in candidates[:10]
        candidate_hits += correct in candidates
        ranking = rerank(text, candidates, catalog_texts, tokenizer, model, device)
        reranked_hits += correct in ranking[:10]

    total = len(validation)
    print(f"Dense Recall@10: {dense_hits}/{total} ({dense_hits / total:.1%})")
    print(f"Candidate Recall@20: {candidate_hits}/{total} ({candidate_hits / total:.1%})")
    print(f"Reranked Recall@10: {reranked_hits}/{total} ({reranked_hits / total:.1%})")


if __name__ == "__main__":
    main()