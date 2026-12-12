import random
import hashlib

import numpy as np
import torch
from rank_bm25 import BM25Okapi
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

from bm25_baseline import (
    build_postings,
    load_json,
    product_text,
    query_text,
    score_query,
    tokenize,
    DATA_DIR,
)
from dense_baseline import (
    BATCH_SIZE,
    CUTOFFS,
    MODEL_NAME,
    encode,
    load_or_encode_catalog,
)


def fuse_rankings(dense_indices, bm25_indices, top_k):
    # Assignment 4, P4b Part A: weighted reciprocal rank fusion.
    scores = {}
    for ranking, weight in ((dense_indices, 0.9), (bm25_indices, 0.1)):
        for rank, index in enumerate(ranking, start=1):
            scores[index] = scores.get(index, 0.0) + weight / rank

    return sorted(scores, key=scores.__getitem__, reverse=True)[:top_k]


def main():
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Encoding on {device}", flush=True)

    catalog = load_json("catalog.json")
    training_queries = load_json("train_gold.json")

    previous_sample = random.Random(42).sample(training_queries, 100)
    previous_ids = {row["query_id"] for row in previous_sample}
    unseen = [row for row in training_queries if row["query_id"] not in previous_ids]
    sample = random.Random(43).sample(unseen, 1000)

    item_ids = [product["item_id"] for product in catalog]
    item_positions = {item_id: i for i, item_id in enumerate(item_ids)}
    catalog_texts = [product_text(product) for product in catalog]
    query_texts = [query_text(row) for row in sample]

    checkpoint = DATA_DIR.parent / "outputs" / "contriever_ltr"

    with (checkpoint / "model.safetensors").open("rb") as weights:
        checkpoint_hash = hashlib.file_digest(weights, "sha256").hexdigest()

    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    model = AutoModel.from_pretrained(checkpoint).to(device).eval()

    catalog_vectors = load_or_encode_catalog(
        item_ids, catalog_texts, tokenizer, model, device,
        model_key=f"fine-tuned-contriever:{checkpoint_hash}",
    )
    query_vectors = encode(query_texts, tokenizer, model, device, "Encoding queries", max_length=512)
    
    review_texts = [review["text"] for row in sample for review in row["reviews"]]
    review_vectors = encode(
        review_texts, tokenizer, model, device, "Encoding individual reviews"
    ).reshape(len(sample), 5, -1)

    bm25 = BM25Okapi([tokenize(text) for text in catalog_texts], k1=1.5, b=0.75)
    postings = build_postings(bm25)
    top_k = max(CUTOFFS)
    methods = ("BM25", "Dense", "Hybrid", "Review average", "Best review")
    hits = {method: dict.fromkeys(CUTOFFS, 0) for method in methods}
    bm25_only_at_100 = 0

    batches = range(0, len(sample), BATCH_SIZE)
    for start in tqdm(batches, desc="Comparing rankings"):
        dense_scores = query_vectors[start:start + BATCH_SIZE] @ catalog_vectors.T
        dense_batch = dense_scores.topk(top_k, dim=1).indices.tolist()
        review_scores = review_vectors[start:start + BATCH_SIZE] @ catalog_vectors.T
        average_batch = review_scores.mean(dim=1).topk(top_k, dim=1).indices.tolist()
        best_batch = review_scores.max(dim=1).values.topk(top_k, dim=1).indices.tolist()

        for offset, dense_indices in enumerate(dense_batch):
            query_index = start + offset
            correct = item_positions[sample[query_index]["item_id"]]

            bm25_scores = score_query(
                tokenize(query_texts[query_index]), postings, len(item_ids)
            )
            bm25_indices = np.argsort(-bm25_scores, kind="stable")[:top_k].tolist()
            hybrid_indices = fuse_rankings(dense_indices, bm25_indices, top_k)

            for method, ranking in (
                ("BM25", bm25_indices),
                ("Dense", dense_indices),
                ("Hybrid", hybrid_indices),
                ("Review average", average_batch[offset]),
                ("Best review", best_batch[offset]),
            ):
                for k in CUTOFFS:
                    hits[method][k] += correct in ranking[:k]

            bm25_only_at_100 += correct in bm25_indices and correct not in dense_indices

    for method, counts in hits.items():
        for k, count in counts.items():
            print(f"{method} Recall@{k}: {count}/{len(sample)} ({count / len(sample):.1%})")

    print(f"Correct products found only by BM25 in the top 100: {bm25_only_at_100}")


if __name__ == "__main__":
    main()