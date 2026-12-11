import numpy as np
import torch
import random
import json
import hashlib
import argparse
import csv
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

from bm25_baseline import load_json, product_text, query_text, DATA_DIR

MODEL_NAME = "facebook/contriever"
BATCH_SIZE = 16
MAX_LENGTH = 256
CUTOFFS = (10, 50, 100)


@torch.inference_mode()
def encode(texts, tokenizer, model, device, label, max_length=MAX_LENGTH):
    vectors = []

    for start in tqdm(range(0, len(texts), BATCH_SIZE), desc=label):
        batch = texts[start:start + BATCH_SIZE]
        inputs = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        ).to(device)

        token_vectors = model(**inputs).last_hidden_state
        mask = inputs["attention_mask"].unsqueeze(-1)
        pooled = (token_vectors * mask).sum(dim=1) / mask.sum(dim=1)
        vectors.append(pooled.cpu())

    return torch.cat(vectors)

def load_or_encode_catalog(
    item_ids, texts, tokenizer, model, device, model_key=MODEL_NAME,
    max_length=MAX_LENGTH,
):
    cache_key = hashlib.sha256()
    for value in (model_key, max_length, "mean_pooling", list(zip(item_ids, texts))):
        cache_key.update(json.dumps(value, ensure_ascii=False).encode("utf-8"))

    output_dir = DATA_DIR.parent / "outputs"
    output_dir.mkdir(exist_ok=True)
    cache_path = output_dir / f"contriever_catalog_{cache_key.hexdigest()[:16]}.pt"

    if cache_path.exists():
        print("Loading cached catalog embeddings", flush=True)
        return torch.load(cache_path, map_location="cpu", weights_only=True)

    vectors = encode(texts, tokenizer, model, device, "Encoding catalog", max_length=max_length)
    temp_path = cache_path.with_suffix(".tmp")
    torch.save(vectors, temp_path)
    temp_path.replace(cache_path)
    print(f"Saved catalog embeddings to {cache_path}", flush=True)
    return vectors

def write_submission(item_ids, catalog_vectors, tokenizer, model, device, student_id):
    test_queries = load_json("test_queries.json")
    test_vectors = encode(
        [query_text(row) for row in test_queries],
        tokenizer, model, device, "Encoding test queries",
    )

    output_path = DATA_DIR.parent / "outputs" / "dense" / f"{student_id}_final.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["query_id"] + [f"item_id_{rank}" for rank in range(1, 11)])

        for start in tqdm(range(0, len(test_queries), BATCH_SIZE), desc="Writing predictions"):
            end = start + BATCH_SIZE
            scores = test_vectors[start:end] @ catalog_vectors.T
            rankings = scores.topk(max(CUTOFFS), dim=1).indices[:, :10].tolist()

            for row, indices in zip(test_queries[start:end], rankings):
                writer.writerow([row["query_id"], *(item_ids[i] for i in indices)])

    print(f"Saved {len(test_queries):,} predictions to {output_path}")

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
    unseen_queries = [
        row for row in training_queries
        if row["query_id"] not in previous_ids
    ]
    sample = random.Random(43).sample(unseen_queries, 1000)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModel.from_pretrained(MODEL_NAME).to(device).eval()

    item_ids = [product["item_id"] for product in catalog]
    catalog_vectors = load_or_encode_catalog(item_ids, 
        [product_text(product) for product in catalog],
        tokenizer, model, device,
    )
    query_vectors = encode(
        [query_text(row) for row in sample],
        tokenizer, model, device, "Encoding queries",
    )

    hits = dict.fromkeys(CUTOFFS, 0)
    for start in tqdm(range(0, len(sample), BATCH_SIZE), desc="Ranking queries"):
        batch_vectors = query_vectors[start:start + BATCH_SIZE]
        scores = batch_vectors @ catalog_vectors.T
        ranked_indices = scores.topk(max(CUTOFFS), dim=1).indices.tolist()

        for row, indices in zip(sample[start:start + BATCH_SIZE], ranked_indices):
            predicted_ids = [item_ids[index] for index in indices]
            for k in CUTOFFS:
                hits[k] += row["item_id"] in predicted_ids[:k]

    for k, count in hits.items():
        print(f"Recall@{k}: {count}/{len(sample)} ({count / len(sample):.1%})")

    write_submission(
        item_ids, catalog_vectors, tokenizer, model, device, "20262R0136DATA30400_dense"
    )


if __name__ == "__main__":
    main()