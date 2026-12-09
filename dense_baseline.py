import numpy as np
import torch
import random
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

from bm25_baseline import load_json, product_text, query_text

MODEL_NAME = "facebook/contriever"
BATCH_SIZE = 16
MAX_LENGTH = 256
CUTOFFS = (10, 50, 100)


@torch.inference_mode()
def encode(texts, tokenizer, model, device, label):
    vectors = []

    for start in tqdm(range(0, len(texts), BATCH_SIZE), desc=label):
        batch = texts[start:start + BATCH_SIZE]
        inputs = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=MAX_LENGTH,
            return_tensors="pt",
        ).to(device)

        token_vectors = model(**inputs).last_hidden_state
        mask = inputs["attention_mask"].unsqueeze(-1)
        pooled = (token_vectors * mask).sum(dim=1) / mask.sum(dim=1)
        vectors.append(pooled.cpu())

    return torch.cat(vectors)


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
    catalog_vectors = encode(
        [product_text(product) for product in catalog],
        tokenizer, model, device, "Encoding catalog",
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


if __name__ == "__main__":
    main()