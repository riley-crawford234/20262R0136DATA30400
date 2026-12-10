import random

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

from bm25_baseline import DATA_DIR, load_json, product_text, query_text
from dense_baseline import BATCH_SIZE, CUTOFFS, MAX_LENGTH, MODEL_NAME, encode

TRAIN_EXAMPLES = 8000
TRAIN_BATCH_SIZE = 8
LEARNING_RATE = 2e-5
CHECKPOINT_DIR = DATA_DIR.parent / "outputs" / "contriever_ltr_8000"


def validation_sample(queries):
    first_sample = random.Random(42).sample(queries, 100)
    first_ids = {row["query_id"] for row in first_sample}
    remaining = [row for row in queries if row["query_id"] not in first_ids]
    return random.Random(43).sample(remaining, 1000)


def training_pairs(queries, validation, catalog_by_id):
    validation_products = {row["item_id"] for row in validation}
    shuffled = list(queries)
    random.Random(44).shuffle(shuffled)

    # Use distinct products so a correct match cannot also be a negative.
    seen_products = set(validation_products)
    pairs = []
    for row in shuffled:
        item_id = row["item_id"]
        if item_id in seen_products:
            continue
        pairs.append((query_text(row), product_text(catalog_by_id[item_id])))
        seen_products.add(item_id)
        if len(pairs) == TRAIN_EXAMPLES:
            break

    return pairs


def embed_training_batch(texts, tokenizer, model, device):
    inputs = tokenizer(
        list(texts),
        padding=True,
        truncation=True,
        max_length=MAX_LENGTH,
        return_tensors="pt",
    ).to(device)
    token_vectors = model(**inputs).last_hidden_state
    mask = inputs["attention_mask"].unsqueeze(-1)
    return (token_vectors * mask).sum(dim=1) / mask.sum(dim=1)


def train_one_epoch(pairs, tokenizer, model, device):
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    use_cuda = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)

    batches = range(0, len(pairs) - 1, TRAIN_BATCH_SIZE)
    progress = tqdm(batches, desc="Fine-tuning Contriever")
    for start in progress:
        batch = pairs[start:start + TRAIN_BATCH_SIZE]
        query_texts, product_texts = zip(*batch)
        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_cuda):
            query_vectors = embed_training_batch(query_texts, tokenizer, model, device)
            product_vectors = embed_training_batch(product_texts, tokenizer, model, device)
            scores = query_vectors.float() @ product_vectors.float().T

            # The correct product for query i is in column i.
            targets = torch.arange(len(batch), device=device)
            loss = F.cross_entropy(scores, targets)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        progress.set_postfix(loss=f"{loss.item():.3f}")


def evaluate(catalog, validation, tokenizer, model, device):
    model.eval()
    item_positions = {product["item_id"]: i for i, product in enumerate(catalog)}
    catalog_vectors = encode(
        [product_text(product) for product in catalog],
        tokenizer, model, device, "Encoding catalog with fine-tuned model",
    )
    query_vectors = encode(
        [query_text(row) for row in validation],
        tokenizer, model, device, "Encoding validation queries",
    )

    hits = dict.fromkeys(CUTOFFS, 0)
    batches = range(0, len(validation), BATCH_SIZE)
    for start in tqdm(batches, desc="Ranking validation queries"):
        scores = query_vectors[start:start + BATCH_SIZE] @ catalog_vectors.T
        rankings = scores.topk(max(CUTOFFS), dim=1).indices.tolist()

        for row, ranking in zip(validation[start:start + BATCH_SIZE], rankings):
            correct = item_positions[row["item_id"]]
            for k in CUTOFFS:
                hits[k] += correct in ranking[:k]

    for k, count in hits.items():
        print(f"Recall@{k}: {count}/{len(validation)} ({count / len(validation):.1%})")


def main():
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on {device}", flush=True)

    catalog = load_json("catalog.json")
    queries = load_json("train_gold.json")
    validation = validation_sample(queries)
    catalog_by_id = {product["item_id"]: product for product in catalog}
    pairs = training_pairs(queries, validation, catalog_by_id)
    print(f"Training pairs: {len(pairs):,}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModel.from_pretrained(MODEL_NAME).to(device)
    model.gradient_checkpointing_enable()

    train_one_epoch(pairs, tokenizer, model, device)

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(CHECKPOINT_DIR)
    tokenizer.save_pretrained(CHECKPOINT_DIR)
    print(f"Saved fine-tuned model to {CHECKPOINT_DIR}", flush=True)

    evaluate(catalog, validation, tokenizer, model, device)


if __name__ == "__main__":
    main()