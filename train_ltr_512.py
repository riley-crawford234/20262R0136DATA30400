import hashlib
import random

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

from bm25_baseline import DATA_DIR, load_json, product_text, query_text
from dense_baseline import (
    BATCH_SIZE,
    CUTOFFS,
    MAX_LENGTH,
    MODEL_NAME,
    encode,
    load_or_encode_catalog,
)
from train_ltr import validation_sample

TRAIN_EXAMPLES = 4000
TRAIN_BATCH_SIZE = 8
LEARNING_RATE = 2e-5
QUERY_MAX_LENGTH = 512
CHECKPOINT_DIR = DATA_DIR.parent / "outputs" / "contriever_ltr_512_desc"


def dense_product_text(product):
    description = product.get("description")
    parts = description if isinstance(description, list) else [description]
    extra = " ".join(part.strip() for part in parts if isinstance(part, str))
    return f"{product_text(product)} {extra}".strip()


def training_pairs(queries, validation, catalog_text_by_id):
    seen_products = {row["item_id"] for row in validation}
    shuffled = list(queries)
    random.Random(44).shuffle(shuffled)

    pairs = []
    for row in shuffled:
        item_id = row["item_id"]
        if item_id in seen_products:
            continue

        pairs.append((query_text(row), catalog_text_by_id[item_id]))
        seen_products.add(item_id)

        if len(pairs) == TRAIN_EXAMPLES:
            break

    if len(pairs) != TRAIN_EXAMPLES:
        raise ValueError(f"Expected {TRAIN_EXAMPLES:,} training pairs, got {len(pairs):,}.")

    return pairs


def embed_training_batch(texts, tokenizer, model, device, max_length=MAX_LENGTH):
    inputs = tokenizer(
        list(texts),
        padding=True,
        truncation=True,
        max_length=max_length,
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

    batches = range(0, len(pairs), TRAIN_BATCH_SIZE)
    progress = tqdm(batches, desc="Fine-tuning Contriever")

    for start in progress:
        batch = pairs[start:start + TRAIN_BATCH_SIZE]
        queries, products = zip(*batch)
        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(
            device_type=device.type, dtype=torch.float16, enabled=use_cuda
        ):
            query_vectors = embed_training_batch(
                queries, tokenizer, model, device, max_length=QUERY_MAX_LENGTH
            )
            product_vectors = embed_training_batch(products, tokenizer, model, device)
            scores = query_vectors.float() @ product_vectors.float().T

            # The matching product for query i is in column i.
            targets = torch.arange(len(batch), device=device)
            loss = F.cross_entropy(scores, targets)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        progress.set_postfix(loss=f"{loss.item():.3f}")


def evaluate(item_ids, catalog_texts, validation, tokenizer, model, device):
    model.eval()

    with (CHECKPOINT_DIR / "model.safetensors").open("rb") as weights:
        checkpoint_hash = hashlib.file_digest(weights, "sha256").hexdigest()

    catalog_vectors = load_or_encode_catalog(
        item_ids,
        catalog_texts,
        tokenizer,
        model,
        device,
        model_key=f"fine-tuned-contriever:{checkpoint_hash}",
    )

    query_vectors = encode(
        [query_text(row) for row in validation],
        tokenizer,
        model,
        device,
        "Encoding validation queries (512 tokens)",
        max_length=QUERY_MAX_LENGTH,
    )

    item_positions = {item_id: index for index, item_id in enumerate(item_ids)}
    hits = dict.fromkeys(CUTOFFS, 0)

    batches = range(0, len(validation), BATCH_SIZE)
    for start in tqdm(batches, desc="Ranking validation queries"):
        end = start + BATCH_SIZE
        scores = query_vectors[start:end] @ catalog_vectors.T
        rankings = scores.topk(max(CUTOFFS), dim=1).indices.tolist()

        for row, ranking in zip(validation[start:end], rankings):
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
    print(f"Running on {device}", flush=True)

    catalog = load_json("catalog.json")
    queries = load_json("train_gold.json")
    validation = validation_sample(queries)

    item_ids = [product["item_id"] for product in catalog]
    catalog_texts = [dense_product_text(product) for product in catalog]

    if (CHECKPOINT_DIR / "model.safetensors").is_file():
        print(f"Loading saved checkpoint from {CHECKPOINT_DIR}", flush=True)
        tokenizer = AutoTokenizer.from_pretrained(CHECKPOINT_DIR)
        model = AutoModel.from_pretrained(CHECKPOINT_DIR).to(device)
    else:
        catalog_text_by_id = dict(zip(item_ids, catalog_texts))
        pairs = training_pairs(queries, validation, catalog_text_by_id)
        print(f"Training pairs: {len(pairs):,}", flush=True)

        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        model = AutoModel.from_pretrained(MODEL_NAME).to(device)
        model.gradient_checkpointing_enable()
        train_one_epoch(pairs, tokenizer, model, device)

        CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(CHECKPOINT_DIR)
        tokenizer.save_pretrained(CHECKPOINT_DIR)
        print(f"Saved checkpoint to {CHECKPOINT_DIR}", flush=True)

    evaluate(item_ids, catalog_texts, validation, tokenizer, model, device)


if __name__ == "__main__":
    main()