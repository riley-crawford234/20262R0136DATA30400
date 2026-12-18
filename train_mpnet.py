"""Fine-tune MPNet to match five joined reviews to their product.

Train, then validate:   python train_mpnet.py
Write the Kaggle CSV:   python train_mpnet.py --submit
Prints counts, losses and metrics only, never review text.
"""
import argparse
import csv
import hashlib
import random

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

from bm25_baseline import DATA_DIR, load_json, query_text
from dense_baseline import (
    BATCH_SIZE,
    CUTOFFS,
    MPNET_MAX_LENGTH,
    encode,
    load_or_encode_catalog,
)
from train_ltr import validation_sample
from train_ltr_512 import dense_product_text

# Masked/permuted language-model pretraining only (Song et al., 2020).
# sentence-transformers/all-mpnet-base-v2 is not used: its data_config.json
# includes Amazon QA pairs, which the course rules prohibit.
BASE_MODEL = "microsoft/mpnet-base"
EPOCHS = 3
TRAIN_BATCH_SIZE = 64  # each query sees 1 correct and 63 wrong products
CHUNK_SIZE = 4  # texts on the GPU at once; lower this if memory runs out
LEARNING_RATE = 2e-5
TEMPERATURE = 0.05
TOP_K = 10
SAVE_EVERY = 100  # training steps between progress saves (about 10 minutes)

OUTPUTS_DIR = DATA_DIR.parent / "outputs"
CHECKPOINT_DIR = OUTPUTS_DIR / "mpnet_base_ltr"
SUBMISSION_PATH = OUTPUTS_DIR / "mpnet_base_ltr_submission" / "2026952048_final.csv"


def product_text_with_store(product):
    """Put the store (often the brand) first so truncation cannot remove it."""
    store = product.get("store")
    store = store.strip() if isinstance(store, str) else ""
    return f"{store} {dense_product_text(product)}".strip()


def training_pairs(queries, validation, catalog_text_by_id):
    """One pair per product, with every validation product left out."""
    seen_products = {row["item_id"] for row in validation}
    shuffled = list(queries)
    random.Random(44).shuffle(shuffled)

    pairs = []
    for row in shuffled:
        if row["item_id"] not in seen_products:
            seen_products.add(row["item_id"])
            pairs.append((query_text(row), catalog_text_by_id[row["item_id"]]))
    return pairs


def embed(texts, tokenizer, model, device):
    """Same truncation, mean pooling and L2 normalization as encode()."""
    inputs = tokenizer(texts, padding=True, truncation=True,
                       max_length=MPNET_MAX_LENGTH, return_tensors="pt").to(device)
    with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
        token_vectors = model(**inputs).last_hidden_state
    mask = inputs["attention_mask"].unsqueeze(-1)
    pooled = (token_vectors.float() * mask).sum(dim=1) / mask.sum(dim=1)
    return F.normalize(pooled, dim=1)


def backward_in_chunks(queries, products, tokenizer, model, device, scaler):
    """Compute gradients for a large batch without holding it all in memory."""
    texts = list(queries) + list(products)
    chunks = [slice(i, i + CHUNK_SIZE) for i in range(0, len(texts), CHUNK_SIZE)]

    # Pass 1: get every vector without storing what backpropagation needs.
    with torch.no_grad():
        vectors = torch.cat([embed(texts[c], tokenizer, model, device) for c in chunks])

    # List-wise loss: product i is correct for query i, the others are negatives.
    vectors.requires_grad_()
    # Any products after the first len(queries) are extra wrong answers.
    scores = vectors[:len(queries)] @ vectors[len(queries):].T / TEMPERATURE
    loss = F.cross_entropy(scores, torch.arange(len(queries), device=device))
    loss.backward()  # gives the gradient of the loss for each vector

    # Pass 2: encode each chunk again and pass its gradient into the model.
    for c in chunks:
        chunk_vectors = embed(texts[c], tokenizer, model, device)
        scaler.scale((chunk_vectors * vectors.grad[c]).sum()).backward()
    return loss.item()


def save_progress(path, model, optimizer, scheduler, scaler, epoch, step):
    """Save everything needed to continue training after a crash."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_suffix(".tmp")  # a crash mid-save cannot leave half a file
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
                "epoch": epoch, "step": step}, temp_path)
    temp_path.replace(path)


def load_progress(path, model, optimizer, scheduler, scaler):
    """Return the (epoch, step) to start from: (1, 0) for a new run."""
    if not path.exists():
        return 1, 0
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    scaler.load_state_dict(state["scaler"])
    print(f"Continuing from epoch {state['epoch']}, step {state['step']}", flush=True)
    return state["epoch"], state["step"]


def train(pairs, tokenizer, model, device):
    # Dropout stays off so both passes produce identical vectors.
    model.eval()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    steps_per_epoch = len(pairs) // TRAIN_BATCH_SIZE
    total_steps = steps_per_epoch * EPOCHS
    scheduler = get_linear_schedule_with_warmup(optimizer, total_steps // 10, total_steps)

    progress_path = CHECKPOINT_DIR / "progress.pt"
    first_epoch, first_step = load_progress(progress_path, model, optimizer, scheduler, scaler)
    for epoch in range(first_epoch, EPOCHS + 1):
        # Shuffle a fresh copy for each epoch, so a restart sees the same order.
        order = list(pairs)
        random.Random(42 + epoch).shuffle(order)
        start_step = first_step if epoch == first_epoch else 0
        losses = []
        progress = tqdm(range(start_step, steps_per_epoch), desc=f"Epoch {epoch}/{EPOCHS}",
                        initial=start_step, total=steps_per_epoch)
        for step in progress:
            start = step * TRAIN_BATCH_SIZE
            queries, products = zip(*order[start:start + TRAIN_BATCH_SIZE])
            optimizer.zero_grad(set_to_none=True)
            losses.append(
                backward_in_chunks(queries, products, tokenizer, model, device, scaler)
            )
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            progress.set_postfix(loss=f"{losses[-1]:.3f}")
            if (step + 1) % SAVE_EVERY == 0:
                save_progress(progress_path, model, optimizer, scheduler, scaler,
                              epoch, step + 1)

        epoch_dir = CHECKPOINT_DIR / f"epoch_{epoch}"
        tokenizer.save_pretrained(epoch_dir)
        model.save_pretrained(epoch_dir)
        save_progress(progress_path, model, optimizer, scheduler, scaler, epoch + 1, 0)
        print(f"Epoch {epoch}: mean loss {np.mean(losses or [np.nan]):.3f}, "
              f"saved {epoch_dir.name}", flush=True)


def rank_products(texts, catalog_vectors, tokenizer, model, device, top_k,
                  query_max_length=MPNET_MAX_LENGTH):
    """The single ranking function used by both validation and the CSV export."""
    query_vectors = encode(texts, tokenizer, model, device, "Encoding queries",
                           max_length=query_max_length, normalize=True)
    rankings = []
    for start in range(0, len(texts), BATCH_SIZE):
        scores = query_vectors[start:start + BATCH_SIZE] @ catalog_vectors.T
        # Always take the same depth so ties are handled the same way.
        rankings.extend(scores.topk(max(CUTOFFS), dim=1).indices[:, :top_k].tolist())
    return rankings


def validate(validation, item_ids, catalog_vectors, tokenizer, model, device,
             query_max_length=MPNET_MAX_LENGTH):
    rankings = rank_products([query_text(row) for row in validation],
                             catalog_vectors, tokenizer, model, device, max(CUTOFFS),
                             query_max_length)
    for cutoff in CUTOFFS:
        hits = sum(row["item_id"] in [item_ids[i] for i in ranking[:cutoff]]
                   for row, ranking in zip(validation, rankings, strict=True))
        print(f"Recall@{cutoff}: {hits}/{len(validation)} ({hits / len(validation):.1%})")


def write_submission(item_ids, catalog_vectors, tokenizer, model, device,
                     output_path=SUBMISSION_PATH, query_max_length=MPNET_MAX_LENGTH):
    test_queries = load_json("test_queries.json")
    rankings = rank_products([query_text(row) for row in test_queries],
                             catalog_vectors, tokenizer, model, device, TOP_K,
                             query_max_length)
    rows = [[row["query_id"], *(item_ids[i] for i in ranking)]
            for row, ranking in zip(test_queries, rankings, strict=True)]

    if len({row[0] for row in rows}) != 19_858 or len(rows) != 19_858:
        raise ValueError("Expected 19,858 unique test query IDs.")
    if any(len(set(row[1:])) != TOP_K for row in rows):
        raise ValueError("Every query needs 10 distinct product IDs.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["query_id"] + [f"item_id_{k}" for k in range(1, TOP_K + 1)])
        writer.writerows(rows)
    print(f"Checked and saved {len(rows):,} predictions to {output_path}")


def load_model_and_catalog(epoch_dir, item_ids, catalog_texts, device):
    """Load a saved model and its catalog vectors, encoding them if not cached."""
    print(f"Using saved model {epoch_dir.parent.name}/{epoch_dir.name}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(epoch_dir)
    model = AutoModel.from_pretrained(epoch_dir, dtype=torch.float32).to(device).eval()

    # The weights' hash is part of the cache key, so old vectors are never reused.
    with (epoch_dir / "model.safetensors").open("rb") as weights:
        checkpoint_hash = hashlib.file_digest(weights, "sha256").hexdigest()
    catalog_vectors = load_or_encode_catalog(
        item_ids, catalog_texts, tokenizer, model, device,
        model_key=f"fine-tuned-mpnet:{checkpoint_hash}",
        max_length=MPNET_MAX_LENGTH, normalize=True, cache_prefix="mpnet_ltr_store_catalog",
    )
    return tokenizer, model, catalog_vectors


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--submit", action="store_true", help="Write the Kaggle CSV.")
    parser.add_argument("--epoch", type=int, choices=range(1, EPOCHS + 1), default=EPOCHS,
                        help="Which saved epoch to validate or submit.")
    args = parser.parse_args()

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running on {device}", flush=True)

    catalog = load_json("catalog.json")
    item_ids = [product["item_id"] for product in catalog]
    catalog_texts = [product_text_with_store(product) for product in catalog]
    training_queries = load_json("train_gold.json")
    validation = validation_sample(training_queries)

    epoch_dir = CHECKPOINT_DIR / f"epoch_{args.epoch}"
    if not (epoch_dir / "model.safetensors").is_file():
        if args.submit:
            raise FileNotFoundError("Train the model before using --submit.")
        if CHECKPOINT_DIR.exists() and not (CHECKPOINT_DIR / "progress.pt").exists():
            raise FileExistsError(
                f"{CHECKPOINT_DIR} holds an unfinished run. Rename it to train again."
            )
        pairs = training_pairs(training_queries, validation,
                               dict(zip(item_ids, catalog_texts)))
        print(f"Training pairs: {len(pairs):,}", flush=True)
        tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
        model = AutoModel.from_pretrained(BASE_MODEL, dtype=torch.float32).to(device)
        train(pairs, tokenizer, model, device)
        del model
        torch.cuda.empty_cache()

    tokenizer, model, catalog_vectors = load_model_and_catalog(
        epoch_dir, item_ids, catalog_texts, device
    )

    if args.submit:
        write_submission(item_ids, catalog_vectors, tokenizer, model, device)
    else:
        validate(validation, item_ids, catalog_vectors, tokenizer, model, device)


if __name__ == "__main__":
    main()
