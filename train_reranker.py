"""Cross-encoder reranker: read the reviews and one product together, give one score.

MPNet (mpnet_hard epoch 2) finds the top 50 products, then this model reorders them.

Speed and memory test:  python train_reranker.py --speed-test   (saves nothing)
Train, then validate:   python train_reranker.py
Write the Kaggle CSV:   python train_reranker.py --submit --depth 50
If a run crashes, the same command continues from the last save.
Prints counts, losses, timings and metrics only, never review text.
"""
import argparse
import csv
import gc
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

from bm25_baseline import load_json, query_text
from train_ltr import validation_sample
from train_mpnet import (
    OUTPUTS_DIR,
    TOP_K,
    load_model_and_catalog,
    product_text_with_store,
    rank_products,
)
from train_mpnet_hard import QUERY_MAX_LENGTH

START_DIR = OUTPUTS_DIR / "mpnet_hard" / "epoch_2"
CHECKPOINT_DIR = OUTPUTS_DIR / "reranker"
SUBMISSION_PATH = OUTPUTS_DIR / "reranker_submission" / "2026952048_final.csv"

CANDIDATES = 50      # products MPNet passes to the reranker
DEPTHS = (20, 30, 50)  # how many of them we try reordering on validation
PAIR_MAX_LENGTH = 512  # reviews + product together; the longer side is cut first
NEGATIVES = 3        # wrong products per query; 5 or more overflow 4 GB of GPU memory
QUERIES_PER_STEP = 8  # queries averaged into each weight update
TRAIN_QUERIES = 19000  # every query whose product is not in validation
LEARNING_RATE = 2e-5
SCORE_BATCH = 8      # 32 overflows GPU memory and is far slower
SAVE_EVERY = 100     # weight updates between saves
PART_QUERIES = 500   # queries scored between saves


class Reranker(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(START_DIR, dtype=torch.float32)
        self.head = torch.nn.Linear(self.encoder.config.hidden_size, 1)

    def forward(self, inputs):
        tokens = self.encoder(**inputs).last_hidden_state
        mask = inputs["attention_mask"].unsqueeze(-1)
        pooled = (tokens.float() * mask).sum(dim=1) / mask.sum(dim=1)
        return self.head(pooled).squeeze(-1).float()


def score(queries, products, tokenizer, model, device):
    """One score per (reviews, product) pair."""
    inputs = tokenizer(queries, products, padding=True, truncation="longest_first",
                       max_length=PAIR_MAX_LENGTH, return_tensors="pt").to(device)
    with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
        return model(inputs)


def save_atomically(value, path):
    """Write to a temporary file first, so a crash cannot leave half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_suffix(".tmp")
    torch.save(value, temp_path)
    temp_path.replace(path)


def find_candidates(texts, item_ids, catalog_texts, device):
    """MPNet's top products for each query, best first."""
    tokenizer, model, catalog_vectors = load_model_and_catalog(
        START_DIR, item_ids, catalog_texts, device
    )
    rankings = rank_products(texts, catalog_vectors, tokenizer, model, device,
                             CANDIDATES, QUERY_MAX_LENGTH)
    del model
    torch.cuda.empty_cache()
    return rankings


def cached_candidates(split, texts, item_ids, catalog_texts, device):
    path = CHECKPOINT_DIR / f"candidates_{split}.pt"
    if path.exists():
        return torch.load(path, weights_only=True)
    rankings = find_candidates(texts, item_ids, catalog_texts, device)
    save_atomically(rankings, path)
    return rankings


def example_loss(example, catalog_texts, rng, negatives, tokenizer, model, device):
    """List-wise loss: the correct product should outscore the wrong ones."""
    text, correct, ranking = example
    wrong = rng.sample([i for i in ranking if i != correct], negatives)
    products = [catalog_texts[i] for i in (correct, *wrong)]
    scores = score([text] * len(products), products, tokenizer, model, device)
    return F.cross_entropy(scores.unsqueeze(0), torch.zeros(1, dtype=torch.long, device=device))


def update(examples, catalog_texts, rng, negatives, tokenizer, model, optimizer, scaler, device):
    """One weight update, averaged over the given examples."""
    optimizer.zero_grad(set_to_none=True)
    total = 0.0
    for example in examples:
        loss = example_loss(example, catalog_texts, rng, negatives, tokenizer, model, device)
        scaler.scale(loss / len(examples)).backward()
        total += loss.item()
    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    scaler.step(optimizer)
    scaler.update()
    return total / len(examples)


def train(examples, catalog_texts, tokenizer, model, device):
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    steps = len(examples) // QUERIES_PER_STEP
    scheduler = get_linear_schedule_with_warmup(optimizer, steps // 10, steps)

    first_step = 0
    resume_path = CHECKPOINT_DIR / "resume.pt"
    if resume_path.exists():
        state = torch.load(resume_path, map_location="cpu", weights_only=True)
        if state["steps"] != steps:
            raise ValueError("The saved run used a different number of training queries.")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        first_step = state["next_step"]
        print(f"Continuing from update {first_step}/{steps}", flush=True)

    losses = []
    for step in tqdm(range(first_step, steps), desc="Training reranker",
                     initial=first_step, total=steps):
        start = step * QUERIES_PER_STEP
        # Seeding by step gives the same negatives after a restart.
        losses.append(update(examples[start:start + QUERIES_PER_STEP], catalog_texts,
                             random.Random(1000 + step), NEGATIVES,
                             tokenizer, model, optimizer, scaler, device))
        if not np.isfinite(losses[-1]):
            raise ValueError("The loss is not a number. Run again to use the last save.")
        scheduler.step()

        if (step + 1) % SAVE_EVERY == 0:
            print(f"\nUpdate {step + 1}: mean loss {np.mean(losses[-SAVE_EVERY:]):.3f}",
                  flush=True)
            save_atomically({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                             "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
                             "next_step": step + 1, "steps": steps}, resume_path)

    save_atomically(model.state_dict(), CHECKPOINT_DIR / "model.pt")
    print("Saved the trained reranker", flush=True)


@torch.no_grad()
def score_candidates(texts, rankings, catalog_texts, tokenizer, model, device,
                     batch_size=SCORE_BATCH):
    """Reranker scores, one row per query and one column per candidate."""
    model.eval()
    pairs = [(q, c) for q, ranking in enumerate(rankings) for c in range(len(ranking))]
    # Batch similar lengths together so little time is wasted on padding.
    pairs.sort(key=lambda p: len(texts[p[0]]) + len(catalog_texts[rankings[p[0]][p[1]]]))
    scores = torch.empty(len(rankings), len(rankings[0]))
    for start in tqdm(range(0, len(pairs), batch_size), desc="Reranking"):
        batch = pairs[start:start + batch_size]
        values = score([texts[q] for q, _ in batch],
                       [catalog_texts[rankings[q][c]] for q, c in batch],
                       tokenizer, model, device).cpu()
        for (q, c), value in zip(batch, values, strict=True):
            scores[q, c] = value
    if not scores.isfinite().all():
        raise ValueError("The GPU returned invalid scores. Run again.")
    return scores


def rank_reranked(split, texts, depths, item_ids, catalog_texts, tokenizer, model, device):
    """The single ranking function for validation and the CSV export.

    Returns MPNet's rankings and {depth: reranked top-depth products}.
    """
    rankings = cached_candidates(split, texts, item_ids, catalog_texts, device)
    model.to(device)
    deepest = max(depths)
    parts = []
    for start in range(0, len(texts), PART_QUERIES):
        path = CHECKPOINT_DIR / f"scores_{split}_{deepest}" / f"{start}.pt"
        if not path.exists():
            end = start + PART_QUERIES
            save_atomically(score_candidates(
                texts[start:end], [r[:deepest] for r in rankings[start:end]],
                catalog_texts, tokenizer, model, device), path)
        parts.append(torch.load(path, weights_only=True))
    scores = torch.cat(parts)

    reranked = {}
    for depth in depths:
        order = scores[:, :depth].argsort(dim=1, descending=True, stable=True).tolist()
        reranked[depth] = [[ranking[c] for c in columns]
                           for ranking, columns in zip(rankings, order, strict=True)]
    return rankings, reranked


def validate(rows, positions, *args):
    rankings, reranked = rank_reranked("validation", [query_text(r) for r in rows],
                                       DEPTHS, *args)

    def top10_hits(lists):
        return np.array([positions[row["item_id"]] in ranking[:TOP_K]
                         for row, ranking in zip(rows, lists, strict=True)])

    baseline = top10_hits(rankings)
    print(f"MPNet alone: Recall@10 {baseline.mean():.1%}")
    for depth, lists in reranked.items():
        hits = top10_hits(lists)
        print(f"Rerank top {depth}: Recall@10 {hits.mean():.1%} | "
              f"gained {(hits & ~baseline).sum()}, lost {(baseline & ~hits).sum()}")


def write_submission(depth, item_ids, *args):
    test_queries = load_json("test_queries.json")
    _, reranked = rank_reranked("test", [query_text(r) for r in test_queries],
                                (depth,), item_ids, *args)
    rows = [[row["query_id"], *(item_ids[i] for i in ranking[:TOP_K])]
            for row, ranking in zip(test_queries, reranked[depth], strict=True)]
    if len({row[0] for row in rows}) != 19_858 or len(rows) != 19_858:
        raise ValueError("Expected 19,858 unique test query IDs.")
    if any(len(set(row[1:])) != TOP_K for row in rows):
        raise ValueError("Every query needs 10 distinct product IDs.")

    SUBMISSION_PATH.parent.mkdir(parents=True, exist_ok=True)
    with SUBMISSION_PATH.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["query_id"] + [f"item_id_{k}" for k in range(1, TOP_K + 1)])
        writer.writerows(rows)
    print(f"Checked and saved {len(rows):,} predictions to {SUBMISSION_PATH}")


def clear_gpu():
    """Free finished test models so they do not distort the next measurement."""
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    print(f"GPU memory left over: {torch.cuda.memory_allocated() / 1e9:.2f} GB", flush=True)


def speed_test(examples, catalog_texts, tokenizer, device):
    """Time real training updates and scoring on a few training queries."""
    total_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    for negatives in (3, 5, 7):
        clear_gpu()
        model = Reranker().to(device).train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
        scaler = torch.amp.GradScaler("cuda")
        try:
            for step in range(6):
                if step == 1:  # the first update is warm-up
                    torch.cuda.synchronize()
                    started = time.perf_counter()
                update(examples[step * 8:step * 8 + 8], catalog_texts, random.Random(step),
                       negatives, tokenizer, model, optimizer, scaler, device)
            torch.cuda.synchronize()
            seconds = (time.perf_counter() - started) / 40
            print(f"Train, {negatives} negatives: {seconds:.2f} s/query, peak GPU memory "
                  f"{torch.cuda.max_memory_reserved() / 1e9:.2f} of {total_gb:.2f} GB", flush=True)
        except torch.OutOfMemoryError:
            print(f"Train, {negatives} negatives: out of GPU memory", flush=True)
        del model, optimizer, scaler

    texts, _, rankings = zip(*examples)
    for batch_size in (8, 16, 32):
        clear_gpu()
        model = Reranker().to(device)
        started = time.perf_counter()
        score_candidates(texts, rankings, catalog_texts, tokenizer, model, device, batch_size)
        rate = len(texts) * CANDIDATES / (time.perf_counter() - started)
        print(f"Scoring, batch {batch_size}: {rate:.0f} pairs/s, peak GPU memory "
              f"{torch.cuda.max_memory_reserved() / 1e9:.2f} GB", flush=True)
        del model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--speed-test", action="store_true")
    parser.add_argument("--submit", action="store_true", help="Write the Kaggle CSV.")
    parser.add_argument("--depth", type=int, choices=DEPTHS, default=CANDIDATES)
    args = parser.parse_args()

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running on {device}", flush=True)

    catalog = load_json("catalog.json")
    item_ids = [product["item_id"] for product in catalog]
    positions = {item_id: i for i, item_id in enumerate(item_ids)}
    catalog_texts = [product_text_with_store(product) for product in catalog]
    labeled = load_json("train_gold.json")
    validation = validation_sample(labeled)
    tokenizer = AutoTokenizer.from_pretrained(START_DIR)

    model_path = CHECKPOINT_DIR / "model.pt"
    if args.submit and not model_path.exists():
        raise FileNotFoundError("Train the reranker before using --submit.")

    if args.speed_test or not model_path.exists():
        # Validation products are never used as a correct answer in training.
        held_out = {row["item_id"] for row in validation}
        training = [row for row in labeled if row["item_id"] not in held_out]
        random.Random(42).shuffle(training)
        print(f"Training queries available: {len(training):,}", flush=True)
        training = training[:64 if args.speed_test else TRAIN_QUERIES]
        texts = [query_text(row) for row in training]
        correct = [positions[row["item_id"]] for row in training]
        if args.speed_test:
            rankings = find_candidates(texts, item_ids, catalog_texts, device)
        else:
            rankings = cached_candidates(f"train_{len(texts)}", texts, item_ids,
                                         catalog_texts, device)
        examples = list(zip(texts, correct, rankings, strict=True))
        if args.speed_test:
            speed_test(examples, catalog_texts, tokenizer, device)
            return
        train(examples, catalog_texts, tokenizer, Reranker().to(device), device)
        torch.cuda.empty_cache()

    model = Reranker()
    model.load_state_dict(torch.load(model_path, map_location="cpu", weights_only=True))
    if args.submit:
        write_submission(args.depth, item_ids, catalog_texts, tokenizer, model, device)
    else:
        validate(validation, positions, item_ids, catalog_texts, tokenizer, model, device)


if __name__ == "__main__":
    main()
