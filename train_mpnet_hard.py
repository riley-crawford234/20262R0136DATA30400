"""Second training round: teach MPNet to separate products it confuses.

Starts from train_mpnet.py's epoch 2. For each training query we find the wrong
products that model ranks highest, then train with those as extra wrong answers.

Train, then validate:   python train_mpnet_hard.py
Write the Kaggle CSV:   python train_mpnet_hard.py --submit
Prints counts, losses and metrics only, never review text.
"""
import argparse
import random

import numpy as np
import torch
from tqdm import tqdm
from transformers import get_linear_schedule_with_warmup

from bm25_baseline import load_json, query_text
from train_ltr import validation_sample
from train_mpnet import (
    CHECKPOINT_DIR as START_DIR,
    LEARNING_RATE,
    OUTPUTS_DIR,
    SAVE_EVERY,
    TRAIN_BATCH_SIZE,
    backward_in_chunks,
    load_model_and_catalog,
    load_progress,
    product_text_with_store,
    rank_products,
    save_progress,
    validate,
    write_submission,
)

EPOCHS = 2
QUERY_MAX_LENGTH = 512  # final ranking reads longer queries; training used 384
HARD_DEPTH = 30  # draw each hard negative from the model's top 30
CHECKPOINT_DIR = OUTPUTS_DIR / "mpnet_base_hard"
SUBMISSION_PATH = OUTPUTS_DIR / "mpnet_base_hard_submission" / "2026952048_final.csv"


def train(examples, catalog_texts, tokenizer, model, device):
    """Each example is (joined reviews, correct index, top wrong indices)."""
    model.eval()  # dropout off, as in train_mpnet.py
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    steps_per_epoch = len(examples) // TRAIN_BATCH_SIZE
    total_steps = steps_per_epoch * EPOCHS
    scheduler = get_linear_schedule_with_warmup(optimizer, total_steps // 10, total_steps)

    progress_path = CHECKPOINT_DIR / "progress.pt"
    first_epoch, first_step = load_progress(progress_path, model, optimizer, scheduler, scaler)
    for epoch in range(first_epoch, EPOCHS + 1):
        # Shuffle a fresh copy for each epoch, so a restart sees the same order.
        order = list(examples)
        random.Random(142 + epoch).shuffle(order)
        start_step = first_step if epoch == first_epoch else 0
        losses = []
        progress = tqdm(range(start_step, steps_per_epoch), desc=f"Epoch {epoch}/{EPOCHS}",
                        initial=start_step, total=steps_per_epoch)
        for step in progress:
            start = step * TRAIN_BATCH_SIZE
            queries, correct, hard = zip(*order[start:start + TRAIN_BATCH_SIZE])
            rng = random.Random(1000 * epoch + step)  # same negatives after a restart

            # One hard negative per query. Skip any product that is another query's
            # correct answer in this batch, or it would count as both right and wrong.
            in_batch = set(correct)
            negatives = [rng.choice([i for i in wrong if i not in in_batch])
                         for wrong in hard]
            products = [catalog_texts[i] for i in (*correct, *negatives)]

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
    labeled_queries = load_json("train_gold.json")
    validation = validation_sample(labeled_queries)

    epoch_dir = CHECKPOINT_DIR / f"epoch_{args.epoch}"
    if not (epoch_dir / "model.safetensors").is_file():
        if args.submit:
            raise FileNotFoundError("Train the model before using --submit.")
        if CHECKPOINT_DIR.exists() and not (CHECKPOINT_DIR / "progress.pt").exists():
            raise FileExistsError(
                f"{CHECKPOINT_DIR} holds an unfinished run. Rename it to train again."
            )
        tokenizer, model, catalog_vectors = load_model_and_catalog(
            START_DIR / "epoch_2", item_ids, catalog_texts, device
        )

        # Validation products are never used as a correct answer in training.
        held_out = {row["item_id"] for row in validation}
        training = [row for row in labeled_queries if row["item_id"] not in held_out]
        positions = {item_id: index for index, item_id in enumerate(item_ids)}
        texts = [query_text(row) for row in training]
        correct = [positions[row["item_id"]] for row in training]

        print("Finding each training query's most confusing products", flush=True)
        rankings = rank_products(texts, catalog_vectors, tokenizer, model, device, HARD_DEPTH)
        examples = [(text, right, [i for i in ranking if i != right])
                    for text, right, ranking in zip(texts, correct, rankings, strict=True)]
        print(f"Training queries: {len(examples):,}", flush=True)

        del catalog_vectors
        train(examples, catalog_texts, tokenizer, model, device)
        del model
        torch.cuda.empty_cache()

    tokenizer, model, catalog_vectors = load_model_and_catalog(
        epoch_dir, item_ids, catalog_texts, device
    )
    if args.submit:
        write_submission(item_ids, catalog_vectors, tokenizer, model, device, SUBMISSION_PATH,
                         QUERY_MAX_LENGTH)
    else:
        validate(validation, item_ids, catalog_vectors, tokenizer, model, device,
                 QUERY_MAX_LENGTH)


if __name__ == "__main__":
    main()
