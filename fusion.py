"""Combine the two fine-tuned MPNet models with BM25 keyword scores.

final score = hard-negative model + a * first fine-tuned model + b * BM25

Validate:   python fusion.py
Prints counts and metrics only, never review text. No training happens here.
"""
import random
from collections import Counter

import numpy as np
import torch
from rank_bm25 import BM25Okapi
from tqdm import tqdm

from bm25_baseline import build_postings, load_json, product_text, query_text, tokenize
from dense_baseline import CUTOFFS, MPNET_MAX_LENGTH, encode
from train_ltr import validation_sample
from train_mpnet import OUTPUTS_DIR, load_model_and_catalog, product_text_with_store

MODEL_DIRS = (OUTPUTS_DIR / "mpnet_hard" / "epoch_2",
              OUTPUTS_DIR / "mpnet_ltr_store" / "epoch_2")
# Every (a, b) pair we try. (0, 0) is the hard-negative model alone.
SETTINGS = [(a, b) for a in (0.0, 0.5) for b in (0.0, 0.05, 0.1, 0.2, 0.4)]


def bm25_text(product):
    """Store, title and features."""
    store = product.get("store")
    return f"{store if isinstance(store, str) else ''} {product_text(product)}"


def bm25_scores(text, postings, num_products):
    """BM25 scores divided by the query's best score, so they run from 0 to 1."""
    scores = np.zeros(num_products)
    for term, count in Counter(tokenize(text)).items():
        if term in postings:
            indices, weights = postings[term]
            scores[indices] += count * weights
    return scores / max(scores.max(), 1e-9)


def rank_fused(texts, catalog, settings, device):
    """Return {setting: top-100 product indices for each query}."""
    item_ids = [product["item_id"] for product in catalog]
    catalog_texts = [product_text_with_store(product) for product in catalog]

    dense = []  # (query vectors, catalog vectors) for each model
    for model_dir in MODEL_DIRS:
        tokenizer, model, catalog_vectors = load_model_and_catalog(
            model_dir, item_ids, catalog_texts, device
        )
        query_vectors = encode(texts, tokenizer, model, device, "Encoding queries",
                               max_length=MPNET_MAX_LENGTH, normalize=True)
        dense.append((query_vectors, catalog_vectors))
        del model
        torch.cuda.empty_cache()

    print("Building BM25 index", flush=True)
    postings = build_postings(
        BM25Okapi([tokenize(bm25_text(product)) for product in catalog], k1=1.5, b=0.75)
    )

    rankings = {setting: [] for setting in settings}
    for i, text in enumerate(tqdm(texts, desc="Ranking queries")):
        hard, first = (catalog_vectors @ query_vectors[i]
                       for query_vectors, catalog_vectors in dense)
        keywords = torch.from_numpy(bm25_scores(text, postings, len(catalog))).float()
        for a, b in settings:
            scores = hard + a * first + b * keywords
            rankings[a, b].append(scores.topk(max(CUTOFFS)).indices.tolist())
    return rankings


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    catalog = load_json("catalog.json")
    validation = validation_sample(load_json("train_gold.json"))
    positions = {product["item_id"]: i for i, product in enumerate(catalog)}
    correct = [positions[row["item_id"]] for row in validation]

    rankings = rank_fused([query_text(row) for row in validation], catalog,
                          SETTINGS, device)

    def found(setting, cutoff):
        return np.array([c in ranking[:cutoff]
                         for c, ranking in zip(correct, rankings[setting], strict=True)])

    top10 = {setting: found(setting, 10) for setting in SETTINGS}
    baseline = top10[0.0, 0.0]
    for setting in SETTINGS:
        recalls = ", ".join(f"R@{k} {found(setting, k).mean():.1%}" for k in CUTOFFS)
        gained = (top10[setting] & ~baseline).sum()
        lost = (baseline & ~top10[setting]).sum()
        print(f"a={setting[0]}, b={setting[1]}: {recalls} | gained {gained}, lost {lost}")

    # Choose the setting on one half and score it on the other, then swap.
    order = list(range(len(validation)))
    random.Random(42).shuffle(order)
    half = len(order) // 2
    hits = 0
    for choose, score in ((order[:half], order[half:]), (order[half:], order[:half])):
        best = max(SETTINGS, key=lambda setting: top10[setting][choose].sum())
        hits += top10[best][score].sum()
        print(f"Chosen on one half: a={best[0]}, b={best[1]}")
    print(f"Held-out Recall@10: {hits}/{len(order)} ({hits / len(order):.1%})")


if __name__ == "__main__":
    main()
