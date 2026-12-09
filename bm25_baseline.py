import json
from pathlib import Path

import numpy as np
import random
import csv

from tqdm import tqdm
from rank_bm25 import BM25Okapi

import re

DATA_DIR = Path(__file__).resolve().parent / "data"

def tokenize(text):
    return re.findall(r"\w+", text.lower())

def load_json(filename):
    with (DATA_DIR / filename).open(encoding="utf-8") as file:
        return json.load(file)


def build_postings(bm25):
    postings = {}
    lengths = np.asarray(bm25.doc_len)
    length_norm = bm25.k1 * (1 - bm25.b + bm25.b * lengths / bm25.avgdl)

    for doc_index, frequencies in enumerate(bm25.doc_freqs):
        for term, frequency in frequencies.items():
            weight = bm25.idf[term] * (
                frequency * (bm25.k1 + 1)
                / (frequency + length_norm[doc_index])
            )
            indices, weights = postings.setdefault(term, ([], []))
            indices.append(doc_index)
            weights.append(weight)

    return {
        term: (np.asarray(indices), np.asarray(weights))
        for term, (indices, weights) in postings.items()
    }


def score_query(tokens, postings, num_products):
    scores = np.zeros(num_products)

    for term in tokens:
        if term in postings:
            indices, weights = postings[term]
            scores[indices] += weights

    return scores


def product_text(product):
    parts = []
    for field in ("title", "features"):
        value = product.get(field)
        values = value if isinstance(value, list) else [value]
        parts.extend(text.strip() for text in values if isinstance(text, str) and text.strip())
    return " ".join(parts)

def query_text(instance):
    return " ".join(review["text"] for review in instance["reviews"])

def write_submission(item_ids, postings, student_id):
    test_queries = load_json("test_queries.json")
    output_path = DATA_DIR.parent / "outputs" / f"{student_id}_final.csv"
    output_path.parent.mkdir(exist_ok=True)

    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["query_id"] + [f"item_id_{i}" for i in range(1, 11)])

        for example in tqdm(test_queries, desc="Writing predictions", unit="query"):
            tokens = tokenize(query_text(example))
            scores = score_query(tokens, postings, len(item_ids))
            top_indices = np.argsort(-scores, kind="stable")[:10]
            predictions = [item_ids[index] for index in top_indices]
            writer.writerow([example["query_id"], *predictions])

    print(f"Saved {len(test_queries):,} predictions to {output_path}")

def main():
    catalog = load_json("catalog.json")
    training_queries = load_json("train_gold.json")

    item_ids = [product["item_id"] for product in catalog]
    print(f"Tokenizing {len(catalog):,} products...", flush=True)
    documents = [tokenize(product_text(product)) for product in catalog]

    bm25 = BM25Okapi(documents, k1=1.5, b=0.75)
    print("Building inverted index...", flush=True)
    postings = build_postings(bm25)
    print("Index ready. Scoring 100 queries...", flush=True)

    previous_sample = random.Random(42).sample(training_queries, 100)
    previous_ids = {row["query_id"] for row in previous_sample}

    unseen_queries = [
        row for row in training_queries
        if row["query_id"] not in previous_ids
    ]
    sample = random.Random(43).sample(unseen_queries, 1000)
    hits = {10: 0, 50: 0, 100: 0}

    for example in tqdm(sample, desc="Scoring queries", unit="query"):
        tokens = tokenize(query_text(example))
        scores = score_query(tokens, postings, len(item_ids))
        top_indices = np.argsort(-scores, kind="stable")[:max(hits)]
        predicted_ids = [item_ids[index] for index in top_indices]
        correct_id = example["item_id"]

        for cutoff in hits:
            if correct_id in predicted_ids[:cutoff]:
                hits[cutoff] += 1

    for cutoff, count in hits.items():
        print(f"Recall@{cutoff}: {count}/{len(sample)} ({count / len(sample):.1%})")

    write_submission(item_ids, postings, "20262R0136DATA30400")


if __name__ == "__main__":
    main()