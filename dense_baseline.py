import argparse
import csv
import hashlib
import json
import random

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

from bm25_baseline import DATA_DIR, load_json, product_text, query_text

MODEL_NAME = "facebook/contriever"
MPNET_MODEL_NAME = "sentence-transformers/all-mpnet-base-v2"

BATCH_SIZE = 16
PART_SIZE = 500 * BATCH_SIZE  # whole batches, so saving in parts changes no vectors
MAX_LENGTH = 256
MPNET_MAX_LENGTH = 384
CUTOFFS = (10, 50, 100)


@torch.inference_mode()
def encode(texts, tokenizer, model, device, label, max_length=MAX_LENGTH, *,
           normalize=False):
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

        if normalize:
            pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)

        vectors.append(pooled.cpu())

    return torch.cat(vectors)


def load_or_encode_catalog(
    item_ids,
    texts,
    tokenizer,
    model,
    device,
    model_key=MODEL_NAME,
    *,
    max_length=MAX_LENGTH,
    normalize=False,
    cache_prefix="contriever_catalog",
):
    pooling_key = "mean_pooling_l2" if normalize else "mean_pooling"
    cache_key = hashlib.sha256()
    for value in (model_key, max_length, pooling_key, list(zip(item_ids, texts))):
        cache_key.update(json.dumps(value, ensure_ascii=False).encode("utf-8"))

    output_dir = DATA_DIR.parent / "outputs"
    output_dir.mkdir(exist_ok=True)
    cache_path = output_dir / f"{cache_prefix}_{cache_key.hexdigest()[:16]}.pt"

    if cache_path.exists():
        print(f"Loading cached catalog embeddings from {cache_path.name}", flush=True)
        return torch.load(cache_path, map_location="cpu", weights_only=True)

    # Save finished parts, so a crash only loses the part being encoded.
    parts_dir = cache_path.with_suffix(".parts")
    parts_dir.mkdir(exist_ok=True)
    parts = []
    for start in range(0, len(texts), PART_SIZE):
        part_path = parts_dir / f"{start}.pt"
        if part_path.exists():
            print(f"Reusing saved part {part_path.name}", flush=True)
            part = torch.load(part_path, map_location="cpu", weights_only=True)
        else:
            part = encode(
                texts[start:start + PART_SIZE],
                tokenizer,
                model,
                device,
                f"Encoding catalog from {start:,}",
                max_length=max_length,
                normalize=normalize,
            )
            if not part.isfinite().all():
                raise ValueError("The GPU returned invalid vectors. Run again.")
            temp_part = part_path.with_suffix(".tmp")
            torch.save(part, temp_part)
            temp_part.replace(part_path)
        parts.append(part)
    vectors = torch.cat(parts)

    temp_path = cache_path.with_suffix(".tmp")
    torch.save(vectors, temp_path)
    temp_path.replace(cache_path)
    print(f"Saved catalog embeddings to {cache_path}", flush=True)
    return vectors


def write_submission(item_ids, catalog_vectors, tokenizer, model, device, student_id):
    test_queries = load_json("test_queries.json")
    test_vectors = encode(
        [query_text(row) for row in test_queries],
        tokenizer,
        model,
        device,
        "Encoding test queries",
    )

    output_path = DATA_DIR.parent / "outputs" / "dense" / f"{student_id}_final.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["query_id"] + [f"item_id_{rank}" for rank in range(1, 11)])

        batches = range(0, len(test_queries), BATCH_SIZE)
        for start in tqdm(batches, desc="Writing predictions"):
            end = start + BATCH_SIZE
            scores = test_vectors[start:end] @ catalog_vectors.T
            rankings = scores.topk(max(CUTOFFS), dim=1).indices[:, :10].tolist()

            for row, indices in zip(test_queries[start:end], rankings, strict=True):
                writer.writerow([row["query_id"], *(item_ids[i] for i in indices)])

    print(f"Saved {len(test_queries):,} predictions to {output_path}")


def print_diagnostics(texts, correct_positions, query_vectors, catalog_vectors,
                      tokenizer, max_length):
    """Print aggregate counts only, never query text or tokens."""
    # Full lengths, including the special tokens that encode() also counts.
    token_ids = tokenizer(texts, truncation=False)["input_ids"]
    lengths = np.array([len(ids) for ids in token_ids])

    # Rank = 1 + the number of products scoring above the correct product.
    ranks = []
    for start in range(0, len(texts), BATCH_SIZE):
        end = start + BATCH_SIZE
        scores = query_vectors[start:end] @ catalog_vectors.T
        correct = torch.tensor(correct_positions[start:end]).unsqueeze(1)
        ranks.extend(((scores > scores.gather(1, correct)).sum(dim=1) + 1).tolist())
    ranks = np.array(ranks)

    truncated = lengths > max_length
    print(f"\nQueries over {max_length} wordpieces: {truncated.sum()}/{len(texts)}")

    median, p90, p95 = np.percentile(lengths, [50, 90, 95])
    print(f"Length: min {lengths.min()}, median {median:.0f}, p90 {p90:.0f}, "
          f"p95 {p95:.0f}, max {lengths.max()}")

    for name, group in (("fit", ranks[~truncated]), ("truncated", ranks[truncated])):
        hits = (group <= 10).sum()
        recall = f"{hits / len(group):.1%}" if len(group) else "n/a"
        print(f"Recall@10, {name}: {hits}/{len(group)} ({recall})")

    print("Rank of the correct product:")
    for low, high in ((1, 1), (2, 10), (11, 50), (51, 100), (101, 1000),
                      (1001, len(catalog_vectors))):
        print(f"  {low}-{high}: {((ranks >= low) & (ranks <= high)).sum()}")


def compare_review_scoring(sample, correct_positions, query_vectors, catalog_vectors,
                           tokenizer, model, device, max_length):
    """Compare one joined query vector with one vector per review."""
    reviews = [review["text"] for row in sample for review in row["reviews"]]
    review_vectors = encode(reviews, tokenizer, model, device, "Encoding reviews",
                            max_length=max_length, normalize=True)

    token_ids = tokenizer(reviews, truncation=False)["input_ids"]
    too_long = sum(len(ids) > max_length for ids in token_ids)
    print(f"\nSingle reviews over {max_length} wordpieces: {too_long}/{len(reviews)}")

    # found[method][i] is the correct product's place in the top 100, or None.
    found = {"joined": [], "mean": [], "max": []}
    start = 0
    for i, row in enumerate(sample):
        end = start + len(row["reviews"])
        review_scores = review_vectors[start:end] @ catalog_vectors.T
        start = end

        product_scores = {
            "joined": query_vectors[i] @ catalog_vectors.T,
            "mean": review_scores.mean(dim=0),
            "max": review_scores.max(dim=0).values,
        }
        for method, scores in product_scores.items():
            ranking = scores.topk(max(CUTOFFS)).indices.tolist()
            correct = correct_positions[i]
            found[method].append(ranking.index(correct) if correct in ranking else None)

    baseline = np.array([p is not None and p < 10 for p in found["joined"]])
    for method, places in found.items():
        recalls = []
        for cutoff in CUTOFFS:
            hits = sum(p is not None and p < cutoff for p in places)
            recalls.append(f"R@{cutoff} {hits / len(sample):.1%}")
        top10 = np.array([p is not None and p < 10 for p in places])
        gained = (top10 & ~baseline).sum()
        lost = (baseline & ~top10).sum()
        print(f"{method}: {', '.join(recalls)} | top 10 gained {gained}, lost {lost}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--reviews",
        action="store_true",
        help="With --mpnet, also compare joined and per-review scoring.",
    )
    parser.add_argument(
        "--diagnose",
        action="store_true",
        help="With --mpnet, also print query length and rank statistics.",
    )
    parser.add_argument(
        "--mpnet",
        action="store_true",
        help="Evaluate pretrained MPNet on the shared validation split.",
    )
    args = parser.parse_args()
    if (args.diagnose or args.reviews) and not args.mpnet:
        parser.error("--diagnose and --reviews require --mpnet")

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    catalog = load_json("catalog.json")
    training_queries = load_json("train_gold.json")

    previous_sample = random.Random(42).sample(training_queries, 100)
    previous_ids = {row["query_id"] for row in previous_sample}
    unseen_queries = [
        row for row in training_queries if row["query_id"] not in previous_ids
    ]
    sample = random.Random(43).sample(unseen_queries, 1000)

    if args.mpnet:
        # Import here because train_ltr_512 also imports dense_baseline.
        from train_ltr_512 import dense_product_text

        model_name = MPNET_MODEL_NAME
        max_length = MPNET_MAX_LENGTH
        catalog_texts = [dense_product_text(product) for product in catalog]
        cache_prefix = "mpnet_catalog"
    else:
        model_name = MODEL_NAME
        max_length = MAX_LENGTH
        catalog_texts = [product_text(product) for product in catalog]
        cache_prefix = "contriever_catalog"

    print(f"Evaluating {model_name} on {device}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device).eval()

    item_ids = [product["item_id"] for product in catalog]
    item_positions = {item_id: index for index, item_id in enumerate(item_ids)}
    catalog_vectors = load_or_encode_catalog(
        item_ids,
        catalog_texts,
        tokenizer,
        model,
        device,
        model_key=model_name,
        max_length=max_length,
        normalize=args.mpnet,
        cache_prefix=cache_prefix,
    )
    query_vectors = encode(
        [query_text(row) for row in sample],
        tokenizer,
        model,
        device,
        "Encoding validation queries",
        max_length=max_length,
        normalize=args.mpnet,
    )

    hits = dict.fromkeys(CUTOFFS, 0)
    batches = range(0, len(sample), BATCH_SIZE)
    for start in tqdm(batches, desc="Ranking validation queries"):
        end = start + BATCH_SIZE
        scores = query_vectors[start:end] @ catalog_vectors.T
        rankings = scores.topk(max(CUTOFFS), dim=1).indices.tolist()

        for row, ranking in zip(sample[start:end], rankings, strict=True):
            correct = item_positions[row["item_id"]]
            for cutoff in CUTOFFS:
                hits[cutoff] += correct in ranking[:cutoff]

    for cutoff, count in hits.items():
        print(f"Recall@{cutoff}: {count}/{len(sample)} ({count / len(sample):.1%})")

    if args.diagnose:
        print_diagnostics(
            [query_text(row) for row in sample],
            [item_positions[row["item_id"]] for row in sample],
            query_vectors,
            catalog_vectors,
            tokenizer,
            max_length,
        )

    if args.reviews:
        compare_review_scoring(
            sample,
            [item_positions[row["item_id"]] for row in sample],
            query_vectors,
            catalog_vectors,
            tokenizer,
            model,
            device,
            max_length,
        )

    if not args.mpnet:
        write_submission(
            item_ids, catalog_vectors, tokenizer, model, device, "20262R0136DATA30400_dense"
        )


if __name__ == "__main__":
    main()