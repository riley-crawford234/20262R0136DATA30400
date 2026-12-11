import hashlib
import random
from rank_bm25 import BM25Okapi

from bm25_baseline import build_postings, score_query, tokenize
from hybrid_retrieval import fuse_rankings

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

from bm25_baseline import DATA_DIR, load_json, product_text, query_text
from dense_baseline import BATCH_SIZE, MAX_LENGTH, encode, load_or_encode_catalog
from train_ltr import CHECKPOINT_DIR, validation_sample

TRAIN_QUERY_COUNT = 1000
PAIR_BATCH_SIZE = 8
SHORTLIST_SIZE = 50
NEGATIVE_POOL_SIZE = 100
RERANKER_DIR = DATA_DIR.parent / "outputs" / "contriever_reranker_listwise"


def retrieve_candidates(query_vectors, catalog_vectors, top_k):
    rankings = []
    for start in range(0, len(query_vectors), BATCH_SIZE):
        scores = query_vectors[start:start + BATCH_SIZE] @ catalog_vectors.T
        rankings.extend(scores.topk(top_k, dim=1).indices.tolist())
    return rankings


def pair_logits(queries, products, tokenizer, model, device):
    # Pass query and product as one paired input to the cross-encoder.
    inputs = tokenizer(
        list(queries),
        list(products),
        padding=True,
        truncation=True,
        max_length=512,
        return_tensors="pt",
    ).to(device)
    return model(**inputs).logits.squeeze(-1)


def train_reranker(groups, tokenizer, model, device):
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
    use_cuda = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)

    progress = tqdm(groups, desc="Training listwise cross-encoder")
    for query, products in progress:
        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(
            device_type=device.type, dtype=torch.float16, enabled=use_cuda
        ):
            logits = pair_logits(
                [query] * len(products), products, tokenizer, model, device
            )

        # The correct product is first in every group.
        target = torch.zeros(1, dtype=torch.long, device=device)
        loss = F.cross_entropy(logits.float().unsqueeze(0), target)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        progress.set_postfix(loss=f"{loss.item():.3f}")


@torch.inference_mode()
def rerank(query, candidates, catalog_texts, tokenizer, model, device):
    scores = []
    for start in range(0, len(candidates), PAIR_BATCH_SIZE):
        batch = candidates[start:start + PAIR_BATCH_SIZE]
        products = [catalog_texts[index] for index in batch]
        logits = pair_logits([query] * len(batch), products, tokenizer, model, device)
        scores.extend(logits.tolist())

    return [
        index
        for index, _ in sorted(
            zip(candidates, scores), key=lambda pair: pair[1], reverse=True
        )
    ]

def make_shortlist(query, dense_ranking, postings, num_products):
    scores = score_query(tokenize(query), postings, num_products)
    bm25_ranking = np.argsort(-scores, kind="stable")[:NEGATIVE_POOL_SIZE].tolist()
    fused = fuse_rankings(dense_ranking, bm25_ranking, SHORTLIST_SIZE)

    # Keep the original dense top 10, then fill the remaining slots by fusion.
    return list(dict.fromkeys(dense_ranking[:10] + fused))[:SHORTLIST_SIZE]


def main():
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running on {device}", flush=True)

    catalog = load_json("catalog.json")
    labeled_queries = load_json("train_gold.json")
    validation = validation_sample(labeled_queries)
    validation_products = {row["item_id"] for row in validation}

    eligible = [
        row for row in labeled_queries if row["item_id"] not in validation_products
    ]
    training = random.Random(44).sample(eligible, TRAIN_QUERY_COUNT)

    item_ids = [product["item_id"] for product in catalog]
    positions = {item_id: i for i, item_id in enumerate(item_ids)}
    lexical_texts = [product_text(product) for product in catalog]
    catalog_texts = []

    for product, text in zip(catalog, lexical_texts):
        description = product.get("description")
        parts = description if isinstance(description, list) else [description]
        extra = " ".join(part.strip() for part in parts if isinstance(part, str))
        catalog_texts.append(f"{text} {extra}".strip())

    bm25 = BM25Okapi([tokenize(text) for text in lexical_texts], k1=1.5, b=0.75)
    postings = build_postings(bm25)
    training_texts = [query_text(row) for row in training]
    validation_texts = [query_text(row) for row in validation]

    # Stage 1: retrieve candidates with the saved fine-tuned bi-encoder.
    with (CHECKPOINT_DIR / "model.safetensors").open("rb") as weights:
        checkpoint_hash = hashlib.file_digest(weights, "sha256").hexdigest()

    tokenizer = AutoTokenizer.from_pretrained(CHECKPOINT_DIR)
    retriever = AutoModel.from_pretrained(CHECKPOINT_DIR).to(device).eval()
    catalog_vectors = load_or_encode_catalog(
        item_ids, catalog_texts, tokenizer, retriever, device,
        model_key=f"fine-tuned-contriever:{checkpoint_hash}",
    )
    training_vectors = encode(
        training_texts, tokenizer, retriever, device,
        "Encoding training queries", max_length=512,
    )
    validation_vectors = encode(
        validation_texts, tokenizer, retriever, device,
        "Encoding validation queries", max_length=512,
    )

    training_dense = retrieve_candidates(
        training_vectors, catalog_vectors, NEGATIVE_POOL_SIZE
    )
    validation_dense = retrieve_candidates(
        validation_vectors, catalog_vectors, NEGATIVE_POOL_SIZE
    )
    del retriever, catalog_vectors, training_vectors, validation_vectors

    validation_rankings = [
        make_shortlist(text, ranking, postings, len(item_ids))
        for text, ranking in zip(validation_texts, validation_dense)
    ]
    shortlist_hits = sum(
        positions[row["item_id"]] in ranking
        for row, ranking in zip(validation, validation_rankings)
    )
    print(f"Shortlist recall@{SHORTLIST_SIZE}: {shortlist_hits / len(validation):.1%}")

    groups = []
    for row, text, ranking in zip(training, training_texts, training_dense):
        correct_id = row["item_id"]
        candidates = make_shortlist(text, ranking, postings, len(item_ids))
        negatives = [
            index for index in candidates
            if item_ids[index] != correct_id
            and item_ids[index] not in validation_products
        ][:3]

        if len(negatives) == 3:
            products = [catalog_texts[positions[correct_id]]]
            products.extend(catalog_texts[index] for index in negatives)
            groups.append((text, products))

    if not groups:
        raise RuntimeError("No listwise training groups could be built.")
    print(f"Training on {len(groups):,} listwise groups", flush=True)

    # Stage 2: train a joint query-product scorer.
    model = AutoModelForSequenceClassification.from_pretrained(
        CHECKPOINT_DIR, num_labels=1
    ).to(device)
    model.gradient_checkpointing_enable()
    train_reranker(groups, tokenizer, model, device)

    model.save_pretrained(RERANKER_DIR)
    tokenizer.save_pretrained(RERANKER_DIR)
    model.eval()

    dense_hits = candidate_hits = reranked_hits = 0
    for row, text, candidates in tqdm(
        zip(validation, validation_texts, validation_rankings),
        total=len(validation),
        desc="Reranking validation queries",
    ):
        correct = positions[row["item_id"]]
        dense_hits += correct in candidates[:10]
        candidate_hits += correct in candidates
        ranking = rerank(text, candidates, catalog_texts, tokenizer, model, device)
        reranked_hits += correct in ranking[:10]

    total = len(validation)
    print(f"Dense Recall@10: {dense_hits}/{total} ({dense_hits / total:.1%})")
    print(f"Candidate Recall@20: {candidate_hits}/{total} ({candidate_hits / total:.1%})")
    print(f"Reranked Recall@10: {reranked_hits}/{total} ({reranked_hits / total:.1%})")


if __name__ == "__main__":
    main()