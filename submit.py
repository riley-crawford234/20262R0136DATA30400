import csv
import hashlib

import torch
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

from bm25_baseline import (
    DATA_DIR,
    load_json,
    product_text,
    query_text,
)

from dense_baseline import (
    BATCH_SIZE,
    CUTOFFS,
    encode,
    load_or_encode_catalog,
)


def write_submission(item_ids, catalog_vectors, tokenizer, model, device):
    test_queries = load_json("test_queries.json")

    test_vectors = encode(
        [query_text(row) for row in test_queries],
        tokenizer,
        model,
        device,
        "Encoding test queries (512 tokens)",
        max_length=512,
    )

    output_path = (
        DATA_DIR.parent / "outputs" / "best_ltr"
        / "20262R0136DATA30400_2026952048.csv"
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)

        writer.writerow(
            ["query_id"] +
            [f"item_id_{rank}" for rank in range(1, 11)]
        )

        for start in tqdm(
            range(0, len(test_queries), BATCH_SIZE),
            desc="Writing predictions",
        ):
            end = start + BATCH_SIZE

            scores = test_vectors[start:end] @ catalog_vectors.T

            rankings = scores.topk(
                max(CUTOFFS), dim=1
            ).indices[:, :10].tolist()

            for row, indices in zip(test_queries[start:end], rankings):
                writer.writerow(
                    [row["query_id"], *(item_ids[i] for i in indices)]
                )

    print(f"Saved {len(test_queries):,} predictions to {output_path}")


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Encoding on {device}", flush=True)

    catalog = load_json("catalog.json")

    item_ids = [product["item_id"] for product in catalog]
    catalog_texts = [product_text(product) for product in catalog]

    # Exact product representation from the 43.8% experiment.
    dense_catalog_texts = []

    for product, text in zip(catalog, catalog_texts):
        description = product.get("description")

        parts = description if isinstance(description, list) else [description]

        extra = " ".join(
            part.strip() for part in parts if isinstance(part, str)
        )

        dense_catalog_texts.append(f"{text} {extra}".strip())

    checkpoint = DATA_DIR.parent / "outputs" / "contriever_ltr"

    with (checkpoint / "model.safetensors").open("rb") as weights:
        checkpoint_hash = hashlib.file_digest(
            weights, "sha256"
        ).hexdigest()

    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    model = AutoModel.from_pretrained(checkpoint).to(device).eval()

    # Reuse the exact catalog cache from the winning experiment.
    catalog_vectors = load_or_encode_catalog(
        item_ids,
        dense_catalog_texts,
        tokenizer,
        model,
        device,
        model_key=f"fine-tuned-contriever:{checkpoint_hash}",
    )

    write_submission(
        item_ids,
        catalog_vectors,
        tokenizer,
        model,
        device,
    )


if __name__ == "__main__":
    main()