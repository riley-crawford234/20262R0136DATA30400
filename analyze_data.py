
import numpy as np
from tqdm import tqdm
from transformers import AutoTokenizer

from bm25_baseline import load_json, product_text, query_text

MODEL_NAME = "facebook/contriever"


def analyze_lengths(name, texts, tokenizer):
    lengths = []

    for start in tqdm(
        range(0, len(texts), 128),
        desc=f"Analyzing {name}"
    ):
        batch = texts[start:start + 128]

        encoded = tokenizer(
            batch,
            truncation=False,
            padding=False,
            verbose=False,
        )

        lengths.extend(len(ids) for ids in encoded["input_ids"])

    lengths = np.array(lengths)

    print(f"\n--- {name} ---")
    print(f"Total: {len(lengths):,}")
    print(f"Average tokens: {lengths.mean():.1f}")
    print(f"Median tokens: {np.median(lengths):.1f}")
    print(f"Maximum tokens: {lengths.max()}")
    print(f"90th percentile: {np.percentile(lengths, 90):.1f}")

    for limit in [128, 256, 512, 1024, 2048]:
        exceeded = (lengths > limit).sum()

        discarded = np.maximum(lengths - limit, 0).sum()
        discarded_pct = discarded / lengths.sum()

        print(
            f"Over {limit} tokens: "
            f"{exceeded:,}/{len(lengths):,} "
            f"({exceeded / len(lengths):.1%})"
        )

        print(f"  Tokens discarded: {discarded_pct:.1%}")


def dense_product_text(product):
    text = product_text(product)

    description = product.get("description")
    parts = description if isinstance(description, list) else [description]

    extra = " ".join(
        part.strip() for part in parts if isinstance(part, str)
    )

    return f"{text} {extra}".strip()


def main():
    catalog = load_json("catalog.json")
    train = load_json("train_gold.json")
    test = load_json("test_queries.json")

    print("\n--- Dataset sizes ---")
    print(f"Catalog products: {len(catalog):,}")
    print(f"Training queries: {len(train):,}")
    print(f"Test queries: {len(test):,}")

    print("\n--- Available fields ---")
    print("Catalog fields:", list(catalog[0].keys()))
    print("Training fields:", list(train[0].keys()))
    print("Test fields:", list(test[0].keys()))
    print("Review fields:", list(test[0]["reviews"][0].keys()))

    print("\n--- Category availability ---")

    for name, rows in [
        ("Catalog", catalog),
        ("Training", train),
        ("Test", test),
    ]:
        count = sum(bool(row.get("category_path")) for row in rows)

        print(
            f"{name}: {count:,}/{len(rows):,} "
            f"({count / len(rows):.1%})"
        )

    print("\n--- Example catalog product ---")
    print(catalog[0])

    print("\n--- Example test query ---")
    print(test[0])

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    analyze_lengths(
        "Joined training reviews",
        [query_text(row) for row in train],
        tokenizer,
    )

    analyze_lengths(
        "Joined test reviews",
        [query_text(row) for row in test],
        tokenizer,
    )

    analyze_lengths(
        "Catalog title and features",
        [product_text(product) for product in catalog],
        tokenizer,
    )

    analyze_lengths(
        "Catalog with descriptions",
        [dense_product_text(product) for product in catalog],
        tokenizer,
    )


if __name__ == "__main__":
    main()
