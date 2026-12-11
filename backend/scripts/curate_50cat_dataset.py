"""Curate a high-purity 50-category real dataset using independent TF-IDF centroids.

Removes cross-domain / misfiled Wikipedia subcategory articles by scoring all
candidate texts against L2-normalized TF-IDF category centroids and keeping
only articles whose assigned category is their top-1 TF-IDF match with a clear
margin. Tops up categories from Wikipedia when needed so all 50 categories stay
balanced at 400-500 clean real examples each.

Usage:
    python -u backend/scripts/curate_50cat_dataset.py --pool-target 800 --keep-target 450
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize as sk_normalize

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from ml import config  # noqa: E402
from ml.dataset import (  # noqa: E402
    deduplicate_exact_records,
    load_examples,
    normalize_text,
    split_examples,
    validate_splits,
)
from scripts.build_50cat_dataset import (  # noqa: E402
    ALL_50_LABELS,
    CATEGORY_SEEDS,
    MAX_CONCURRENCY,
    USER_AGENT,
    atomic_write_text,
    populate_label,
)


async def top_up_pool(
    existing_rows: list[dict[str, Any]],
    pool_target: int,
) -> list[dict[str, Any]]:
    """Fetch additional real Wikipedia extracts so each category has a rich candidate pool."""
    counts = Counter(lbl for row in existing_rows for lbl in row.get("labels", []))
    norms_by_label: dict[str, set[str]] = {}
    for row in existing_rows:
        norm = normalize_text(row["text"])
        for lbl in row.get("labels", []):
            norms_by_label.setdefault(lbl, set()).add(norm)

    needing = [lbl for lbl in ALL_50_LABELS if counts.get(lbl, 0) < pool_target]
    if not needing:
        return existing_rows

    print(f"Topping up {len(needing)} categories to candidate pool >= {pool_target}...", flush=True)
    semaphore = asyncio.Semaphore(MAX_CONCURRENCY)
    headers = {"User-Agent": USER_AGENT}
    all_rows = list(existing_rows)

    async with httpx.AsyncClient(headers=headers, timeout=20.0) as client:
        batch_size = 10
        for start in range(0, len(needing), batch_size):
            batch = needing[start : start + batch_size]
            tasks = [
                populate_label(
                    client,
                    semaphore,
                    lbl,
                    CATEGORY_SEEDS[lbl],
                    counts.get(lbl, 0),
                    pool_target,
                    norms_by_label.get(lbl, set()),
                )
                for lbl in batch
            ]
            results = await asyncio.gather(*tasks)
            for lbl, texts in results:
                for text in texts:
                    all_rows.append({"text": text, "labels": [lbl]})
            print(
                f"  Pool top-up progress: {min(start + batch_size, len(needing))}/{len(needing)} categories",
                flush=True,
            )

    return all_rows


def curate_with_tfidf(
    rows: list[dict[str, Any]],
    keep_target: int = 450,
    min_keep: int = 400,
    min_margin: float = 0.03,
    hard_min_margin: float = 0.025,
) -> list[dict[str, Any]]:
    """Filter candidate pool to domain-pure examples using independent TF-IDF centroids."""
    # Group candidate texts per label (preserving single-label or multi-label candidates)
    candidates_by_label: dict[str, list[str]] = {lbl: [] for lbl in ALL_50_LABELS}
    seen_per_label: dict[str, set[str]] = {lbl: set() for lbl in ALL_50_LABELS}
    for row in rows:
        text = row["text"].strip()
        norm = normalize_text(text)
        for lbl in row.get("labels", []):
            if lbl in candidates_by_label and norm not in seen_per_label[lbl]:
                seen_per_label[lbl].add(norm)
                candidates_by_label[lbl].append(text)

    # Build flat list for TF-IDF fitting
    all_texts: list[str] = []
    text_labels: list[int] = []
    for idx, lbl in enumerate(ALL_50_LABELS):
        for t in candidates_by_label[lbl]:
            all_texts.append(t)
            text_labels.append(idx)

    # Seed descriptions give each centroid an anchor in its own domain vocabulary
    seed_docs = [
        f"{lbl} " + " ".join(s.replace("_", " ") for s in CATEGORY_SEEDS[lbl])
        for lbl in ALL_50_LABELS
    ]

    print(f"Fitting TF-IDF vectorizer on {len(all_texts)} candidate texts...", flush=True)
    vectorizer = TfidfVectorizer(
        max_features=30000,
        ngram_range=(1, 2),
        sublinear_tf=True,
        stop_words="english",
    )
    X_texts = vectorizer.fit_transform(all_texts)
    X_seeds = vectorizer.transform(seed_docs)

    # Compute L2-normalized per-category TF-IDF centroids
    centroids = []
    text_labels_arr = np.array(text_labels)
    for idx in range(len(ALL_50_LABELS)):
        mask = text_labels_arr == idx
        cat_mean = np.asarray(X_texts[mask].mean(axis=0)).ravel()
        seed_vec = np.asarray(X_seeds[idx].toarray()).ravel()
        combined = cat_mean + 0.25 * seed_vec
        centroids.append(combined)

    C = sk_normalize(np.vstack(centroids), norm="l2")  # (50, V)
    # Cosine similarity of every candidate text against all 50 centroids
    sims = X_texts @ C.T  # (N, 50)

    # Score and rank candidates per category by margin over best competing category
    scored_by_label: dict[str, list[tuple[float, str]]] = {lbl: [] for lbl in ALL_50_LABELS}
    for i, lbl_idx in enumerate(text_labels):
        row_sims = sims[i]
        own_sim = float(row_sims[lbl_idx])
        other_max = float(np.max(np.delete(row_sims, lbl_idx)))
        margin = own_sim - other_max
        # Must be strict top-1 TF-IDF match (margin > 0)
        if margin > 0.0:
            scored_by_label[ALL_50_LABELS[lbl_idx]].append((margin, all_texts[i]))

    curated_rows: list[dict[str, Any]] = []
    for lbl in ALL_50_LABELS:
        items = sorted(scored_by_label[lbl], key=lambda x: x[0], reverse=True)
        strong = [t for m, t in items if m >= min_margin]
        if len(strong) >= min_keep:
            chosen = strong[:keep_target]
        else:
            # Relax margin down to hard_min_margin while still enforcing strict top-1 match
            relaxed = [t for m, t in items if m >= hard_min_margin]
            chosen = relaxed[:keep_target]

        for text in chosen:
            curated_rows.append({"text": text, "labels": [lbl]})
        print(
            f"  [{lbl:<34}] pool={len(candidates_by_label[lbl]):>3} -> pure={len(items):>3} -> kept={len(chosen):>3}",
            flush=True,
        )

    deduped, stats = deduplicate_exact_records(curated_rows)
    print(f"\nDeduplicated curated rows: {len(deduped)} (merged={stats['exact_duplicates_removed']})", flush=True)
    return deduped


def main() -> None:
    parser = argparse.ArgumentParser(description="Curate high-purity 50-category dataset.")
    parser.add_argument("--pool-target", type=int, default=800, help="Candidate pool size per category before TF-IDF filtering.")
    parser.add_argument("--keep-target", type=int, default=450, help="Target clean examples to keep per category.")
    parser.add_argument("--min-keep", type=int, default=400, help="Minimum clean examples per category.")
    parser.add_argument("--min-margin", type=float, default=0.03, help="Preferred TF-IDF top-1 margin.")
    parser.add_argument("--hard-min-margin", type=float, default=0.025, help="Hard floor TF-IDF top-1 margin.")
    args = parser.parse_args()

    existing_rows: list[dict[str, Any]] = []
    if config.TRAIN_FILE.exists():
        with config.TRAIN_FILE.open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    existing_rows.append(json.loads(line))

    expanded_pool = asyncio.run(top_up_pool(existing_rows, pool_target=args.pool_target))
    curated = curate_with_tfidf(
        expanded_pool,
        keep_target=args.keep_target,
        min_keep=args.min_keep,
        min_margin=args.min_margin,
        hard_min_margin=args.hard_min_margin,
    )

    atomic_write_text(
        config.LABELS_FILE,
        json.dumps(ALL_50_LABELS, indent=2, ensure_ascii=False) + "\n",
    )
    jsonl_content = "\n".join(json.dumps(item, ensure_ascii=False) for item in curated) + "\n"
    atomic_write_text(config.TRAIN_FILE, jsonl_content)

    # Verify zero leakage and balanced counts
    loaded = load_examples()
    splits = split_examples(loaded, seed=config.SEED)
    audit = validate_splits(splits)
    assert audit["is_leak_free"], "Leakage check failed!"

    counts = [audit["class_distribution"]["overall"][lbl] for lbl in ALL_50_LABELS]
    print(
        f"\nVerified {len(ALL_50_LABELS)} labels, {len(loaded)} total rows, "
        f"min={min(counts)}, median={statistics.median(counts):.1f}, max={max(counts)}, "
        f"is_leak_free={audit['is_leak_free']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
