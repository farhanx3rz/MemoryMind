"""Expand Wikipedia examples per category in starter_dataset.jsonl (~25-30/class).

Fetches additional real Wikipedia article intro extracts for all non-default
categories in taxonomy_labels.json that have fewer than `--target` examples,
falling back to clean subcategories when direct pages are insufficient.
Checkpoints progress atomically every 200 categories so runs are resumable.

Usage:
    python -u backend/scripts/expand_wikipedia_examples.py --target 30
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import statistics
import sys
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

import httpx

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from ml import config  # noqa: E402
from ml.dataset import deduplicate_exact_records, normalize_text  # noqa: E402
from scripts.fetch_wikipedia_taxonomy import (  # noqa: E402
    USER_AGENT,
    WIKI_API,
    clean_extract,
    is_valid_category_name,
)

DEFAULT_TARGET = 30
MIN_GOAL = 25
MAX_CONCURRENCY = 6


def atomic_write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write JSONL atomically via temp file + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    content = "\n".join(json.dumps(item, ensure_ascii=False) for item in rows) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(content)
        os.replace(tmp_path, path)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


async def api_get(
    client: httpx.AsyncClient,
    semaphore: asyncio.Semaphore,
    params: dict[str, Any],
    max_retries: int = 4,
) -> dict[str, Any] | None:
    """Execute MediaWiki API GET with bounded concurrency and backoff."""
    for attempt in range(max_retries):
        async with semaphore:
            try:
                resp = await client.get(WIKI_API, params=params)
                if resp.status_code in (429, 500, 502, 503, 504):
                    retry_after = resp.headers.get("Retry-After")
                    delay = float(retry_after) if retry_after and retry_after.isdigit() else 1.0 * (2**attempt)
                    await asyncio.sleep(min(delay, 10.0))
                    continue
                if resp.status_code != 200:
                    return None
                return resp.json()
            except (httpx.HTTPError, ValueError):
                await asyncio.sleep(0.5 * (2**attempt))
    return None


async def fetch_extracts_for_single_category(
    client: httpx.AsyncClient,
    semaphore: asyncio.Semaphore,
    category_name: str,
    needed: int,
    existing_norm: set[str],
    max_hops: int = 4,
) -> list[str]:
    """Fetch up to `needed` unique article extracts from a Wikipedia category."""
    collected: list[str] = []
    seen_local: set[str] = set(existing_norm)
    cont_params: dict[str, Any] = {}

    for _ in range(max_hops):
        if len(collected) >= needed:
            break
        params: dict[str, Any] = {
            "action": "query",
            "generator": "categorymembers",
            "gcmtitle": f"Category:{category_name}",
            "gcmtype": "page",
            "gcmnamespace": 0,
            "gcmlimit": 50,
            "prop": "extracts",
            "exintro": 1,
            "explaintext": 1,
            "exchars": 500,
            "exlimit": 20,
            "format": "json",
            **cont_params,
        }
        data = await api_get(client, semaphore, params)
        if not data:
            break

        pages = data.get("query", {}).get("pages", {})
        if isinstance(pages, dict):
            for page in pages.values():
                text = clean_extract(page.get("extract", ""))
                if not text:
                    continue
                norm = normalize_text(text)
                if norm in seen_local:
                    continue
                seen_local.add(norm)
                collected.append(text)
                if len(collected) >= needed:
                    break

        cont = data.get("continue")
        if not isinstance(cont, dict) or not cont:
            break
        cont_params = {k: v for k, v in cont.items() if k != "continue"}
        if not cont_params:
            break

    return collected


async def fetch_subcategories(
    client: httpx.AsyncClient,
    semaphore: asyncio.Semaphore,
    category_name: str,
    limit: int = 10,
) -> list[str]:
    """Fetch up to `limit` clean subcategory names for fallback."""
    data = await api_get(
        client,
        semaphore,
        {
            "action": "query",
            "list": "categorymembers",
            "cmtitle": f"Category:{category_name}",
            "cmtype": "subcat",
            "cmlimit": limit,
            "format": "json",
        },
    )
    if not data:
        return []
    members = data.get("query", {}).get("categorymembers", [])
    subcats: list[str] = []
    for item in members:
        title = item.get("title", "")
        if title.startswith("Category:"):
            sub = title[len("Category:") :].strip()
            if is_valid_category_name(sub):
                subcats.append(sub)
    return subcats


async def expand_category(
    client: httpx.AsyncClient,
    semaphore: asyncio.Semaphore,
    category_name: str,
    current_count: int,
    target: int,
    existing_norms: set[str],
) -> tuple[str, list[str]]:
    """Expand one category up to `target` total examples, falling back to subcategories."""
    needed = max(0, target - current_count)
    if needed == 0:
        return category_name, []

    collected = await fetch_extracts_for_single_category(
        client, semaphore, category_name, needed=needed, existing_norm=existing_norms, max_hops=4
    )

    if current_count + len(collected) < MIN_GOAL:
        subcats = await fetch_subcategories(client, semaphore, category_name, limit=10)
        local_norms = set(existing_norms) | {normalize_text(t) for t in collected}
        for sub in subcats[:5]:
            rem = target - (current_count + len(collected))
            if rem <= 0:
                break
            sub_extracts = await fetch_extracts_for_single_category(
                client, semaphore, sub, needed=rem, existing_norm=local_norms, max_hops=2
            )
            for t in sub_extracts:
                local_norms.add(normalize_text(t))
                collected.append(t)

    return category_name, collected


async def run_expansion(target: int) -> None:
    if not config.TRAIN_FILE.exists():
        raise FileNotFoundError(f"Dataset not found: {config.TRAIN_FILE}")

    all_labels = list(config.LABELS)
    default_set = set(config.DEFAULT_LABELS)

    existing_rows: list[dict[str, Any]] = []
    with config.TRAIN_FILE.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                existing_rows.append(json.loads(line))

    counts = Counter(lbl for row in existing_rows for lbl in row.get("labels", []))
    norms_by_cat: dict[str, set[str]] = {}
    for row in existing_rows:
        norm = normalize_text(row["text"])
        for lbl in row.get("labels", []):
            norms_by_cat.setdefault(lbl, set()).add(norm)

    to_expand = [
        lbl for lbl in all_labels
        if lbl not in default_set and counts.get(lbl, 0) < target
    ]

    print(
        f"Loaded {len(existing_rows)} existing rows across {len(all_labels)} labels. "
        f"Categories needing expansion (< {target}): {len(to_expand)}",
        flush=True,
    )

    if not to_expand:
        print("All categories already meet target count.", flush=True)
        return

    semaphore = asyncio.Semaphore(MAX_CONCURRENCY)
    headers = {"User-Agent": USER_AGENT}
    accumulated_rows = list(existing_rows)
    total_added = 0

    async with httpx.AsyncClient(headers=headers, timeout=20.0) as client:
        batch_size = 50
        for start in range(0, len(to_expand), batch_size):
            batch = to_expand[start : start + batch_size]
            tasks = [
                expand_category(
                    client,
                    semaphore,
                    cat,
                    counts.get(cat, 0),
                    target,
                    norms_by_cat.get(cat, set()),
                )
                for cat in batch
            ]
            results = await asyncio.gather(*tasks)

            batch_added = 0
            for cat, new_texts in results:
                for text in new_texts:
                    accumulated_rows.append({"text": text, "labels": [cat]})
                    batch_added += 1
                    total_added += 1

            processed = min(start + batch_size, len(to_expand))
            print(
                f"[Progress] {processed}/{len(to_expand)} categories processed | "
                f"+{batch_added} batch examples | +{total_added} total new",
                flush=True,
            )

            # Checkpoint every 200 categories
            if processed % 200 == 0 and processed < len(to_expand):
                deduped, _ = deduplicate_exact_records(accumulated_rows)
                atomic_write_jsonl(config.TRAIN_FILE, deduped)
                accumulated_rows = deduped
                print(f"[Checkpoint] Saved {len(deduped)} deduplicated rows.", flush=True)

    deduped, stats = deduplicate_exact_records(accumulated_rows)
    atomic_write_jsonl(config.TRAIN_FILE, deduped)

    final_counts = Counter(lbl for row in deduped for lbl in row.get("labels", []))
    new_cats = [lbl for lbl in all_labels if lbl not in default_set]
    new_cat_counts = [final_counts.get(lbl, 0) for lbl in new_cats]
    size_mb = config.TRAIN_FILE.stat().st_size / (1024 * 1024)

    print("\n--- Expansion Summary ---")
    print(f"Total rows:          {len(deduped)} (duplicates merged={stats['exact_duplicates_removed']})")
    print(f"Dataset file size:   {size_mb:.2f} MB")
    print(
        f"New 996 categories:  min={min(new_cat_counts)}, "
        f"median={statistics.median(new_cat_counts):.1f}, "
        f"avg={sum(new_cat_counts)/len(new_cat_counts):.1f}, "
        f"max={max(new_cat_counts)}"
    )
    under_min = sum(1 for c in new_cat_counts if c < MIN_GOAL)
    print(f"Categories < {MIN_GOAL}:     {under_min} / {len(new_cats)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Expand Wikipedia examples per category.")
    parser.add_argument("--target", type=int, default=DEFAULT_TARGET, help="Target examples per category.")
    args = parser.parse_args()
    asyncio.run(run_expansion(target=args.target))


if __name__ == "__main__":
    main()
