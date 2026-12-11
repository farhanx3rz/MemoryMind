"""Fetch 996 real Wikipedia topic categories and article extracts for MemoryMind.

Expands the fixed taxonomy from 17 DEFAULT_LABELS to 1,013 categories and merges
real Wikipedia article intro extracts into backend/ml/data/starter_dataset.jsonl.

Usage:
    python backend/scripts/fetch_wikipedia_taxonomy.py
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import sys
import tempfile
from collections import deque
from pathlib import Path
from typing import Any

import httpx

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from ml import config  # noqa: E402
from ml.dataset import deduplicate_exact_records, normalize_text  # noqa: E402

WIKI_API = "https://en.wikipedia.org/w/api.php"
USER_AGENT = "MemoryMindDatasetBuilder/1.0 (https://github.com/farhanx3rz/MemoryMind)"
TARGET_NEW_CATEGORIES = 996
MIN_EXTRACTS_PER_CATEGORY = 3
MAX_EXTRACTS_PER_CATEGORY = 5
MIN_EXTRACT_CHARS = 80
MAX_CONCURRENCY = 5

ROOT_CATEGORIES = [
    "Main_topic_classifications",
    "Academic_disciplines",
    "Technology",
    "Science",
    "Arts",
    "Sports",
    "Society",
    "Health",
    "Geography",
    "Law",
    "Politics",
    "Economics",
    "Philosophy",
    "Culture",
    "Engineering",
    "Medicine",
    "Nature",
    "History",
    "Mathematics",
    "Computing",
]

NOISY_SUBSTRINGS = (
    "stub",
    "wikipedia",
    "articles",
    "lists of",
    "list of",
    "template",
    "categories",
    "portal",
    "redirect",
    "disambiguation",
    "commons",
    "wikidata",
    "wikiproject",
    "navbox",
    "infobox",
    "timeline",
    "births",
    "deaths",
    "establishments",
    "centuries",
    "decades",
    "millennia",
    "years",
    "works ",
    "people ",
    "albums",
    "films",
    "songs",
    "novels",
    "television",
    "video games",
    "companies established",
)

YEAR_OR_DIGITS_RE = re.compile(r"\b\d{3,4}\b")


def is_valid_category_name(name: str) -> bool:
    """Return True if a Wikipedia category name is a clean, general topic label."""
    if not name:
        return False
    if len(name) < 3 or len(name) > 60:
        return False
    if any(ch in name for ch in (":", "(", ")")):
        return False
    if YEAR_OR_DIGITS_RE.search(name):
        return False
    lowered = f" {name.lower()} "
    if any(phrase in lowered for phrase in (" by ", " in ", " of the ", " from ")):
        return False
    name_lower = name.lower()
    if any(sub in name_lower for sub in NOISY_SUBSTRINGS):
        return False
    return True


def clean_extract(text: str) -> str:
    """Normalize whitespace and drop disambiguation or short snippets."""
    cleaned = re.sub(r"\s+", " ", (text or "")).strip()
    if len(cleaned) < MIN_EXTRACT_CHARS:
        return ""
    if "may refer to:" in cleaned.lower():
        return ""
    return cleaned


async def api_get(
    client: httpx.AsyncClient,
    semaphore: asyncio.Semaphore,
    params: dict[str, Any],
    max_retries: int = 4,
) -> dict[str, Any] | None:
    """Execute a Wikipedia MediaWiki API GET with bounded concurrency and backoff."""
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


async def fetch_subcategories(
    client: httpx.AsyncClient,
    semaphore: asyncio.Semaphore,
    category_title: str,
) -> list[str]:
    """Fetch up to 50 subcategory names (without 'Category:' prefix) for a category."""
    data = await api_get(
        client,
        semaphore,
        {
            "action": "query",
            "list": "categorymembers",
            "cmtitle": f"Category:{category_title}",
            "cmtype": "subcat",
            "cmlimit": 50,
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
            subcats.append(title[len("Category:") :].strip())
    return subcats


async def fetch_category_extracts(
    client: httpx.AsyncClient,
    semaphore: asyncio.Semaphore,
    category_name: str,
) -> tuple[str, list[str]]:
    """Fetch up to MAX_EXTRACTS_PER_CATEGORY unique real article extracts for a category."""
    data = await api_get(
        client,
        semaphore,
        {
            "action": "query",
            "generator": "categorymembers",
            "gcmtitle": f"Category:{category_name}",
            "gcmtype": "page",
            "gcmnamespace": 0,
            "gcmlimit": 10,
            "prop": "extracts",
            "exintro": 1,
            "explaintext": 1,
            "exchars": 600,
            "exlimit": "max",
            "format": "json",
        },
    )
    if not data:
        return category_name, []

    pages = data.get("query", {}).get("pages", {})
    if not isinstance(pages, dict):
        return category_name, []

    extracts: list[str] = []
    seen_norm: set[str] = set()
    for page in pages.values():
        text = clean_extract(page.get("extract", ""))
        if not text:
            continue
        norm = normalize_text(text)
        if norm in seen_norm:
            continue
        seen_norm.add(norm)
        extracts.append(text)
        if len(extracts) >= MAX_EXTRACTS_PER_CATEGORY:
            break

    return category_name, extracts


async def collect_categories() -> tuple[list[str], list[dict[str, Any]]]:
    """Run BFS over Wikipedia categories until TARGET_NEW_CATEGORIES are accepted."""
    seen_categories_bfs: set[str] = set()
    accepted_keys: set[str] = {lbl.casefold() for lbl in config.DEFAULT_LABELS}
    new_labels: list[str] = []
    new_examples: list[dict[str, Any]] = []

    queue: deque[str] = deque(ROOT_CATEGORIES)
    for root in ROOT_CATEGORIES:
        seen_categories_bfs.add(root.replace("_", " ").casefold())

    semaphore = asyncio.Semaphore(MAX_CONCURRENCY)
    headers = {"User-Agent": USER_AGENT}

    async with httpx.AsyncClient(headers=headers, timeout=20.0) as client:
        while queue and len(new_labels) < TARGET_NEW_CATEGORIES:
            # Pull a batch of categories to expand & evaluate in parallel
            batch_size = min(20, len(queue))
            batch_cats = [queue.popleft() for _ in range(batch_size)]

            # 1) Fetch subcategories for BFS expansion
            subcat_tasks = [fetch_subcategories(client, semaphore, cat) for cat in batch_cats]
            subcat_lists = await asyncio.gather(*subcat_tasks)

            candidate_extract_targets: list[str] = []
            for parent_cat, subcats in zip(batch_cats, subcat_lists):
                # Also consider the parent category itself if not a root-with-underscores
                parent_display = parent_cat.replace("_", " ").strip()
                if is_valid_category_name(parent_display) and parent_display.casefold() not in accepted_keys:
                    candidate_extract_targets.append(parent_display)

                for sub in subcats:
                    sub_key = sub.casefold()
                    if sub_key not in seen_categories_bfs:
                        seen_categories_bfs.add(sub_key)
                        if is_valid_category_name(sub):
                            queue.append(sub)
                            if sub_key not in accepted_keys:
                                candidate_extract_targets.append(sub)

            # Deduplicate candidate targets within this batch
            unique_targets: list[str] = []
            batch_seen: set[str] = set()
            for t in candidate_extract_targets:
                k = t.casefold()
                if k not in accepted_keys and k not in batch_seen:
                    batch_seen.add(k)
                    unique_targets.append(t)

            if not unique_targets:
                continue

            # Process in smaller chunks so we stop immediately upon reaching TARGET_NEW_CATEGORIES
            chunk_size = 50
            for start_idx in range(0, len(unique_targets), chunk_size):
                if len(new_labels) >= TARGET_NEW_CATEGORIES:
                    break
                target_slice = unique_targets[start_idx : start_idx + chunk_size]
                extract_tasks = [fetch_category_extracts(client, semaphore, cat) for cat in target_slice]
                results = await asyncio.gather(*extract_tasks)

                for cat_name, extracts in results:
                    if len(new_labels) >= TARGET_NEW_CATEGORIES:
                        break
                    key = cat_name.casefold()
                    if key in accepted_keys:
                        continue
                    if len(extracts) >= MIN_EXTRACTS_PER_CATEGORY:
                        accepted_keys.add(key)
                        new_labels.append(cat_name)
                        for text in extracts:
                            new_examples.append({"text": text, "labels": [cat_name]})

                print(
                    f"[Progress] Accepted {len(new_labels)}/{TARGET_NEW_CATEGORIES} new categories "
                    f"(queue={len(queue)}, new_examples={len(new_examples)})",
                    flush=True,
                )

    if len(new_labels) < TARGET_NEW_CATEGORIES:
        raise RuntimeError(
            f"Only collected {len(new_labels)} categories, expected {TARGET_NEW_CATEGORIES}."
        )

    return new_labels, new_examples


def atomic_write_text(path: Path, content: str) -> None:
    """Write text atomically via temp file + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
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


def main() -> None:
    print(f"Starting Wikipedia taxonomy discovery (target: +{TARGET_NEW_CATEGORIES} categories)...")
    new_labels, new_examples = asyncio.run(collect_categories())

    all_labels = list(config.DEFAULT_LABELS) + new_labels
    assert len(all_labels) == len(config.DEFAULT_LABELS) + TARGET_NEW_CATEGORIES

    # Load existing starter_dataset.jsonl records directly
    existing_examples: list[dict[str, Any]] = []
    if config.TRAIN_FILE.exists():
        with config.TRAIN_FILE.open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    existing_examples.append(json.loads(line))

    combined = existing_examples + new_examples
    deduped, stats = deduplicate_exact_records(combined)

    # Verify every label has at least 1 example
    label_counts: dict[str, int] = {lbl: 0 for lbl in all_labels}
    for ex in deduped:
        for lbl in ex.get("labels", []):
            if lbl in label_counts:
                label_counts[lbl] += 1

    missing = [lbl for lbl, cnt in label_counts.items() if cnt == 0]
    if missing:
        raise RuntimeError(f"Labels with 0 examples after merge: {missing[:10]}")

    # Persist taxonomy_labels.json and starter_dataset.jsonl atomically
    atomic_write_text(
        config.LABELS_FILE,
        json.dumps(all_labels, indent=2, ensure_ascii=False) + "\n",
    )

    jsonl_lines = "\n".join(json.dumps(item, ensure_ascii=False) for item in deduped) + "\n"
    atomic_write_text(config.TRAIN_FILE, jsonl_lines)

    counts_vals = list(label_counts.values())
    print("\n--- Summary ---")
    print(f"Total labels:        {len(all_labels)} (default={len(config.DEFAULT_LABELS)}, new={len(new_labels)})")
    print(f"Existing examples:   {len(existing_examples)}")
    print(f"New wiki examples:   {len(new_examples)}")
    print(f"Merged/deduped rows: {len(deduped)} (duplicates merged={stats['exact_duplicates_removed']})")
    print(f"Min examples/label:  {min(counts_vals)}")
    print(f"Max examples/label:  {max(counts_vals)}")
    print(f"Saved labels to:     {config.LABELS_FILE}")
    print(f"Saved dataset to:    {config.TRAIN_FILE}")


if __name__ == "__main__":
    main()
