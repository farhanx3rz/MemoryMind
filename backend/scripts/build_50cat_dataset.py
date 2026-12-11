"""Build a balanced 50-category x 500-example real dataset for MemoryMind.

Uses the 17 original DEFAULT_LABELS + 33 curated broad Wikipedia categories
(50 total fixed categories) and ensures every category has at least 500 real
examples by topping up from Wikipedia article intro extracts (with subcategory
traversal when needed).

Usage:
    python -u backend/scripts/build_50cat_dataset.py --target 500
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import statistics
import subprocess
import sys
import tempfile
from collections import Counter, deque
from pathlib import Path
from typing import Any

import httpx

BACKEND_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = BACKEND_DIR.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from ml import config  # noqa: E402
from ml.dataset import deduplicate_exact_records, normalize_text  # noqa: E402

WIKI_API = "https://en.wikipedia.org/w/api.php"
USER_AGENT = "MemoryMindDatasetBuilder/1.0 (https://github.com/farhanx3rz/MemoryMind)"
MAX_CONCURRENCY = 8
MIN_EXTRACT_CHARS = 80

# 17 DEFAULT_LABELS + 33 curated broad categories = 50 fixed categories.
# Each entry maps label -> list of Wikipedia seed categories (without 'Category:').
CATEGORY_SEEDS: dict[str, list[str]] = {
    # --- Original 17 DEFAULT_LABELS ---
    "Artificial Intelligence": ["Artificial_intelligence", "Expert_systems", "Robotics", "Computer_vision", "Natural_language_processing"],
    "Machine Learning": ["Machine_learning", "Supervised_learning", "Unsupervised_learning", "Reinforcement_learning", "Classification_algorithms"],
    "Deep Learning": ["Deep_learning", "Artificial_neural_networks", "Convolutional_neural_networks", "Recurrent_neural_networks", "Generative_adversarial_networks"],
    "Large Language Models": ["Large_language_models", "Language_models", "Natural_language_processing", "Computational_linguistics", "Generative_artificial_intelligence"],
    "RAG": ["Information_retrieval", "Question_answering", "Search_engines", "Semantic_search", "Text_mining", "Knowledge_representation"],
    "Information Retrieval": ["Information_retrieval", "Search_engines", "Document_classification", "Text_mining", "Web_search_engines"],
    "Data Science": ["Data_science", "Data_analysis", "Data_mining", "Statistics", "Big_data", "Data_visualization"],
    "Programming": ["Computer_programming", "Programming_languages", "Software_engineering", "Algorithms", "Data_structures"],
    "Web Development": ["Web_development", "Web_frameworks", "Web_browsers", "HTML", "JavaScript", "Web_applications"],
    "Databases": ["Databases", "Database_management_systems", "Relational_databases", "NoSQL", "SQL", "Data_warehousing"],
    "Cloud Computing": ["Cloud_computing", "Virtualization", "Containerization", "DevOps", "Microservices", "Serverless_computing"],
    "Cybersecurity": ["Computer_security", "Cryptography", "Network_security", "Malware", "Information_security", "Authentication"],
    "Mathematics": ["Mathematics", "Algebra", "Calculus", "Geometry", "Number_theory", "Probability_theory", "Topology"],
    "Science": ["Science", "Scientific_method", "Natural_sciences", "Scientific_instruments", "Metrology", "Laboratory_techniques"],
    "Business": ["Business", "Management", "Marketing", "Entrepreneurship", "Supply_chain_management", "Corporate_strategy"],
    "Other": ["Everyday_life", "Hobbies", "Personal_life", "Crafts", "Home_improvement", "Pets"],
    "History": ["History", "Ancient_history", "Middle_Ages", "Modern_history", "World_War_II", "Renaissance", "Industrial_Revolution"],
    # --- 33 Curated Broad Categories ---
    "Physics": ["Physics", "Quantum_mechanics", "Classical_mechanics", "Thermodynamics", "Electromagnetism", "Optics", "Particle_physics"],
    "Chemistry": ["Chemistry", "Organic_chemistry", "Inorganic_chemistry", "Biochemistry", "Physical_chemistry", "Analytical_chemistry"],
    "Biology": ["Biology", "Genetics", "Evolutionary_biology", "Cell_biology", "Microbiology", "Botany", "Zoology"],
    "Astronomy & Space": ["Astronomy", "Spaceflight", "Planetary_science", "Cosmology", "Astrophysics", "Stars", "Exoplanets"],
    "Medicine & Health": ["Medicine", "Public_health", "Pharmacology", "Surgery", "Immunology", "Cardiology", "Epidemiology"],
    "Neuroscience & Psychology": ["Neuroscience", "Psychology", "Cognitive_science", "Mental_health", "Behavioral_neuroscience", "Clinical_psychology"],
    "Engineering": ["Engineering", "Mechanical_engineering", "Electrical_engineering", "Civil_engineering", "Aerospace_engineering", "Chemical_engineering"],
    "Hardware & Electronics": ["Computer_hardware", "Electronics", "Semiconductors", "Microprocessors", "Integrated_circuits", "Electronic_components"],
    "Networking & Distributed Systems": ["Computer_networking", "Distributed_computing", "Internet_protocols", "Operating_systems", "Parallel_computing", "Telecommunications"],
    "Economics": ["Economics", "Macroeconomics", "Microeconomics", "Economic_history", "International_economics", "Econometrics"],
    "Finance & Investing": ["Finance", "Financial_markets", "Banking", "Corporate_finance", "Investment", "Cryptocurrencies", "Accounting"],
    "Law & Legal Systems": ["Law", "Constitutional_law", "Criminal_law", "International_law", "Intellectual_property_law", "Contract_law", "Jurisprudence"],
    "Politics & Government": ["Politics", "Government", "International_relations", "Public_policy", "Political_ideologies", "Diplomacy", "Elections"],
    "Philosophy": ["Philosophy", "Ethics", "Epistemology", "Metaphysics", "Logic", "Political_philosophy", "Aesthetics"],
    "Education": ["Education", "Higher_education", "Pedagogy", "Educational_technology", "Curriculum", "Educational_psychology"],
    "Literature & Writing": ["Literature", "Literary_genres", "Poetry", "Literary_criticism", "Writing", "Novels", "Drama"],
    "Visual Arts & Design": ["Visual_arts", "Graphic_design", "Painting", "Sculpture", "Industrial_design", "Photography", "Typography"],
    "Architecture": ["Architecture", "Architectural_styles", "Urban_planning", "Structural_engineering", "Landscape_architecture", "Building_materials"],
    "Music": ["Music", "Music_theory", "Musical_genres", "Musical_instruments", "Music_history", "Composition", "Orchestras"],
    "Film & Television": ["Film", "Filmmaking", "Television", "Animation", "Film_genres", "Cinematography", "Screenwriting"],
    "Gaming & Esports": ["Video_games", "Video_game_genres", "Video_game_development", "Esports", "Board_games", "Role-playing_games"],
    "Sports": ["Sports", "Association_football", "Basketball", "Tennis", "Olympic_Games", "Athletics", "Cricket", "Baseball"],
    "Geography": ["Geography", "Physical_geography", "Human_geography", "Cartography", "Geomorphology", "Rivers", "Mountains"],
    "Environment & Climate": ["Environment", "Climate_change", "Ecology", "Renewable_energy", "Conservation", "Environmental_science", "Pollution"],
    "Food & Cooking": ["Food_and_drink", "Cooking", "Cuisine", "Nutrition", "Beverages", "Baking", "Spices"],
    "Travel & Tourism": ["Tourism", "Travel", "Hospitality_industry", "World_Heritage_Sites", "National_parks", "Ecotourism"],
    "Transportation & Automotive": ["Transport", "Automobiles", "Aviation", "Rail_transport", "Maritime_transport", "Public_transport", "Electric_vehicles"],
    "Sociology & Culture": ["Sociology", "Anthropology", "Culture", "Cultural_studies", "Social_movements", "Demographics", "Ethnography"],
    "Religion & Mythology": ["Religion", "Mythology", "Theology", "Comparative_religion", "Buddhism", "Christianity", "Islam", "Hinduism"],
    "Linguistics & Languages": ["Linguistics", "Languages", "Syntax", "Phonetics", "Semantics", "Historical_linguistics", "Morphology"],
    "Media & Journalism": ["Journalism", "Mass_media", "Publishing", "Broadcasting", "Advertising", "Newspapers", "Public_relations"],
    "Energy & Utilities": ["Energy", "Electricity", "Nuclear_power", "Fossil_fuels", "Power_stations", "Energy_storage", "Smart_grid"],
    "Agriculture & Forestry": ["Agriculture", "Agronomy", "Forestry", "Horticulture", "Livestock", "Soil_science", "Aquaculture"],
}

ALL_50_LABELS = list(CATEGORY_SEEDS.keys())
assert len(ALL_50_LABELS) == 50, f"Expected 50 labels, got {len(ALL_50_LABELS)}"
assert ALL_50_LABELS[:17] == list(config.DEFAULT_LABELS), "First 17 labels must match DEFAULT_LABELS"

NOISY_SUBCAT_TOKENS = (
    "stub", "wikipedia", "template", "portal", "wikiproject", "navbox",
    "infobox", "lists of", "list of", "articles", "redirects", "disambiguation",
    "commons", "wikidata", "births", "deaths", "people", "by country", "by year",
)


def clean_extract(text: str) -> str:
    cleaned = re.sub(r"\s+", " ", (text or "")).strip()
    if len(cleaned) < MIN_EXTRACT_CHARS:
        return ""
    if "may refer to:" in cleaned.lower():
        return ""
    return cleaned


def atomic_write_text(path: Path, content: str) -> None:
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


def load_original_base_examples() -> list[dict[str, Any]]:
    """Load the clean original 17-label starter_dataset.jsonl from git HEAD (or current file filtered)."""
    default_set = set(config.DEFAULT_LABELS)
    try:
        out = subprocess.check_output(
            ["git", "show", "HEAD:backend/ml/data/starter_dataset.jsonl"],
            cwd=str(REPO_ROOT),
            stderr=subprocess.DEVNULL,
        ).decode("utf-8")
        rows = [json.loads(line) for line in out.splitlines() if line.strip()]
        valid = [
            {"text": r["text"].strip(), "labels": [l for l in r["labels"] if l in default_set]}
            for r in rows
            if r.get("text") and any(l in default_set for l in r.get("labels", []))
        ]
        if valid:
            return valid
    except Exception:
        pass

    # Fallback: filter current file to ALL_50_LABELS
    allowed = set(ALL_50_LABELS)
    rows = []
    if config.TRAIN_FILE.exists():
        with config.TRAIN_FILE.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                item = json.loads(line)
                kept = [l for l in item.get("labels", []) if l in allowed]
                if kept and item.get("text"):
                    rows.append({"text": item["text"].strip(), "labels": kept})
    return rows


async def api_get(
    client: httpx.AsyncClient,
    semaphore: asyncio.Semaphore,
    params: dict[str, Any],
    max_retries: int = 4,
) -> dict[str, Any] | None:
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


async def fetch_pages_from_category(
    client: httpx.AsyncClient,
    semaphore: asyncio.Semaphore,
    wiki_cat: str,
    needed: int,
    seen_norms: set[str],
    max_hops: int = 6,
) -> list[str]:
    """Fetch up to `needed` unique article extracts from one Wikipedia category."""
    collected: list[str] = []
    cont_params: dict[str, Any] = {}

    for _ in range(max_hops):
        if len(collected) >= needed:
            break
        params: dict[str, Any] = {
            "action": "query",
            "generator": "categorymembers",
            "gcmtitle": f"Category:{wiki_cat}",
            "gcmtype": "page",
            "gcmnamespace": 0,
            "gcmlimit": 50,
            "prop": "extracts",
            "exintro": 1,
            "explaintext": 1,
            "exchars": 450,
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
                if norm in seen_norms:
                    continue
                seen_norms.add(norm)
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


async def fetch_subcats(
    client: httpx.AsyncClient,
    semaphore: asyncio.Semaphore,
    wiki_cat: str,
    limit: int = 25,
) -> list[str]:
    data = await api_get(
        client,
        semaphore,
        {
            "action": "query",
            "list": "categorymembers",
            "cmtitle": f"Category:{wiki_cat}",
            "cmtype": "subcat",
            "cmlimit": limit,
            "format": "json",
        },
    )
    if not data:
        return []
    out: list[str] = []
    for item in data.get("query", {}).get("categorymembers", []):
        title = item.get("title", "")
        if not title.startswith("Category:"):
            continue
        name = title[len("Category:") :].strip()
        lower = name.lower()
        if any(tok in lower for tok in NOISY_SUBCAT_TOKENS):
            continue
        out.append(name)
    return out


async def populate_label(
    client: httpx.AsyncClient,
    semaphore: asyncio.Semaphore,
    label: str,
    seeds: list[str],
    existing_count: int,
    target: int,
    existing_norms: set[str],
) -> tuple[str, list[str]]:
    """Collect real Wikipedia extracts for `label` until `existing_count + new >= target`."""
    needed = max(0, target - existing_count)
    if needed == 0:
        return label, []

    collected: list[str] = []
    seen_norms = set(existing_norms)
    visited_cats: set[str] = set()
    queue: deque[str] = deque(seeds)

    while queue and len(collected) < needed and len(visited_cats) < 60:
        cat = queue.popleft()
        cat_key = cat.replace("_", " ").casefold()
        if cat_key in visited_cats:
            continue
        visited_cats.add(cat_key)

        rem = needed - len(collected)
        got = await fetch_pages_from_category(
            client, semaphore, cat, needed=rem, seen_norms=seen_norms, max_hops=5
        )
        collected.extend(got)

        if len(collected) < needed and len(queue) < 40:
            subcats = await fetch_subcats(client, semaphore, cat, limit=20)
            for sc in subcats:
                if sc.replace("_", " ").casefold() not in visited_cats:
                    queue.append(sc)

    return label, collected


async def build_dataset(target: int) -> None:
    base_rows = load_original_base_examples()
    deduped_base, _ = deduplicate_exact_records(base_rows)
    counts = Counter(lbl for row in deduped_base for lbl in row.get("labels", []))
    norms_by_label: dict[str, set[str]] = {}
    for row in deduped_base:
        norm = normalize_text(row["text"])
        for lbl in row.get("labels", []):
            norms_by_label.setdefault(lbl, set()).add(norm)

    print(
        f"Base dataset loaded: {len(deduped_base)} rows across 17 default labels. "
        f"Building 50 categories x {target} examples each...",
        flush=True,
    )

    semaphore = asyncio.Semaphore(MAX_CONCURRENCY)
    headers = {"User-Agent": USER_AGENT}
    all_rows = list(deduped_base)

    async with httpx.AsyncClient(headers=headers, timeout=20.0) as client:
        batch_size = 10
        for start in range(0, len(ALL_50_LABELS), batch_size):
            batch = ALL_50_LABELS[start : start + batch_size]
            tasks = [
                populate_label(
                    client,
                    semaphore,
                    lbl,
                    CATEGORY_SEEDS[lbl],
                    counts.get(lbl, 0),
                    target,
                    norms_by_label.get(lbl, set()),
                )
                for lbl in batch
            ]
            results = await asyncio.gather(*tasks)
            for lbl, texts in results:
                for text in texts:
                    all_rows.append({"text": text, "labels": [lbl]})
                print(
                    f"  [{lbl:<34}] existing={counts.get(lbl, 0):>3} + added={len(texts):>3} = {counts.get(lbl, 0) + len(texts):>3}",
                    flush=True,
                )

    deduped, stats = deduplicate_exact_records(all_rows)

    atomic_write_text(
        config.LABELS_FILE,
        json.dumps(ALL_50_LABELS, indent=2, ensure_ascii=False) + "\n",
    )
    jsonl_content = "\n".join(json.dumps(item, ensure_ascii=False) for item in deduped) + "\n"
    atomic_write_text(config.TRAIN_FILE, jsonl_content)

    final_counts = Counter(lbl for row in deduped for lbl in row.get("labels", []))
    vals = [final_counts.get(lbl, 0) for lbl in ALL_50_LABELS]
    size_mb = config.TRAIN_FILE.stat().st_size / (1024 * 1024)

    print("\n--- 50-Category Dataset Summary ---")
    print(f"Total labels:        {len(ALL_50_LABELS)}")
    print(f"Total unique rows:   {len(deduped)} (merged duplicates={stats['exact_duplicates_removed']})")
    print(f"File size:           {size_mb:.2f} MB")
    print(f"Examples/category:   min={min(vals)}, median={statistics.median(vals):.1f}, avg={sum(vals)/len(vals):.1f}, max={max(vals)}")
    under = [(lbl, final_counts.get(lbl, 0)) for lbl in ALL_50_LABELS if final_counts.get(lbl, 0) < target]
    if under:
        print(f"Under {target}:           {under}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build 50-category x 500-example dataset.")
    parser.add_argument("--target", type=int, default=500, help="Target examples per category.")
    args = parser.parse_args()
    asyncio.run(build_dataset(target=args.target))


if __name__ == "__main__":
    main()
