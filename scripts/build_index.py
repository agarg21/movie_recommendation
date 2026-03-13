"""
One-time script to build the FAISS movie index.

Fetches movies from TMDB, embeds them, saves the index to data/movie_index/.

Usage:
    # Default: Hollywood + all languages, 300 pages (~6k movies)
    python scripts/build_index.py

    # Recommended: Hollywood + dedicated Bollywood pass
    python scripts/build_index.py --hollywood-pages 300 --bollywood-pages 100

    # Quick test run
    python scripts/build_index.py --hollywood-pages 50 --bollywood-pages 20
"""

import argparse
import asyncio
import json
import sys
from pathlib import Path

from tqdm import tqdm

# Allow running from project root
sys.path.insert(0, str(Path(__file__).parent.parent))

from engine.embedder import embed_texts
from engine.indexer import INDEX_DIR, build_index, save_index
from engine.tmdb import TMDBClient


async def fetch_all_movie_ids(
    client: TMDBClient,
    n_pages: int,
    min_votes: int,
    language: str | None = None,
    existing_ids: set[int] | None = None,
) -> list[int]:
    """Fetch movie IDs from TMDB Discover across multiple pages."""
    all_ids = []
    label = f"lang={language}" if language else "all languages"
    print(f"Fetching movie IDs from TMDB ({n_pages} pages, {label})...")
    for page in tqdm(range(1, n_pages + 1)):
        try:
            ids = await client.discover_movies(page=page, min_vote_count=min_votes, language=language)
            all_ids.extend(ids)
        except Exception as e:
            print(f"  Warning: page {page} failed: {e}")
        await asyncio.sleep(0.05)

    # Deduplicate, skipping IDs we already have
    seen = existing_ids.copy() if existing_ids else set()
    unique = []
    for id_ in all_ids:
        if id_ not in seen:
            seen.add(id_)
            unique.append(id_)
    print(f"  Got {len(unique)} new unique movie IDs")
    return unique


async def fetch_details_batch(client: TMDBClient, tmdb_ids: list[int]) -> list:
    """Fetch full metadata for a list of TMDB IDs with progress bar."""
    sem = asyncio.Semaphore(8)
    movies = []
    failed = 0

    async def fetch_one(tmdb_id: int):
        nonlocal failed
        async with sem:
            try:
                meta = await client.get_movie_details(tmdb_id)
                return meta
            except Exception:
                failed += 1
                return None

    print(f"Fetching full metadata for {len(tmdb_ids)} movies (this includes IMDB ratings)...")
    tasks = [fetch_one(id_) for id_ in tmdb_ids]

    with tqdm(total=len(tasks)) as pbar:
        results = []
        for coro in asyncio.as_completed(tasks):
            result = await coro
            if result is not None:
                results.append(result)
            pbar.update(1)

    print(f"  Fetched {len(results)} movies ({failed} failed)")
    return results


async def main(hollywood_pages: int, bollywood_pages: int, min_votes: int):
    INDEX_DIR.mkdir(parents=True, exist_ok=True)

    client = TMDBClient()
    try:
        # Pass 1: Hollywood / global popular movies
        hollywood_ids = await fetch_all_movie_ids(
            client, hollywood_pages, min_votes, language=None
        )

        # Pass 2: Bollywood (Hindi) — dedicated pass to ensure coverage
        # Use existing IDs to avoid re-fetching duplicates
        bollywood_ids = await fetch_all_movie_ids(
            client, bollywood_pages, min_votes=50,  # lower vote threshold for Bollywood
            language="hi", existing_ids=set(hollywood_ids)
        )

        all_ids = hollywood_ids + bollywood_ids
        print(f"\nTotal unique IDs: {len(all_ids)} ({len(hollywood_ids)} global + {len(bollywood_ids)} Bollywood-specific)")

        # Fetch full metadata for all IDs
        movies = await fetch_details_batch(client, all_ids)
    finally:
        await client.close()

    movies = [m for m in movies if m.title and m.year > 0 and m.overview]
    print(f"  {len(movies)} movies with complete data")

    # Embed all movies
    print("Embedding movies...")
    text_blobs = [m.text_blob for m in movies]
    embeddings = embed_texts(text_blobs, batch_size=128, show_progress=True)

    # Build and save index
    print("Building FAISS index...")
    index = build_index(movies, embeddings)
    save_index(index, movies)

    # Summary
    from collections import Counter
    lang_counts = Counter(m.original_language for m in movies)
    print(f"\nDone! Index contains {index.ntotal} movies.")
    print(f"Language breakdown: {dict(lang_counts.most_common(5))}")
    print(f"Index saved to {INDEX_DIR}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build movie recommendation index")
    parser.add_argument("--hollywood-pages", type=int, default=300,
                        help="TMDB pages for global/Hollywood (20 movies each)")
    parser.add_argument("--bollywood-pages", type=int, default=100,
                        help="TMDB pages for Hindi/Bollywood specifically")
    parser.add_argument("--min-votes", type=int, default=100,
                        help="Minimum TMDB vote count for global pass")
    args = parser.parse_args()

    asyncio.run(main(args.hollywood_pages, args.bollywood_pages, args.min_votes))
