"""
One-time script to build the FAISS movie index.

Fetches ~10k popular movies from TMDB, embeds them, saves the index to data/movie_index/.

Usage:
    python scripts/build_index.py [--pages 50] [--min-votes 200]

Default: 250 pages × 20 movies/page = 5,000 movies (fast, ~20-30 min)
For a larger index: --pages 500 = ~10,000 movies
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


async def fetch_all_movie_ids(client: TMDBClient, n_pages: int, min_votes: int) -> list[int]:
    """Fetch movie IDs from TMDB Discover across multiple pages."""
    all_ids = []
    print(f"Fetching movie IDs from TMDB ({n_pages} pages)...")
    for page in tqdm(range(1, n_pages + 1)):
        try:
            ids = await client.discover_movies(page=page, min_vote_count=min_votes)
            all_ids.extend(ids)
        except Exception as e:
            print(f"  Warning: page {page} failed: {e}")
        await asyncio.sleep(0.05)  # gentle rate limiting between pages

    # Deduplicate
    seen = set()
    unique = []
    for id_ in all_ids:
        if id_ not in seen:
            seen.add(id_)
            unique.append(id_)
    print(f"  Got {len(unique)} unique movie IDs")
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


async def main(n_pages: int, min_votes: int):
    INDEX_DIR.mkdir(parents=True, exist_ok=True)

    # Check for existing partial progress
    partial_file = INDEX_DIR / "partial_metadata.json"

    client = TMDBClient()
    try:
        # Step 1: Get all movie IDs
        tmdb_ids = await fetch_all_movie_ids(client, n_pages, min_votes)

        # Step 2: Fetch full metadata
        movies = await fetch_details_batch(client, tmdb_ids)
    finally:
        await client.close()

    # Filter out movies with missing critical data
    movies = [m for m in movies if m.title and m.year > 0 and m.overview]
    print(f"  {len(movies)} movies with complete data")

    # Save partial metadata for inspection/debugging
    with open(partial_file, "w") as f:
        json.dump(
            [{"title": m.title, "year": m.year, "imdb": m.imdb_rating, "genres": m.genres}
             for m in movies],
            f, indent=2
        )

    # Step 3: Embed all movies
    print("Embedding movies (this is the slow part)...")
    text_blobs = [m.text_blob for m in movies]
    embeddings = embed_texts(text_blobs, batch_size=128, show_progress=True)

    # Step 4: Build and save index
    print("Building FAISS index...")
    index = build_index(movies, embeddings)
    save_index(index, movies)

    print(f"\nDone! Index contains {index.ntotal} movies.")
    print(f"Index saved to {INDEX_DIR}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build movie recommendation index")
    parser.add_argument("--pages", type=int, default=250, help="Number of TMDB pages to fetch (20 movies each)")
    parser.add_argument("--min-votes", type=int, default=200, help="Minimum TMDB vote count")
    args = parser.parse_args()

    asyncio.run(main(args.pages, args.min_votes))
