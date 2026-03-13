"""
FAISS index management.

Builds, saves, loads, and queries the candidate movie index.

The index stores embeddings of ~10-15k movies.
At query time, we search for nearest neighbors to a taste-profile vector.
"""

import json
import os
from pathlib import Path

import faiss
import numpy as np

from engine.tmdb import MovieMetadata

INDEX_DIR = Path(__file__).parent.parent / "data" / "movie_index"
INDEX_FILE = INDEX_DIR / "index.faiss"
METADATA_FILE = INDEX_DIR / "metadata.json"


def build_index(movies: list[MovieMetadata], embeddings: np.ndarray) -> faiss.IndexFlatIP:
    """
    Build an inner-product (cosine similarity) FAISS index.
    Embeddings must be L2-normalized (done by embedder.py).
    """
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)
    return index


def save_index(index: faiss.IndexFlatIP, movies: list[MovieMetadata]):
    """Persist the FAISS index and metadata to disk."""
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(INDEX_FILE))

    metadata = []
    for m in movies:
        metadata.append({
            "tmdb_id": m.tmdb_id,
            "imdb_id": m.imdb_id,
            "title": m.title,
            "year": m.year,
            "genres": m.genres,
            "overview": m.overview,
            "imdb_rating": m.imdb_rating,
            "popularity": m.popularity,
            "original_language": m.original_language,
            "director": m.director,
            "cast": m.cast,
        })
    with open(METADATA_FILE, "w") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    print(f"Saved index ({index.ntotal} vectors) to {INDEX_DIR}")


def load_index() -> tuple[faiss.IndexFlatIP, list[dict]]:
    """Load the FAISS index and metadata from disk."""
    if not INDEX_FILE.exists() or not METADATA_FILE.exists():
        raise FileNotFoundError(
            f"Index not found at {INDEX_DIR}. Run scripts/build_index.py first."
        )
    index = faiss.read_index(str(INDEX_FILE))
    with open(METADATA_FILE) as f:
        metadata = json.load(f)
    return index, metadata


def search(
    index: faiss.IndexFlatIP,
    metadata: list[dict],
    query_vector: np.ndarray,
    top_k: int = 50,
    exclude_tmdb_ids: set[int] | None = None,
    min_year: int = 2000,
    min_imdb: float = 0.0,
    languages: list[str] | None = None,
) -> list[dict]:
    """
    Search the index for movies similar to query_vector.
    Applies hard filters and returns enriched result dicts with similarity scores.
    """
    if query_vector.ndim == 1:
        query_vector = query_vector.reshape(1, -1)

    # Search more than top_k to account for filtered results
    search_k = min(top_k * 5, index.ntotal)
    scores, indices = index.search(query_vector, search_k)

    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx == -1:
            continue
        movie = metadata[idx]

        # Hard filters
        if exclude_tmdb_ids and movie["tmdb_id"] in exclude_tmdb_ids:
            continue
        if movie["year"] < min_year:
            continue
        if movie["imdb_rating"] < min_imdb:
            continue
        if languages and movie["original_language"] not in languages:
            continue

        results.append({**movie, "similarity_score": float(score)})

        if len(results) >= top_k:
            break

    return results
