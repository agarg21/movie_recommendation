"""
Main recommendation pipeline.

Orchestrates: parse → enrich with TMDB → embed → cluster → search index → filter → return
"""

import asyncio
from dataclasses import dataclass

import numpy as np

from engine.clusterer import cluster_watch_history, label_cluster
from engine.embedder import embed_texts
from engine.indexer import load_index, search
from engine.tmdb import MovieMetadata, TMDBClient


@dataclass
class RecommendationFilters:
    min_year: int = 2010
    min_imdb: float = 7.0
    languages: list[str] | None = None   # e.g. ["en", "hi"] — None means all
    top_n_per_genre: int = 5


@dataclass
class GenreRecommendations:
    name: str
    movies: list[dict]


@dataclass
class RecommendationResult:
    genres: list[GenreRecommendations]
    unexplored_genres: list[GenreRecommendations]
    watch_history_size: int
    clusters_found: int


# Genres that typically indicate unexplored territory for most users
_NICHE_GENRES = {"Horror", "Western", "War", "Animation", "Documentary", "Music", "Foreign"}


async def _enrich_titles(titles: list[str], client: TMDBClient) -> list[MovieMetadata]:
    """Fetch TMDB metadata for a list of titles concurrently (with semaphore to avoid rate limits)."""
    sem = asyncio.Semaphore(5)

    async def fetch(title: str) -> MovieMetadata | None:
        async with sem:
            return await client.fetch_metadata_for_title(title)

    tasks = [fetch(t) for t in titles]
    results = await asyncio.gather(*tasks, return_exceptions=True)
    return [r for r in results if isinstance(r, MovieMetadata)]


def _deduplicate(movies: list[dict]) -> list[dict]:
    seen = set()
    out = []
    for m in movies:
        if m["tmdb_id"] not in seen:
            seen.add(m["tmdb_id"])
            out.append(m)
    return out


async def recommend(
    watched_titles: list[str],
    filters: RecommendationFilters | None = None,
) -> RecommendationResult:
    """
    Full recommendation pipeline.

    watched_titles: list of movie title strings from the user's history
    filters: hard filters to apply on recommendations
    """
    if filters is None:
        filters = RecommendationFilters()

    # Load pre-built index
    index, index_metadata = load_index()

    # Enrich watched titles with TMDB metadata
    client = TMDBClient()
    try:
        print(f"Fetching TMDB metadata for {len(watched_titles)} watched movies...")
        watched_movies = await _enrich_titles(watched_titles, client)
        print(f"  Resolved {len(watched_movies)} / {len(watched_titles)} titles")
    finally:
        await client.close()

    if not watched_movies:
        return RecommendationResult(genres=[], unexplored_genres=[], watch_history_size=0, clusters_found=0)

    # Embed watched movies
    text_blobs = [m.text_blob for m in watched_movies]
    print(f"Embedding {len(text_blobs)} watched movies...")
    watched_embeddings = embed_texts(text_blobs, show_progress=True)

    # IDs to exclude from recommendations (already watched)
    watched_ids = {m.tmdb_id for m in watched_movies}
    watched_titles_lower = {m.title.lower() for m in watched_movies}

    # Cluster watch history → taste sub-profiles
    print("Clustering watch history...")
    labels, centroids = cluster_watch_history(watched_embeddings)
    n_clusters = len(centroids)
    print(f"  Found {n_clusters} taste clusters")

    # Group watched movies by cluster for genre labeling
    cluster_movies: dict[int, list] = {i: [] for i in range(n_clusters)}
    for movie, label in zip(watched_movies, labels):
        cluster_movies[int(label)].append({
            "tmdb_id": movie.tmdb_id,
            "title": movie.title,
            "genres": movie.genres,
        })

    # Search index for each cluster centroid
    genre_recs: list[GenreRecommendations] = []
    unexplored_recs: list[GenreRecommendations] = []

    # Collect all genres user has watched (for unexplored detection)
    watched_genre_set: set[str] = set()
    for m in watched_movies:
        watched_genre_set.update(m.genres)

    all_recommended_ids: set[int] = set()
    used_labels: set[str] = set()

    for cluster_idx, centroid in enumerate(centroids):
        cluster_label = label_cluster(cluster_movies[cluster_idx], used_labels)
        used_labels.add(cluster_label)

        results = search(
            index=index,
            metadata=index_metadata,
            query_vector=centroid,
            top_k=filters.top_n_per_genre * 3,  # fetch extra, we'll trim
            exclude_tmdb_ids=watched_ids | all_recommended_ids,
            min_year=filters.min_year,
            min_imdb=filters.min_imdb,
            languages=filters.languages,
        )

        # Further exclude by title match (handles duplicates from title search)
        results = [r for r in results if r["title"].lower() not in watched_titles_lower]
        results = _deduplicate(results)
        results = results[:filters.top_n_per_genre]

        for r in results:
            all_recommended_ids.add(r["tmdb_id"])

        if results:
            genre_recs.append(GenreRecommendations(name=cluster_label, movies=results))

    # Unexplored genres: find niche genres with fewer watches than 3% of history
    # Cap at 5 so even heavy watchers get unexplored suggestions
    niche_threshold = min(5, max(1, len(watched_movies) // 33))
    niche_counts = {g: sum(1 for m in watched_movies if g in m.genres) for g in _NICHE_GENRES}
    # Sort by least watched, take bottom 3
    sorted_niche = sorted(niche_counts.items(), key=lambda x: x[1])
    unwatched_niche = {g for g, c in sorted_niche[:3]}

    # Use overall mean taste vector to find unexplored genre movies
    mean_vector = np.mean(watched_embeddings, axis=0)
    mean_vector = (mean_vector / np.linalg.norm(mean_vector)).astype(np.float32)

    for genre in list(unwatched_niche)[:3]:
        # For unexplored genres, we can't rely on cosine similarity to the mean vector
        # (which is biased toward watched genres). Instead, directly scan index metadata
        # for the best-rated movies in this genre that the user hasn't seen.
        genre_candidates = [
            m for m in index_metadata
            if genre in m.get("genres", [])
            and m.get("tmdb_id") not in watched_ids
            and m.get("tmdb_id") not in all_recommended_ids
            and m.get("year", 0) >= filters.min_year
            and m.get("imdb_rating", 0) >= filters.min_imdb
        ]
        if filters.languages:
            genre_candidates = [
                m for m in genre_candidates
                if m.get("original_language") in filters.languages
            ]

        # Sort by IMDB rating descending
        genre_candidates.sort(key=lambda m: m.get("imdb_rating", 0), reverse=True)
        results = genre_candidates[:filters.top_n_per_genre]
        # Add a placeholder similarity score
        for r in results:
            r.setdefault("similarity_score", 0.0)

        if results:
            unexplored_recs.append(GenreRecommendations(name=f"{genre} (new for you)", movies=results))

    return RecommendationResult(
        genres=genre_recs,
        unexplored_genres=unexplored_recs,
        watch_history_size=len(watched_movies),
        clusters_found=n_clusters,
    )
