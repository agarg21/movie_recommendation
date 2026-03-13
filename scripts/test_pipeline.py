"""
Quick end-to-end test of the recommendation pipeline.
Uses a sample of movies from the AG Netflix history.
"""
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from engine.recommender import RecommendationFilters, recommend

SAMPLE_HISTORY = [
    "Andhadhun", "Badla", "Talvar", "Drishyam", "A Wednesday",
    "12th Fail", "Dangal", "Sanju", "King Richard",
    "Tenet", "Interstellar", "Dune",
    "The Dark Knight", "Batman Begins",
    "The Social Network", "The Big Short",
    "Masaan", "Dear Zindagi", "Kapoor & Sons",
    "Band Baaja Baaraat", "Jab We Met",
    "RRR", "Lagaan", "Chak De! India",
]


async def main():
    print("=" * 60)
    print("Movie Recommendation Pipeline Test")
    print("=" * 60)
    print(f"Watch history: {len(SAMPLE_HISTORY)} movies\n")

    filters = RecommendationFilters(
        min_year=2010,
        min_imdb=7.0,
        top_n_per_genre=4,
    )

    result = await recommend(SAMPLE_HISTORY, filters)

    print(f"\nResults: {result.clusters_found} taste clusters found")
    print(f"Resolved {result.watch_history_size} / {len(SAMPLE_HISTORY)} movies from TMDB\n")

    print("=" * 60)
    print("RECOMMENDATIONS BY GENRE")
    print("=" * 60)
    for genre_group in result.genres:
        print(f"\n[{genre_group.name}]")
        for m in genre_group.movies:
            print(f"  • {m['title']} ({m['year']}) — IMDB {m['imdb_rating']} | score {m['similarity_score']:.3f}")
            print(f"    Genres: {', '.join(m['genres'][:3])}")

    if result.unexplored_genres:
        print("\n" + "=" * 60)
        print("UNEXPLORED GENRES (new territory for you)")
        print("=" * 60)
        for genre_group in result.unexplored_genres:
            print(f"\n[{genre_group.name}]")
            for m in genre_group.movies:
                print(f"  • {m['title']} ({m['year']}) — IMDB {m['imdb_rating']}")


if __name__ == "__main__":
    asyncio.run(main())
