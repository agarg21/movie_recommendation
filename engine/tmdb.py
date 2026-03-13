"""
TMDB API client.

Responsibilities:
- Search for a movie by title → get TMDB ID + basic metadata
- Fetch full movie details (genres, keywords, overview, etc.)
- Fetch a large pool of popular/top-rated movies for the candidate index
- Fetch IMDB ratings via OMDB
"""

import asyncio
import os
from dataclasses import dataclass, field

import httpx
from dotenv import load_dotenv

load_dotenv()

TMDB_API_KEY = os.getenv("TMDB_API_KEY")
OMDB_API_KEY = os.getenv("OMDB_API_KEY")

TMDB_BASE = "https://api.themoviedb.org/3"
OMDB_BASE = "https://www.omdbapi.com"


@dataclass
class MovieMetadata:
    tmdb_id: int
    imdb_id: str
    title: str
    year: int
    genres: list[str]
    keywords: list[str]
    overview: str
    tagline: str
    director: str
    cast: list[str]          # top 5 cast members
    imdb_rating: float
    popularity: float
    original_language: str
    text_blob: str = field(default="", repr=False)

    def __post_init__(self):
        if not self.text_blob:
            self.text_blob = _build_text_blob(self)


def _build_text_blob(m: "MovieMetadata") -> str:
    """
    Construct the text representation of a movie that will be embedded.
    Richer text = better similarity matching.
    """
    parts = [
        f"{m.title} ({m.year})",
        m.tagline,
        m.overview,
        "Genres: " + ", ".join(m.genres),
        "Keywords: " + ", ".join(m.keywords[:20]),
        "Director: " + m.director,
        "Cast: " + ", ".join(m.cast),
    ]
    return " | ".join(p for p in parts if p.strip(" |"))


class TMDBClient:
    def __init__(self):
        if not TMDB_API_KEY:
            raise ValueError("TMDB_API_KEY not set in environment")
        self._client = httpx.AsyncClient(
            base_url=TMDB_BASE,
            params={"api_key": TMDB_API_KEY},
            timeout=15.0,
        )
        self._omdb_client = httpx.AsyncClient(
            base_url=OMDB_BASE,
            timeout=10.0,
        )
        self._rate_limit_delay = 0.26  # ~4 req/s, well under TMDB's 40/s limit

    async def close(self):
        await self._client.aclose()
        await self._omdb_client.aclose()

    async def _get(self, path: str, **params) -> dict:
        await asyncio.sleep(self._rate_limit_delay)
        r = await self._client.get(path, params=params)
        r.raise_for_status()
        return r.json()

    async def search_movie(self, title: str, year: int | None = None) -> int | None:
        """Search by title, return TMDB ID of best match or None."""
        params: dict = {"query": title, "include_adult": False}
        if year:
            params["year"] = year
        data = await self._get("/search/movie", **params)
        results = data.get("results", [])
        if not results:
            return None
        return results[0]["id"]

    async def get_movie_details(self, tmdb_id: int) -> "MovieMetadata | None":
        """Fetch full metadata for a movie by TMDB ID."""
        try:
            data = await self._get(
                f"/movie/{tmdb_id}",
                append_to_response="keywords,credits,external_ids",
            )
        except httpx.HTTPStatusError:
            return None

        genres = [g["name"] for g in data.get("genres", [])]
        keywords = [k["name"] for k in data.get("keywords", {}).get("keywords", [])]

        director = ""
        cast = []
        credits = data.get("credits", {})
        for crew_member in credits.get("crew", []):
            if crew_member.get("job") == "Director":
                director = crew_member["name"]
                break
        for actor in credits.get("cast", [])[:5]:
            cast.append(actor["name"])

        imdb_id = (
            data.get("external_ids", {}).get("imdb_id", "")
            or data.get("imdb_id", "")
            or ""
        )
        release_date = data.get("release_date", "")
        year = int(release_date[:4]) if release_date else 0

        # Use TMDB vote_average as IMDB proxy (avoids OMDB rate limits at scale).
        # For popular movies this is within ~0.3 of IMDB. Fetch real IMDB rating
        # from OMDB only if OMDB key is set AND vote count is high enough to be reliable.
        vote_count = data.get("vote_count", 0)
        tmdb_rating = round(data.get("vote_average", 0.0), 1)
        if OMDB_API_KEY and imdb_id and vote_count >= 500:
            omdb_rating = await self._get_imdb_rating(imdb_id)
            imdb_rating = omdb_rating if omdb_rating > 0 else tmdb_rating
        else:
            imdb_rating = tmdb_rating

        return MovieMetadata(
            tmdb_id=tmdb_id,
            imdb_id=imdb_id,
            title=data.get("title", ""),
            year=year,
            genres=genres,
            keywords=keywords,
            overview=data.get("overview", ""),
            tagline=data.get("tagline", ""),
            director=director,
            cast=cast,
            imdb_rating=imdb_rating,
            popularity=data.get("popularity", 0.0),
            original_language=data.get("original_language", "en"),
        )

    async def _get_imdb_rating(self, imdb_id: str) -> float:
        """Fetch IMDB rating from OMDB."""
        if not OMDB_API_KEY or not imdb_id:
            return 0.0
        try:
            r = await self._omdb_client.get(
                "/", params={"i": imdb_id, "apikey": OMDB_API_KEY}
            )
            r.raise_for_status()
            data = r.json()
            rating_str = data.get("imdbRating", "N/A")
            return float(rating_str) if rating_str != "N/A" else 0.0
        except Exception:
            return 0.0

    async def fetch_metadata_for_title(self, title: str) -> "MovieMetadata | None":
        """Convenience: search by title then fetch full details."""
        tmdb_id = await self.search_movie(title)
        if not tmdb_id:
            return None
        return await self.get_movie_details(tmdb_id)

    async def discover_movies(
        self,
        page: int = 1,
        min_vote_count: int = 300,
        language: str | None = None,
    ) -> list[int]:
        """
        Fetch a page of popular movies from TMDB Discover.
        Returns list of TMDB IDs.
        language: ISO 639-1 code e.g. 'hi' for Hindi, 'en' for English.
                  None means all languages.
        """
        params: dict = {
            "sort_by": "popularity.desc",
            "page": page,
            "vote_count.gte": min_vote_count,
            "include_adult": False,
        }
        if language:
            params["with_original_language"] = language
        data = await self._get("/discover/movie", **params)
        return [m["id"] for m in data.get("results", [])]
