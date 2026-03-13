"""
FastAPI application.

Endpoints:
    GET  /health
    POST /recommend   — main recommendation endpoint
    POST /recommend/csv — accepts raw CSV content + source + filters
"""

import asyncio
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware

from api.models import Filters, GenreGroup, Movie, RecommendRequest, RecommendResponse
from engine.indexer import load_index
from engine.parser import parse_viewing_history
from engine.recommender import RecommendationFilters, recommend

# Pre-load index at startup so first request isn't slow
_index = None
_metadata = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _index, _metadata
    print("Loading movie index...")
    try:
        _index, _metadata = load_index()
        print(f"Index loaded: {_index.ntotal} movies")
    except FileNotFoundError as e:
        print(f"WARNING: {e}")
        print("Recommendations will fail until index is built. Run: python scripts/build_index.py")
    yield


app = FastAPI(
    title="Movie Recommendation API",
    description=(
        "Personalized movie recommendations using embedding-based similarity search. "
        "Pass your Netflix or Amazon Prime viewing history and get back recommendations "
        "grouped by genre."
    ),
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def _to_response(result) -> RecommendResponse:
    def movies_to_pydantic(movies: list[dict]) -> list[Movie]:
        out = []
        for m in movies:
            out.append(Movie(
                title=m.get("title", ""),
                year=m.get("year", 0),
                imdb_rating=m.get("imdb_rating", 0.0),
                genres=m.get("genres", []),
                overview=m.get("overview", ""),
                director=m.get("director", ""),
                cast=m.get("cast", []),
                similarity_score=round(m.get("similarity_score", 0.0), 4),
                tmdb_id=m.get("tmdb_id", 0),
                imdb_id=m.get("imdb_id", ""),
            ))
        return out

    return RecommendResponse(
        genres=[
            GenreGroup(name=g.name, movies=movies_to_pydantic(g.movies))
            for g in result.genres
        ],
        unexplored_genres=[
            GenreGroup(name=g.name, movies=movies_to_pydantic(g.movies))
            for g in result.unexplored_genres
        ],
        watch_history_size=result.watch_history_size,
        clusters_found=result.clusters_found,
    )


@app.get("/health")
def health():
    index_size = _index.ntotal if _index else 0
    return {"status": "ok", "index_size": index_size}


@app.post("/recommend", response_model=RecommendResponse)
async def recommend_from_titles(body: RecommendRequest):
    """
    Get recommendations from a list of movie titles.
    Titles are typically extracted from a Netflix/Prime CSV by the caller.
    """
    if _index is None:
        raise HTTPException(status_code=503, detail="Index not loaded. Run scripts/build_index.py first.")

    filters = RecommendationFilters(
        min_year=body.filters.min_year,
        min_imdb=body.filters.min_imdb,
        languages=body.filters.languages,
        top_n_per_genre=body.filters.top_n_per_genre,
    )

    try:
        result = await recommend(body.viewing_history, filters)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    return _to_response(result)


@app.post("/recommend/csv", response_model=RecommendResponse)
async def recommend_from_csv(
    file: UploadFile = File(..., description="Netflix or Prime viewing history CSV"),
    source: str = Form(default="netflix", description="'netflix' or 'prime'"),
    min_year: int = Form(default=2010),
    min_imdb: float = Form(default=7.0),
    languages: str = Form(default="", description="Comma-separated language codes, e.g. 'en,hi'"),
    top_n_per_genre: int = Form(default=5),
):
    """
    Upload a CSV file directly and get recommendations.
    Useful for Co-Work / direct browser uploads.
    """
    if _index is None:
        raise HTTPException(status_code=503, detail="Index not loaded. Run scripts/build_index.py first.")

    content = (await file.read()).decode("utf-8")
    watched = parse_viewing_history(content, source=source)

    if not watched:
        raise HTTPException(status_code=400, detail="No movies found in CSV. Check the file format.")

    lang_list = [l.strip() for l in languages.split(",") if l.strip()] or None

    filters = RecommendationFilters(
        min_year=min_year,
        min_imdb=min_imdb,
        languages=lang_list,
        top_n_per_genre=top_n_per_genre,
    )

    titles = [m.title for m in watched]
    try:
        result = await recommend(titles, filters)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    return _to_response(result)
