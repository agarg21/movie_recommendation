from pydantic import BaseModel, Field


class Filters(BaseModel):
    min_year: int = Field(default=2010, ge=1900, le=2030)
    min_imdb: float = Field(default=7.0, ge=0.0, le=10.0)
    languages: list[str] | None = Field(
        default=None,
        description="ISO 639-1 language codes e.g. ['en', 'hi']. Null means all languages."
    )
    top_n_per_genre: int = Field(default=5, ge=1, le=20)


class RecommendRequest(BaseModel):
    viewing_history: list[str] = Field(
        ...,
        min_length=1,
        description="List of movie titles from viewing history"
    )
    filters: Filters = Field(default_factory=Filters)


class Movie(BaseModel):
    title: str
    year: int
    imdb_rating: float
    genres: list[str]
    overview: str
    director: str
    cast: list[str]
    similarity_score: float
    tmdb_id: int
    imdb_id: str


class GenreGroup(BaseModel):
    name: str
    movies: list[Movie]


class RecommendResponse(BaseModel):
    genres: list[GenreGroup]
    unexplored_genres: list[GenreGroup]
    watch_history_size: int
    clusters_found: int
