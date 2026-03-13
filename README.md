# Movie Recommendation System

Personalized movie recommendations using embedding-based similarity search.

Takes your Netflix/Amazon Prime viewing history (CSV) and returns recommendations
grouped by genre — powered by TMDB metadata, sentence-transformers embeddings, and FAISS.

## Setup

```bash
cp .env.example .env
# fill in TMDB_API_KEY and OMDB_API_KEY

pip install -e .

# Build the movie index (one-time, ~15k movies)
python scripts/build_index.py
```

## Run locally

```bash
uvicorn api.main:app --reload
```

## API

See [PLAN.md](PLAN.md) for full API spec.

Live endpoint: _TBD after Railway deploy_

## Project structure

See [PLAN.md](PLAN.md) for architecture and [EXECUTION.md](EXECUTION.md) for build status.
