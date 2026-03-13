# Execution Tracker

## Status Legend
- `[ ]` Not started
- `[~]` In progress
- `[x]` Done

---

## Phase 1 — Core Engine (Local)

Goal: Full recommendation pipeline working end-to-end on local machine.

### Setup
- [ ] `pyproject.toml` with dependencies
- [ ] `.env.example` with required API keys
- [ ] `README.md` with setup instructions

### Engine
- [ ] `engine/parser.py` — Netflix CSV parser
- [ ] `engine/parser.py` — Amazon Prime CSV parser
- [ ] `engine/tmdb.py` — fetch metadata by title (title → TMDB match → genres, plot, keywords)
- [ ] `engine/embedder.py` — text blob → vector (sentence-transformers)
- [ ] `engine/indexer.py` — FAISS index build + query
- [ ] `engine/clusterer.py` — KMeans on watch history vectors
- [ ] `engine/recommender.py` — full pipeline orchestration

### Scripts
- [ ] `scripts/build_index.py` — build FAISS index for 15k movies, save to `data/`

### Testing
- [ ] Manual test with `NetflixViewingHistory.csv`
- [ ] Verify recommendations are sensible for known taste profile

---

## Phase 2 — API

Goal: Hosted API accessible via HTTPS.

- [ ] `api/models.py` — Pydantic schemas
- [ ] `api/main.py` — FastAPI app with `/recommend` and `/health`
- [ ] Load FAISS index at startup (not per request)
- [ ] Validate OpenAPI spec looks clean
- [ ] Deploy to Railway
- [ ] Test live endpoint with curl
- [ ] Document the deployed URL in README

---

## Phase 3 — Co-Work Integration

Goal: Working skill in Claude Co-Work.

- [ ] Verify OpenAPI spec is sufficient for Co-Work to understand the API
- [ ] Write a clear skill description / prompt for Co-Work
- [ ] End-to-end test: upload CSV in Co-Work → get recommendations
- [ ] Support Amazon Prime CSV format in parser
- [ ] Document skill setup in README

---

## Backlog / Future Ideas

- [ ] Add `POST /profile` endpoint — returns just the taste profile without recommendations
      (useful for Co-Work to show "here's what we learned about your taste")
- [ ] Support user ratings (1-5 stars) as weights in the taste profile
- [ ] Cache TMDB lookups (Redis or simple file cache) to avoid rate limits
- [ ] Add a `why` field to each recommendation (call Claude API to generate explanation)
- [ ] Support more streaming services (Disney+, HBO Max CSV formats)
- [ ] Experiment with Claude embeddings vs sentence-transformers for quality comparison

---

## Decisions Log

| Date | Decision | Reason |
|------|----------|--------|
| 2026-03-12 | Skip MCP server | Co-Work is agentic, can call REST API directly |
| 2026-03-12 | Pre-build FAISS index | Avoid embedding 15k movies on every request |
| 2026-03-12 | sentence-transformers for embeddings | Free, CPU-friendly, good quality baseline |
| 2026-03-12 | Railway for hosting | Simplest free-tier deployment from GitHub |
| 2026-03-12 | Stateless API, no DB | Simpler ops, each request self-contained |
