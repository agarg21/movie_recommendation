# Execution Tracker

## Status Legend
- `[ ]` Not started
- `[~]` In progress
- `[x]` Done

---

## Phase 1 — Core Engine (Local)

Goal: Full recommendation pipeline working end-to-end on local machine.

### Setup
- [x] `pyproject.toml` with dependencies
- [x] `.env.example` with required API keys
- [x] `README.md` with setup instructions

### Engine
- [x] `engine/parser.py` — Netflix CSV parser
- [x] `engine/parser.py` — Amazon Prime CSV parser
- [x] `engine/tmdb.py` — fetch metadata by title (title → TMDB match → genres, plot, keywords)
- [x] `engine/embedder.py` — text blob → vector (sentence-transformers all-MiniLM-L6-v2)
- [x] `engine/indexer.py` — FAISS IndexFlatIP build + query
- [x] `engine/clusterer.py` — KMeans on watch history vectors, distinct cluster labeling
- [x] `engine/recommender.py` — full pipeline orchestration + unexplored genre detection

### Scripts
- [x] `scripts/build_index.py` — builds FAISS index (5986 movies), saves to `data/`

### Testing
- [x] Manual test with `NetflixViewingHistory.csv` (854 movies resolved, 5 clusters)
- [x] Verified recommendations: Hacksaw Ridge, 1917, Bahubali, Amaran, Marriage Story

---

## Phase 2 — API

Goal: Hosted API accessible via HTTPS.

- [x] `api/models.py` — Pydantic schemas
- [x] `api/main.py` — FastAPI app with `/recommend`, `/recommend/csv`, `/health`
- [x] Load FAISS index at startup (not per request)
- [x] Validated OpenAPI spec at `/docs`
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
