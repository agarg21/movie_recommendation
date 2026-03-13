"""
Embedding engine.

Converts movie text blobs → dense vectors using sentence-transformers.
The model is loaded once and reused across calls.
"""

import numpy as np
from sentence_transformers import SentenceTransformer

# all-MiniLM-L6-v2: 384-dim, fast, good quality for semantic similarity
# Can swap for a larger model if quality needs improving
MODEL_NAME = "all-MiniLM-L6-v2"

_model: SentenceTransformer | None = None


def get_model() -> SentenceTransformer:
    global _model
    if _model is None:
        _model = SentenceTransformer(MODEL_NAME)
    return _model


def embed_texts(texts: list[str], batch_size: int = 64, show_progress: bool = False) -> np.ndarray:
    """
    Embed a list of text strings.
    Returns a float32 numpy array of shape (len(texts), embedding_dim).
    """
    model = get_model()
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=show_progress,
        convert_to_numpy=True,
        normalize_embeddings=True,  # L2-normalize for cosine similarity via dot product
    )
    return embeddings.astype(np.float32)


def embed_single(text: str) -> np.ndarray:
    """Embed a single text string. Returns shape (embedding_dim,)."""
    return embed_texts([text])[0]
