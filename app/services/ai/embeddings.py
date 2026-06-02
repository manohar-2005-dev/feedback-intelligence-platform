"""
app/services/ai/embeddings.py

Sentence embedding generation using sentence-transformers.

MODEL: all-MiniLM-L6-v2
- 22M parameters — very lightweight
- 384-dimensional embeddings
- Runs on CPU in ~50ms per sentence
- Excellent semantic understanding
- Industry standard for production RAG systems

WHY EMBEDDINGS IN A FEEDBACK PLATFORM?
1. Find similar past feedback instantly
   "My headphones broke" finds all headphone complaints
   even if worded completely differently

2. Cluster feedback by topic automatically
   No manual tagging needed

3. Power RAG retrieval
   Give LLM relevant context before analysis

4. Detect duplicate feedback
   Same complaint submitted multiple times

VECTOR DIMENSIONS: 384
Each embedding is a list of 384 floats.
Distance between vectors = semantic similarity.
Cosine similarity > 0.85 = very similar meaning.
"""

from sentence_transformers import SentenceTransformer
import numpy as np
from app.core.logging import get_logger

logger = get_logger(__name__)

# ─────────────────────────────────────────
# MODEL — loaded once, reused everywhere
# ─────────────────────────────────────────
_embedding_model = None


def get_embedding_model() -> SentenceTransformer:
    """
    Lazy load embedding model.
    First call downloads and loads (~50MB).
    Subsequent calls return cached instance.
    """
    global _embedding_model

    if _embedding_model is None:
        logger.info(
            "loading_embedding_model",
            model="all-MiniLM-L6-v2"
        )
        _embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
        logger.info("embedding_model_loaded")

    return _embedding_model


def generate_embedding(text: str) -> list[float]:
    """
    Generate semantic embedding for a single text.

    Returns:
        List of 384 floats representing semantic meaning.

    USAGE:
        embedding = generate_embedding("slow delivery")
        # Store in ChromaDB for later retrieval
    """
    try:
        model = get_embedding_model()

        # encode() returns numpy array
        # tolist() converts to Python list for JSON serialization
        embedding = model.encode(text, normalize_embeddings=True)

        logger.info(
            "embedding_generated",
            text_length=len(text),
            dimensions=len(embedding)
        )

        return embedding.tolist()

    except Exception as e:
        logger.error("embedding_generation_failed", error=str(e))
        # Return zero vector on failure
        # Downstream systems handle zero vectors gracefully
        return [0.0] * 384


def generate_embeddings_batch(texts: list[str]) -> list[list[float]]:
    """
    Generate embeddings for multiple texts at once.

    WHY BATCH PROCESSING?
    Processing 100 texts one by one = 100 × 50ms = 5 seconds
    Processing 100 texts in batch = ~200ms total

    Batch processing shares GPU/CPU computation efficiently.
    Always batch when processing multiple items.

    USAGE:
        embeddings = generate_embeddings_batch(["text1", "text2"])
    """
    try:
        model = get_embedding_model()

        embeddings = model.encode(
            texts,
            normalize_embeddings=True,
            batch_size=32,          # process 32 at a time
            show_progress_bar=False
        )

        logger.info(
            "embeddings_batch_generated",
            count=len(texts),
            dimensions=embeddings.shape[1]
        )

        return embeddings.tolist()

    except Exception as e:
        logger.error("batch_embedding_failed", error=str(e))
        return [[0.0] * 384 for _ in texts]


def compute_similarity(embedding1: list[float], embedding2: list[float]) -> float:
    """
    Compute cosine similarity between two embeddings.

    Returns float 0.0 to 1.0:
    - 1.0 = identical meaning
    - 0.85+ = very similar
    - 0.70+ = somewhat related
    - <0.5 = different topics

    WHY COSINE SIMILARITY?
    Measures the angle between vectors — not their magnitude.
    Works better than euclidean distance for text.
    Standard metric for semantic similarity.
    """
    vec1 = np.array(embedding1)
    vec2 = np.array(embedding2)

    # Cosine similarity formula
    similarity = np.dot(vec1, vec2) / (
        np.linalg.norm(vec1) * np.linalg.norm(vec2)
    )

    return float(round(similarity, 4))