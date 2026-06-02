"""
app/services/ai/vector_store.py

ChromaDB vector store for semantic search and RAG retrieval.

WHAT THIS DOES:
1. Stores feedback embeddings persistently
2. Retrieves semantically similar feedback
3. Powers RAG — gives LLM relevant context
4. Enables semantic search across all feedback

HOW CHROMADB WORKS:
- Collection = table (groups related embeddings)
- Document  = the original text
- Embedding = vector representation
- Metadata  = filterable fields (channel, sentiment, date)
- ID        = unique identifier (our feedback_id)

RETRIEVAL FLOW:
Query text → generate embedding → 
find N closest embeddings in ChromaDB →
return original documents + metadata
"""

import chromadb
from chromadb.config import Settings
from app.services.ai.embeddings import generate_embedding
from app.core.logging import get_logger

logger = get_logger(__name__)

# ─────────────────────────────────────────
# CHROMADB CLIENT
# Persistent = saves to disk between restarts
# In production, use ChromaDB server mode
# or switch to Pinecone/Weaviate for scale
# ─────────────────────────────────────────
_chroma_client = None
_feedback_collection = None

COLLECTION_NAME = "feedback_embeddings"
CHROMA_PERSIST_DIR = "./chroma_db"    # stored locally for development


def get_chroma_client():
    """Get or create ChromaDB client."""
    global _chroma_client

    if _chroma_client is None:
        logger.info("initializing_chromadb", path=CHROMA_PERSIST_DIR)

        _chroma_client = chromadb.PersistentClient(
            path=CHROMA_PERSIST_DIR,
            settings=Settings(
                anonymized_telemetry=False  # disable telemetry
            )
        )

        logger.info("chromadb_initialized")

    return _chroma_client


def get_feedback_collection():
    """
    Get or create the feedback embeddings collection.

    get_or_create_collection:
    - Creates collection if it doesn't exist
    - Returns existing collection if it does
    - Safe to call multiple times
    """
    global _feedback_collection

    if _feedback_collection is None:
        client = get_chroma_client()

        _feedback_collection = client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={
                "hnsw:space": "cosine",  # use cosine similarity
                "description": "Feedback semantic embeddings"
            }
        )

        logger.info(
            "collection_ready",
            name=COLLECTION_NAME,
            count=_feedback_collection.count()
        )

    return _feedback_collection


def store_feedback_embedding(
    feedback_id: str,
    feedback_text: str,
    metadata: dict,
) -> bool:
    """
    Store feedback embedding in ChromaDB.

    METADATA FIELDS (filterable in retrieval):
    - source_channel: filter by channel
    - sentiment_label: filter by sentiment
    - priority: filter by priority
    - created_at: filter by date

    WHY STORE METADATA?
    Allows filtered semantic search:
    "find similar negative feedback from API channel"
    Not just "find similar feedback"

    Returns True on success, False on failure.
    """
    try:
        collection = get_feedback_collection()

        # Generate embedding
        embedding = generate_embedding(feedback_text)

        # Store in ChromaDB
        collection.upsert(
            ids=[feedback_id],
            embeddings=[embedding],
            documents=[feedback_text],
            metadatas=[metadata]
        )

        logger.info(
            "embedding_stored",
            feedback_id=feedback_id,
            collection_size=collection.count()
        )

        return True

    except Exception as e:
        logger.error(
            "embedding_storage_failed",
            feedback_id=feedback_id,
            error=str(e)
        )
        return False


def find_similar_feedback(
    query_text: str,
    n_results: int = 5,
    filter_metadata: dict = None,
) -> list[dict]:
    """
    Find semantically similar feedback records.

    This is the core RAG retrieval function.
    Used to give LLM context before analysis.

    FLOW:
    1. Convert query to embedding
    2. Search ChromaDB for closest vectors
    3. Return similar feedback with metadata

    EXAMPLE:
    Query: "headphone wire keeps breaking"
    Returns: 5 most similar past feedbacks about
             headphone quality issues — even if
             worded completely differently

    WHY THIS MATTERS FOR RAG:
    Before asking LLM to analyze new feedback,
    we retrieve similar past feedback.
    LLM gets context: "Here are similar complaints
    we've seen before..." → better, grounded analysis.
    """
    try:
        collection = get_feedback_collection()

        # Need at least one document to search
        if collection.count() == 0:
            logger.info("vector_store_empty_skip_search")
            return []

        # Build query
        query_embedding = generate_embedding(query_text)

        # Execute similarity search
        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=min(n_results, collection.count()),
            where=filter_metadata if filter_metadata else None,
            include=["documents", "metadatas", "distances"]
        )

        # Format results
        similar_items = []
        if results["ids"] and results["ids"][0]:
            for i, doc_id in enumerate(results["ids"][0]):
                similarity = 1 - results["distances"][0][i]
                similar_items.append({
                    "feedback_id": doc_id,
                    "text": results["documents"][0][i],
                    "metadata": results["metadatas"][0][i],
                    "similarity": round(similarity, 4)
                })

        logger.info(
            "similar_feedback_retrieved",
            query_length=len(query_text),
            results_count=len(similar_items)
        )

        return similar_items

    except Exception as e:
        logger.error("similarity_search_failed", error=str(e))
        return []


def get_collection_stats() -> dict:
    """
    Get statistics about the vector store.
    Used for monitoring and dashboards.
    """
    try:
        collection = get_feedback_collection()
        return {
            "total_embeddings": collection.count(),
            "collection_name": COLLECTION_NAME,
            "status": "healthy"
        }
    except Exception as e:
        return {"status": "error", "error": str(e)}