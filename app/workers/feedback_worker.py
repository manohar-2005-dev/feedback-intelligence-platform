"""
app/workers/feedback_worker.py

Celery async worker — Phase 2 AI Pipeline.

UPGRADED PIPELINE:
1. Language detection
2. Transformer sentiment (DistilBERT)
3. Embedding generation + ChromaDB storage
4. RAG retrieval (similar feedback)
5. LLM deep analysis (Groq llama3)
6. Priority scoring
7. Return structured results

ARCHITECTURE NOTE:
Worker runs as separate process from FastAPI.
Receives feedback_id via Redis queue.
Loads feedback data, processes it, returns results.
API layer polls for completion or uses webhooks.
"""

import time
import re
from celery import Celery
from celery.utils.log import get_task_logger

from app.core.config import settings

# ─────────────────────────────────────────
# CELERY APP
# ─────────────────────────────────────────
celery_app = Celery(
    "feedback_worker",
    broker=settings.celery_broker_url,
    backend=settings.celery_result_backend,
)

celery_app.conf.update(
    broker_connection_retry_on_startup=True,
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],
    timezone="UTC",
    enable_utc=True,
    task_max_retries=3,
    task_default_retry_delay=60,
    worker_prefetch_multiplier=1,
    task_acks_late=True,
)

logger = get_task_logger(__name__)


# ─────────────────────────────────────────
# HELPER FUNCTIONS
# Keep these for fallback when AI fails
# ─────────────────────────────────────────

def detect_language_simple(text: str) -> str:
    """Detect language using langdetect."""
    try:
        from langdetect import detect
        return detect(text)
    except Exception:
        return "unknown"


def detect_pii(text: str) -> bool:
    """Detect PII using regex patterns."""
    patterns = [
        r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b',
        r'\b\d{10}\b',
        r'\b\d{3}[-.\s]\d{3}[-.\s]\d{4}\b',
        r'\b\d{4}[\s-]?\d{4}[\s-]?\d{4}[\s-]?\d{4}\b',
    ]
    for pattern in patterns:
        if re.search(pattern, text):
            return True
    return False


def analyze_sentiment_simple(text: str) -> dict:
    """Rule-based fallback sentiment."""
    text_lower = text.lower()
    positive_words = [
        "great", "excellent", "amazing", "good", "love",
        "perfect", "fantastic", "wonderful", "best", "happy"
    ]
    negative_words = [
        "terrible", "awful", "horrible", "bad", "hate",
        "worst", "disappointing", "poor", "broken", "slow"
    ]
    positive_count = sum(1 for w in positive_words if w in text_lower)
    negative_count = sum(1 for w in negative_words if w in text_lower)
    total = positive_count + negative_count

    if total == 0:
        return {"label": "neutral", "score": 0.5, "model_used": "rule_based"}

    positive_ratio = positive_count / total
    if positive_ratio >= 0.7:
        return {"label": "positive", "score": round(positive_ratio, 2), "model_used": "rule_based"}
    elif positive_ratio <= 0.3:
        return {"label": "negative", "score": round(1 - positive_ratio, 2), "model_used": "rule_based"}
    else:
        return {"label": "mixed", "score": 0.5, "model_used": "rule_based"}


def calculate_priority(sentiment_label: str, rating, text: str) -> str:
    """Calculate priority from sentiment + rating + keywords."""
    text_lower = text.lower()
    critical_keywords = ["legal", "lawsuit", "fraud", "dangerous", "injury", "emergency"]

    if any(word in text_lower for word in critical_keywords):
        return "critical"
    if sentiment_label == "negative":
        if rating is not None and rating <= 2:
            return "high"
        return "medium"
    if sentiment_label == "positive":
        return "low"
    return "medium"


# ─────────────────────────────────────────
# MAIN PROCESSING TASK
# ─────────────────────────────────────────

@celery_app.task(
    name="process_feedback",
    bind=True,
    max_retries=3,
    default_retry_delay=30,
)
def process_feedback(
    self,
    feedback_id: str,
    feedback_text: str,
    source_channel: str,
    rating: int | None = None
):
    """
    Full AI pipeline for feedback processing.

    PHASE 2 PIPELINE:
    1. Language detection
    2. Transformer sentiment OR rule-based fallback
    3. Embedding + ChromaDB storage
    4. RAG retrieval
    5. LLM analysis with RAG context
    6. Priority scoring
    7. Return complete results

    FALLBACK STRATEGY:
    Each AI step has a fallback.
    If transformer fails → rule-based sentiment
    If LLM fails → basic analysis
    If ChromaDB fails → skip RAG, continue
    Pipeline NEVER stops due to AI failure.
    """
    logger.info(f"[{feedback_id}] Starting Phase 2 AI pipeline")
    start_time = time.time()

    try:
        # ── STEP 1: Language Detection ──────────
        logger.info(f"[{feedback_id}] Step 1: Language detection")
        language = detect_language_simple(feedback_text)
        logger.info(f"[{feedback_id}] Language: {language}")

        # ── STEP 2: Sentiment Analysis ──────────
        logger.info(f"[{feedback_id}] Step 2: Transformer sentiment")
        try:
            from app.services.ai.sentiment import analyze_sentiment
            sentiment = analyze_sentiment(feedback_text)
            logger.info(f"[{feedback_id}] Sentiment: {sentiment['label']} ({sentiment['score']})")
        except Exception as e:
            logger.warning(f"[{feedback_id}] Transformer failed, using fallback: {e}")
            sentiment = analyze_sentiment_simple(feedback_text)

        # ── STEP 3: Embedding + Vector Storage ──
        logger.info(f"[{feedback_id}] Step 3: Embedding generation")
        embedding_stored = False
        try:
            from app.services.ai.vector_store import store_feedback_embedding
            embedding_stored = store_feedback_embedding(
                feedback_id=feedback_id,
                feedback_text=feedback_text,
                metadata={
                    "source_channel": source_channel,
                    "sentiment_label": sentiment["label"],
                    "rating": str(rating) if rating else "none",
                }
            )
            logger.info(f"[{feedback_id}] Embedding stored: {embedding_stored}")
        except Exception as e:
            logger.warning(f"[{feedback_id}] Embedding storage failed: {e}")

        # ── STEP 4: RAG Retrieval ────────────────
        logger.info(f"[{feedback_id}] Step 4: RAG retrieval")
        similar_feedback = []
        try:
            from app.services.ai.vector_store import find_similar_feedback
            similar_feedback = find_similar_feedback(
                query_text=feedback_text,
                n_results=3
            )
            # Remove current feedback from results if present
            similar_feedback = [
                s for s in similar_feedback
                if s["feedback_id"] != feedback_id
            ]
            logger.info(f"[{feedback_id}] Similar feedback found: {len(similar_feedback)}")
        except Exception as e:
            logger.warning(f"[{feedback_id}] RAG retrieval failed: {e}")

        # ── STEP 5: LLM Deep Analysis ────────────
        logger.info(f"[{feedback_id}] Step 5: LLM analysis")
        llm_analysis = {}
        try:
            from app.services.ai.llm import analyze_feedback_with_llm
            llm_analysis = analyze_feedback_with_llm(
                feedback_text=feedback_text,
                sentiment_label=sentiment["label"],
                similar_feedback=similar_feedback
            )
            logger.info(f"[{feedback_id}] LLM analysis: {llm_analysis.get('business_impact')} impact")
        except Exception as e:
            logger.warning(f"[{feedback_id}] LLM analysis failed: {e}")

        # ── STEP 6: Priority Scoring ─────────────
        logger.info(f"[{feedback_id}] Step 6: Priority scoring")

        # Use LLM business_impact if available
        # Otherwise fall back to rule-based
        impact_to_priority = {
            "low": "low",
            "medium": "medium",
            "high": "high",
            "critical": "critical"
        }
        if llm_analysis.get("business_impact"):
            priority = impact_to_priority.get(
                llm_analysis["business_impact"], "medium"
            )
        else:
            priority = calculate_priority(
                sentiment_label=sentiment["label"],
                rating=rating,
                text=feedback_text
            )

        logger.info(f"[{feedback_id}] Priority: {priority}")

        # ── STEP 7: Build Final Result ───────────
        duration = round(time.time() - start_time, 2)

        result = {
            "feedback_id": feedback_id,
            "language": language,
            "sentiment": sentiment,
            "embedding_stored": embedding_stored,
            "similar_feedback_count": len(similar_feedback),
            "llm_analysis": llm_analysis,
            "priority": priority,
            "processing_time_seconds": duration,
            "status": "completed",
            "pipeline_version": "phase2"
        }

        logger.info(
            f"[{feedback_id}] Pipeline complete in {duration}s"
        )

        return result

    except Exception as exc:
        logger.error(f"[{feedback_id}] Pipeline failed: {exc}")
        raise self.retry(
            exc=exc,
            countdown=30 * (2 ** self.request.retries)
        )


@celery_app.task(name="health_check_task")
def health_check_task():
    """Health check task."""
    return {
        "status": "healthy",
        "worker": "feedback_worker",
        "pipeline": "phase2",
        "timestamp": time.time(),
    }