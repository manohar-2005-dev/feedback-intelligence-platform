"""
app/services/ai/sentiment.py

Transformer-based sentiment analysis.

MODEL: distilbert-base-uncased-finetuned-sst-2-english
- Lightweight version of BERT (66M parameters vs 110M)
- Fine-tuned on Stanford Sentiment Treebank
- Runs on CPU in ~100-200ms per inference
- No API cost, no rate limits, runs locally

WHY DISTILBERT AND NOT GPT?
- GPT costs money per token
- GPT has rate limits
- For simple positive/negative classification,
  a fine-tuned small model beats a large LLM
  on speed, cost, and reliability
- Use LLMs for complex reasoning, not classification

INDUSTRY PATTERN:
Route tasks to the cheapest model that does the job.
Classification → fine-tuned small model
Summarization  → medium model
Complex reasoning → LLM
This is called model routing — saves 80%+ on AI costs.
"""

from transformers import pipeline
from app.core.logging import get_logger

logger = get_logger(__name__)

# ─────────────────────────────────────────
# MODEL LOADING
# Load once at module import time.
# Loading takes ~2-3 seconds.
# If we loaded per-request, every request
# would take 2-3 extra seconds. Unacceptable.
#
# This is the Singleton pattern for ML models.
# One model instance shared across all requests.
# ─────────────────────────────────────────
_sentiment_pipeline = None


def get_sentiment_pipeline():
    """
    Lazy initialization of sentiment pipeline.
    Loads model on first call, reuses after.

    WHY LAZY AND NOT AT IMPORT?
    If we load at import time, the worker process
    takes 3 seconds to start even for unrelated tasks.
    Lazy loading only pays the cost when first needed.
    """
    global _sentiment_pipeline

    if _sentiment_pipeline is None:
        logger.info("loading_sentiment_model", model="distilbert-sst2")

        _sentiment_pipeline = pipeline(
            task="sentiment-analysis",
            model="distilbert-base-uncased-finetuned-sst-2-english",
            # Run on CPU — for GPU change to "cuda:0"
            device=-1,
            # Truncate inputs longer than 512 tokens
            # BERT has a 512 token limit
            truncation=True,
            max_length=512,
        )

        logger.info("sentiment_model_loaded")

    return _sentiment_pipeline


def analyze_sentiment(text: str) -> dict:
    """
    Analyze sentiment of feedback text using DistilBERT.

    Returns:
        {
            "label": "positive" | "negative" | "neutral" | "mixed",
            "score": 0.0 - 1.0,
            "model_used": "distilbert-sst2"
        }

    LABEL MAPPING:
    DistilBERT outputs POSITIVE/NEGATIVE only.
    We map to our internal labels and add nuance:
    - Score > 0.85 → confident positive/negative
    - Score 0.6-0.85 → moderate → we call "mixed"
    - Score < 0.6 → weak signal → "neutral"
    """
    try:
        pipe = get_sentiment_pipeline()
        result = pipe(text)[0]

        raw_label = result["label"]    # "POSITIVE" or "NEGATIVE"
        raw_score = result["score"]    # confidence 0.0 - 1.0

        # Map to our internal labels with nuance
        if raw_label == "POSITIVE":
            if raw_score >= 0.85:
                label = "positive"
            elif raw_score >= 0.60:
                label = "mixed"
            else:
                label = "neutral"
        else:  # NEGATIVE
            if raw_score >= 0.85:
                label = "negative"
            elif raw_score >= 0.60:
                label = "mixed"
            else:
                label = "neutral"

        logger.info(
            "sentiment_analyzed",
            label=label,
            score=round(raw_score, 3),
            model="distilbert-sst2"
        )

        return {
            "label": label,
            "score": round(raw_score, 3),
            "model_used": "distilbert-sst2"
        }

    except Exception as e:
        logger.error("sentiment_analysis_failed", error=str(e))

        # Fallback to neutral on failure
        # Never crash the pipeline — degrade gracefully
        return {
            "label": "neutral",
            "score": 0.0,
            "model_used": "fallback"
        }