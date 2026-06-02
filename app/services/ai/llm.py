"""
app/services/ai/llm.py

Groq LLM integration for deep feedback analysis.

WHY GROQ?
- Free tier available
- Extremely fast (LPU hardware — faster than OpenAI)
- Supports Llama 3, Mixtral models
- Compatible with OpenAI SDK format

MODEL: llama3-8b-8192
- 8 billion parameters
- 8192 token context window
- Fast and accurate for analysis tasks
- Free on Groq

WHAT THIS PRODUCES:
Given a feedback text, the LLM returns:
- summary: one line description
- topics: what subjects are mentioned
- issues: specific problems identified
- action_required: what should be done
- urgency_reason: why this priority level
- business_impact: potential business effect

This turns raw text into structured business intelligence.
"""

import json
from groq import Groq
from tenacity import retry, stop_after_attempt, wait_exponential
from app.core.config import settings
from app.core.logging import get_logger

logger = get_logger(__name__)

# ─────────────────────────────────────────
# GROQ CLIENT
# ─────────────────────────────────────────
_groq_client = None


def get_groq_client() -> Groq:
    """Get or create Groq client."""
    global _groq_client

    if _groq_client is None:
        if not settings.groq_api_key:
            raise ValueError(
                "GROQ_API_KEY not set in .env file. "
                "Get your key at console.groq.com"
            )
        _groq_client = Groq(api_key=settings.groq_api_key)
        logger.info("groq_client_initialized")

    return _groq_client


# ─────────────────────────────────────────
# PROMPT TEMPLATE
# This is the core of LLM reliability.
# A well-engineered prompt = consistent output.
# A vague prompt = random, unreliable output.
#
# PROMPT ENGINEERING PRINCIPLES USED:
# 1. Clear role assignment ("You are an expert...")
# 2. Specific output format (JSON schema)
# 3. Constraints (respond ONLY with JSON)
# 4. Examples of expected values
# ─────────────────────────────────────────

ANALYSIS_SYSTEM_PROMPT = """You are an expert customer feedback analyst for an enterprise platform.

Your job is to analyze customer feedback and extract structured business intelligence.

You MUST respond with ONLY a valid JSON object. No explanation, no markdown, no extra text.

JSON schema you must follow exactly:
{
    "summary": "One sentence summary of the feedback",
    "topics": ["list", "of", "topics", "mentioned"],
    "issues": ["list", "of", "specific", "problems"],
    "sentiment_reason": "Why the customer feels this way",
    "action_required": "What the business should do",
    "urgency_reason": "Why this is urgent or not urgent",
    "business_impact": "low" | "medium" | "high" | "critical",
    "department": "which team should handle this"
}

Rules:
- topics: max 5 items, single words or short phrases
- issues: max 5 items, specific problems only
- business_impact: must be exactly one of: low, medium, high, critical
- department: one of: support, logistics, product, engineering, management
- Keep all values concise and actionable
"""


def build_analysis_prompt(
    feedback_text: str,
    sentiment_label: str,
    similar_feedback: list[dict],
) -> str:
    """
    Build the user prompt with context.

    WHY INCLUDE SIMILAR FEEDBACK?
    This is RAG in action.
    Instead of asking LLM to analyze in isolation,
    we give it context: "Here are similar complaints
    we've seen before."

    Result: LLM gives grounded, consistent analysis
    instead of generic observations.
    """
    prompt = f"""Analyze this customer feedback:

FEEDBACK: {feedback_text}

SENTIMENT DETECTED: {sentiment_label}
"""

    # Add RAG context if available
    if similar_feedback:
        prompt += "\nSIMILAR PAST FEEDBACK (for context):\n"
        for i, item in enumerate(similar_feedback[:3], 1):
            prompt += f"{i}. {item['text'][:150]}\n"

    prompt += "\nProvide your structured analysis as JSON:"

    return prompt


# ─────────────────────────────────────────
# RETRY DECORATOR
# LLM APIs fail occasionally.
# tenacity retries automatically with
# exponential backoff.
#
# Attempt 1 → fails → wait 2s
# Attempt 2 → fails → wait 4s
# Attempt 3 → fails → wait 8s
# Attempt 4 → give up, raise error
# ─────────────────────────────────────────
@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=2, max=10),
    reraise=True
)
def analyze_feedback_with_llm(
    feedback_text: str,
    sentiment_label: str = "neutral",
    similar_feedback: list[dict] = None,
) -> dict:
    """
    Analyze feedback using Groq LLM.

    FLOW:
    1. Build prompt with feedback + RAG context
    2. Call Groq API
    3. Parse JSON response
    4. Return structured analysis

    Returns structured dict with business intelligence.
    Falls back to basic analysis if LLM fails.
    """
    if similar_feedback is None:
        similar_feedback = []

    logger.info(
        "llm_analysis_started",
        text_length=len(feedback_text),
        similar_count=len(similar_feedback)
    )

    try:
        client = get_groq_client()
        prompt = build_analysis_prompt(
            feedback_text,
            sentiment_label,
            similar_feedback
        )

        response = client.chat.completions.create(
            model=settings.groq_model,
            messages=[
                {"role": "system", "content": ANALYSIS_SYSTEM_PROMPT},
                {"role": "user", "content": prompt}
            ],
            temperature=0.1,        # low temperature = consistent output
                                    # high temperature = creative but random
            max_tokens=500,         # analysis doesn't need more
            response_format={"type": "json_object"},  # force JSON output
        )

        raw_response = response.choices[0].message.content

        # Parse JSON response
        analysis = json.loads(raw_response)

        logger.info(
            "llm_analysis_completed",
            business_impact=analysis.get("business_impact"),
            department=analysis.get("department"),
            topics=analysis.get("topics", [])
        )

        return analysis

    except json.JSONDecodeError as e:
        logger.error("llm_json_parse_failed", error=str(e))
        return _fallback_analysis(feedback_text)

    except Exception as e:
        logger.error("llm_analysis_failed", error=str(e))
        return _fallback_analysis(feedback_text)


def _fallback_analysis(feedback_text: str) -> dict:
    """
    Fallback when LLM fails.

    WHY A FALLBACK?
    Production principle: never let one component
    break the entire pipeline.

    If Groq is down or rate limited:
    → return basic analysis
    → pipeline continues
    → record marked for retry later

    Graceful degradation > complete failure.
    """
    return {
        "summary": "Analysis unavailable — manual review required",
        "topics": ["unknown"],
        "issues": ["analysis_failed"],
        "sentiment_reason": "Could not determine",
        "action_required": "Manual review required",
        "urgency_reason": "Could not determine",
        "business_impact": "medium",
        "department": "support"
    }