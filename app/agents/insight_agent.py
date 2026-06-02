"""
app/agents/insight_agent.py

Insight Agent — detects trends, anomalies, and patterns
across ALL feedback in the system.

DIFFERENCE FROM RESEARCH AGENT:
Research Agent → answers a specific question
Insight Agent  → proactively discovers what matters

WHAT THIS AGENT DOES:
1. Analyzes recent feedback collection
2. Detects recurring issues
3. Identifies sentiment trends
4. Flags anomalies
5. Surfaces actionable business insights

EXAMPLE OUTPUT:
- "Delivery complaints increased 40% this week"
- "3 customers mentioned same product defect"
- "Customer satisfaction dropped after price change"
"""

import time
import json
from app.agents.base_agent import BaseAgent, AgentResult
from app.core.logging import get_logger

logger = get_logger(__name__)

INSIGHT_SYSTEM_PROMPT = """You are an expert business intelligence analyst
specializing in customer feedback analysis.

Your job is to look at collections of feedback and surface:
- Emerging trends (what's increasing/decreasing)
- Anomalies (unusual patterns worth attention)
- Recurring issues (same problem mentioned repeatedly)
- Opportunities (positive patterns to amplify)
- Risks (negative patterns requiring action)

Always be specific and data-driven.
Respond with structured JSON only.
"""


class InsightAgent(BaseAgent):
    """
    Discovers insights from feedback collections.

    Unlike ResearchAgent which answers questions,
    InsightAgent proactively finds what's important.
    """

    def __init__(self):
        super().__init__(
            name="InsightAgent",
            system_prompt=INSIGHT_SYSTEM_PROMPT,
            max_iterations=3,
        )

    def generate_insights(
        self,
        feedback_list: list[dict],
        context: str = ""
    ) -> dict:
        """
        Generate insights from a list of feedback items.

        Each feedback item should have:
        - text: the feedback content
        - metadata: dict with sentiment, channel, etc.
        """
        if not feedback_list:
            return {
                "insights": [],
                "trends": [],
                "anomalies": [],
                "risks": [],
                "opportunities": []
            }

        # Format feedback for LLM
        feedback_context = "\n".join([
            f"{i+1}. [{item.get('metadata', {}).get('sentiment_label', 'unknown')}]"
            f"[{item.get('metadata', {}).get('source_channel', 'unknown')}] "
            f"{item.get('text', '')[:200]}"
            for i, item in enumerate(feedback_list[:15])
        ])

        prompt = f"""Analyze these {len(feedback_list)} customer feedback items:

{feedback_context}

{f'Additional context: {context}' if context else ''}

Generate business insights. Respond with ONLY this JSON:
{{
    "total_feedback_analyzed": {len(feedback_list)},
    "overall_sentiment": "positive|negative|neutral|mixed",
    "sentiment_score": 0.0,
    "key_insights": [
        {{
            "insight": "specific finding",
            "evidence": "what in the data supports this",
            "impact": "low|medium|high|critical",
            "category": "delivery|product|service|pricing|other"
        }}
    ],
    "trends": [
        {{
            "trend": "what is trending",
            "direction": "increasing|decreasing|stable",
            "concern_level": "low|medium|high"
        }}
    ],
    "anomalies": ["unusual pattern 1", "unusual pattern 2"],
    "top_risks": ["risk1", "risk2"],
    "opportunities": ["opportunity1", "opportunity2"],
    "recommended_actions": [
        {{
            "action": "what to do",
            "priority": "low|medium|high|critical",
            "department": "support|logistics|product|engineering|management"
        }}
    ],
    "executive_summary": "2-3 sentence summary for leadership"
}}"""

        self.log_step("generating_insights", {"feedback_count": len(feedback_list)})
        response = self.think(prompt)

        try:
            clean = response.strip()
            if "```json" in clean:
                clean = clean.split("```json")[1].split("```")[0]
            elif "```" in clean:
                clean = clean.split("```")[1].split("```")[0]
            return json.loads(clean)
        except json.JSONDecodeError:
            logger.warning("insight_agent_json_parse_failed")
            return {
                "total_feedback_analyzed": len(feedback_list),
                "overall_sentiment": "unknown",
                "key_insights": [],
                "trends": [],
                "anomalies": [],
                "top_risks": [],
                "opportunities": [],
                "recommended_actions": [],
                "executive_summary": response[:300]
            }

    def run(self, task: str, feedback_list: list[dict] = None) -> dict:
        """
        Generate insights from feedback collection.

        PARAMETERS:
        task         → context/focus for analysis
        feedback_list → list of feedback dicts to analyze
                        if None, searches ChromaDB for recent feedback
        """
        self.clear_memory()
        start_time = time.time()

        self.log_step("starting_insights", {"task": task[:100]})

        try:
            # If no feedback provided, search ChromaDB
            if not feedback_list:
                from app.services.ai.vector_store import find_similar_feedback
                feedback_list = find_similar_feedback(
                    query_text=task,
                    n_results=15
                )

            if not feedback_list:
                return AgentResult(
                    agent_name=self.name,
                    task=task,
                    output={
                        "message": "No feedback available for analysis",
                        "total_feedback_analyzed": 0
                    },
                    success=True,
                    duration_seconds=round(time.time() - start_time, 2)
                ).to_dict()

            # Generate insights
            insights = self.generate_insights(
                feedback_list=feedback_list,
                context=task
            )

            duration = round(time.time() - start_time, 2)
            self.log_step(
                "insights_complete",
                {"duration": duration, "insights_count": len(insights.get("key_insights", []))}
            )

            return AgentResult(
                agent_name=self.name,
                task=task,
                output=insights,
                success=True,
                duration_seconds=duration
            ).to_dict()

        except Exception as e:
            logger.error("insight_agent_failed", error=str(e))
            return AgentResult(
                agent_name=self.name,
                task=task,
                output={"error": str(e)},
                success=False,
                error=str(e),
                duration_seconds=round(time.time() - start_time, 2)
            ).to_dict()