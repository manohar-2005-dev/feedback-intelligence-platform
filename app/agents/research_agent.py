"""
app/agents/research_agent.py

Research Agent — searches and analyzes feedback data.

WHAT THIS AGENT DOES:
Given a topic or question, it:
1. Searches ChromaDB for relevant feedback
2. Analyzes patterns in the results
3. Identifies key themes and issues
4. Returns structured research findings

EXAMPLE TASKS:
- "Research all delivery complaints from last week"
- "Find feedback about product quality issues"
- "Analyze customer sentiment about headphones"

WHY AN AGENT AND NOT JUST A QUERY?
A query returns raw data.
An agent interprets, connects, and synthesizes.
"""

import time
import json
from app.agents.base_agent import BaseAgent, AgentResult
from app.services.ai.vector_store import find_similar_feedback
from app.core.logging import get_logger

logger = get_logger(__name__)

RESEARCH_SYSTEM_PROMPT = """You are an expert customer feedback research analyst.

Your job is to analyze collections of customer feedback and identify:
- Key patterns and themes
- Root causes of issues
- Severity and frequency of problems
- Actionable recommendations

Always respond with structured JSON analysis.
Be specific, concise, and actionable.
Focus on business impact and customer experience.
"""


class ResearchAgent(BaseAgent):
    """
    Researches feedback data for a given topic.

    TOOLS AVAILABLE:
    - search_feedback: searches ChromaDB semantically
    - analyze_patterns: sends findings to LLM for analysis
    """

    def __init__(self):
        super().__init__(
            name="ResearchAgent",
            system_prompt=RESEARCH_SYSTEM_PROMPT,
            max_iterations=3,
        )

    def search_feedback(
        self,
        query: str,
        n_results: int = 10
    ) -> list[dict]:
        """
        Tool: Search ChromaDB for relevant feedback.
        Returns list of similar feedback items.
        """
        self.log_step("searching_feedback", {"query": query[:50]})
        results = find_similar_feedback(
            query_text=query,
            n_results=n_results
        )
        self.log_step("search_complete", {"results_found": len(results)})
        return results

    def analyze_patterns(
        self,
        feedback_items: list[dict],
        research_question: str
    ) -> dict:
        """
        Tool: Analyze patterns in feedback using LLM.
        Returns structured analysis.
        """
        if not feedback_items:
            return {
                "patterns": [],
                "themes": [],
                "recommendations": ["No relevant feedback found"],
                "severity": "low"
            }

        # Build context from feedback items
        feedback_context = "\n".join([
            f"- [{item.get('metadata', {}).get('sentiment_label', 'unknown')}] "
            f"{item['text'][:200]}"
            for item in feedback_items[:8]
        ])

        prompt = f"""Research Question: {research_question}

Relevant Customer Feedback Found:
{feedback_context}

Analyze these feedback items and respond with ONLY this JSON:
{{
    "total_analyzed": {len(feedback_items)},
    "key_themes": ["theme1", "theme2", "theme3"],
    "main_issues": ["issue1", "issue2", "issue3"],
    "sentiment_breakdown": {{
        "positive": 0,
        "negative": 0,
        "neutral": 0
    }},
    "severity": "low|medium|high|critical",
    "root_causes": ["cause1", "cause2"],
    "recommendations": ["action1", "action2", "action3"],
    "summary": "One paragraph executive summary"
}}"""

        self.log_step("analyzing_patterns")
        response = self.think(prompt)

        try:
            # Clean response and parse JSON
            clean = response.strip()
            if "```json" in clean:
                clean = clean.split("```json")[1].split("```")[0]
            elif "```" in clean:
                clean = clean.split("```")[1].split("```")[0]
            return json.loads(clean)
        except json.JSONDecodeError:
            logger.warning("research_agent_json_parse_failed")
            return {
                "total_analyzed": len(feedback_items),
                "key_themes": ["analysis_failed"],
                "main_issues": ["Could not parse analysis"],
                "severity": "unknown",
                "recommendations": ["Manual review required"],
                "summary": response[:500]
            }

    def run(self, task: str) -> dict:
        """
        Execute research task.

        FLOW:
        1. Search for relevant feedback
        2. Analyze patterns in results
        3. Return structured findings
        """
        self.clear_memory()
        start_time = time.time()

        self.log_step("starting_research", {"task": task[:100]})

        try:
            # Step 1 — Search for relevant feedback
            feedback_items = self.search_feedback(
                query=task,
                n_results=10
            )

            if not feedback_items:
                return AgentResult(
                    agent_name=self.name,
                    task=task,
                    output={
                        "message": "No relevant feedback found",
                        "total_analyzed": 0,
                        "recommendations": ["Collect more feedback data"]
                    },
                    success=True,
                    duration_seconds=round(time.time() - start_time, 2)
                ).to_dict()

            # Step 2 — Analyze patterns
            analysis = self.analyze_patterns(feedback_items, task)

            # Step 3 — Add raw results
            analysis["raw_feedback_count"] = len(feedback_items)
            analysis["top_feedback"] = [
                {
                    "text": item["text"][:150],
                    "similarity": item["similarity"],
                    "sentiment": item.get("metadata", {}).get(
                        "sentiment_label", "unknown"
                    )
                }
                for item in feedback_items[:3]
            ]

            duration = round(time.time() - start_time, 2)
            self.log_step(
                "research_complete",
                {"duration": duration, "items": len(feedback_items)}
            )

            return AgentResult(
                agent_name=self.name,
                task=task,
                output=analysis,
                success=True,
                duration_seconds=duration
            ).to_dict()

        except Exception as e:
            logger.error("research_agent_failed", error=str(e))
            return AgentResult(
                agent_name=self.name,
                task=task,
                output={"error": str(e)},
                success=False,
                error=str(e),
                duration_seconds=round(time.time() - start_time, 2)
            ).to_dict()
