"""
app/agents/orchestrator.py

Orchestrator — coordinates all agents to complete
complex multi-step tasks.

WHAT THE ORCHESTRATOR DOES:
1. Receives a high-level task
2. Decides which agents to run
3. Runs agents in correct order
4. Passes results between agents
5. Returns combined output

THIS IS THE BRAIN of the agentic system.

EXAMPLE WORKFLOW:
Task: "Generate weekly feedback report"
  → Run ResearchAgent (find patterns)
  → Run InsightAgent (find trends)
  → Run ReportAgent (write report)
  → Return complete report

WHY AN ORCHESTRATOR?
Without it, you'd have to manually chain agents.
The orchestrator makes the system autonomous —
give it a task, it figures out the rest.
"""

import time
from app.agents.research_agent import ResearchAgent
from app.agents.insight_agent import InsightAgent
from app.agents.report_agent import ReportAgent
from app.core.logging import get_logger

logger = get_logger(__name__)


class AgentOrchestrator:
    """
    Coordinates multiple agents to complete complex tasks.

    WORKFLOW TYPES:
    1. research_only    → just research a topic
    2. insights_only    → just generate insights
    3. full_report      → research + insights + report
    4. quick_analysis   → fast single-agent analysis
    """

    def __init__(self):
        self.research_agent = ResearchAgent()
        self.insight_agent = InsightAgent()
        self.report_agent = ReportAgent()
        logger.info("orchestrator_initialized")

    def run_full_report(self, topic: str) -> dict:
        """
        Full pipeline: Research → Insights → Report

        This is the most comprehensive workflow.
        Takes 20-30 seconds but produces complete analysis.
        """
        start_time = time.time()
        logger.info("orchestrator_full_report_started", topic=topic[:100])

        results = {
            "topic": topic,
            "workflow": "full_report",
            "stages": {}
        }

        # ── STAGE 1: Research ──────────────────
        logger.info("orchestrator_stage", stage="research")
        research_result = self.research_agent.run(topic)
        results["stages"]["research"] = research_result

        if not research_result.get("success"):
            logger.warning("research_stage_failed")

        # ── STAGE 2: Insights ──────────────────
        logger.info("orchestrator_stage", stage="insights")
        insight_result = self.insight_agent.run(topic)
        results["stages"]["insights"] = insight_result

        if not insight_result.get("success"):
            logger.warning("insights_stage_failed")

        # ── STAGE 3: Report ────────────────────
        logger.info("orchestrator_stage", stage="report")
        report_result = self.report_agent.run(
            task=f"Customer Feedback Intelligence Report: {topic}",
            research_findings=research_result,
            insight_findings=insight_result,
        )
        results["stages"]["report"] = report_result

        # ── FINAL SUMMARY ──────────────────────
        duration = round(time.time() - start_time, 2)
        results["total_duration_seconds"] = duration
        results["success"] = all([
            research_result.get("success", False),
            insight_result.get("success", False),
            report_result.get("success", False),
        ])

        logger.info(
            "orchestrator_complete",
            duration=duration,
            success=results["success"]
        )

        return results

    def run_quick_analysis(self, topic: str) -> dict:
        """
        Quick analysis — research only, no report.
        Faster (8-10 seconds) for quick lookups.
        """
        start_time = time.time()
        logger.info("orchestrator_quick_analysis", topic=topic[:100])

        result = self.research_agent.run(topic)
        result["total_duration_seconds"] = round(time.time() - start_time, 2)
        result["workflow"] = "quick_analysis"

        return result

    def run_insights_report(self, topic: str) -> dict:
        """
        Insights + Report only — no deep research.
        Good for periodic automated reports.
        """
        start_time = time.time()

        insight_result = self.insight_agent.run(topic)
        report_result = self.report_agent.run(
            task=f"Feedback Insights Report: {topic}",
            insight_findings=insight_result,
        )

        return {
            "topic": topic,
            "workflow": "insights_report",
            "insights": insight_result,
            "report": report_result,
            "total_duration_seconds": round(time.time() - start_time, 2),
            "success": insight_result.get("success") and report_result.get("success")
        }