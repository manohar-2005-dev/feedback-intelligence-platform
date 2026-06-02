"""
app/agents/report_agent.py

Report Agent — generates executive reports from
research and insight findings.

WHAT THIS AGENT DOES:
Takes outputs from ResearchAgent and InsightAgent
and produces a polished, structured report suitable
for business stakeholders.

INPUT:  Raw agent findings (dicts)
OUTPUT: Formatted executive report (markdown + JSON)

WHY A SEPARATE REPORT AGENT?
Separation of concerns:
- ResearchAgent  → finds data
- InsightAgent   → finds patterns
- ReportAgent    → communicates findings

Each agent does one thing well.
"""

import time
import json
from app.agents.base_agent import BaseAgent, AgentResult
from app.core.logging import get_logger

logger = get_logger(__name__)

REPORT_SYSTEM_PROMPT = """You are an expert business report writer
specializing in customer experience and feedback intelligence.

Your reports are:
- Clear and concise (executives are busy)
- Data-driven (cite specific numbers)
- Action-oriented (every section has next steps)
- Professionally formatted in Markdown

Always structure reports with:
1. Executive Summary (3 sentences max)
2. Key Findings (bullet points)
3. Critical Issues (what needs immediate attention)
4. Trends (what's changing)
5. Recommendations (specific, actionable)
6. Next Steps (who does what by when)
"""


class ReportAgent(BaseAgent):
    """
    Generates executive reports from agent findings.
    """

    def __init__(self):
        super().__init__(
            name="ReportAgent",
            system_prompt=REPORT_SYSTEM_PROMPT,
            max_iterations=2,
        )

    def generate_report(
        self,
        research_findings: dict = None,
        insight_findings: dict = None,
        report_title: str = "Customer Feedback Intelligence Report"
    ) -> dict:
        """
        Generate structured report from agent findings.
        """
        # Build context from available findings
        context_parts = []

        if research_findings and research_findings.get("success"):
            output = research_findings.get("output", {})
            context_parts.append(f"""
RESEARCH FINDINGS:
- Total feedback analyzed: {output.get('total_analyzed', 0)}
- Key themes: {output.get('key_themes', [])}
- Main issues: {output.get('main_issues', [])}
- Severity: {output.get('severity', 'unknown')}
- Recommendations: {output.get('recommendations', [])}
- Summary: {output.get('summary', '')}
""")

        if insight_findings and insight_findings.get("success"):
            output = insight_findings.get("output", {})
            context_parts.append(f"""
INSIGHT FINDINGS:
- Overall sentiment: {output.get('overall_sentiment', 'unknown')}
- Key insights: {json.dumps(output.get('key_insights', [])[:3])}
- Top risks: {output.get('top_risks', [])}
- Opportunities: {output.get('opportunities', [])}
- Recommended actions: {json.dumps(output.get('recommended_actions', [])[:3])}
- Executive summary: {output.get('executive_summary', '')}
""")

        if not context_parts:
            return {
                "title": report_title,
                "error": "No findings provided to generate report"
            }

        combined_context = "\n".join(context_parts)

        prompt = f"""Generate a professional executive report titled: {report_title}

Based on these findings:
{combined_context}

Write a complete executive report in Markdown format.
Include specific data points, clear recommendations,
and assign departments to each action item.

After the markdown report, add a JSON summary block like this:
````json
{{
    "title": "{report_title}",
    "critical_issues_count": 0,
    "high_priority_actions": ["action1", "action2"],
    "departments_involved": ["dept1", "dept2"],
    "overall_health": "good|warning|critical"
}}
```"""

        self.log_step("generating_report")
        response = self.think(prompt)

        # Extract JSON summary if present
        json_summary = {}
        try:
            if "```json" in response:
                json_str = response.split("```json")[1].split("```")[0]
                json_summary = json.loads(json_str)
        except Exception:
            pass

        # Extract markdown (everything before json block)
        markdown_report = response
        if "```json" in response:
            markdown_report = response.split("```json")[0].strip()

        return {
            "title": report_title,
            "markdown_report": markdown_report,
            "json_summary": json_summary,
        }

    def run(
        self,
        task: str,
        research_findings: dict = None,
        insight_findings: dict = None,
    ) -> dict:
        """
        Generate report from provided findings.
        """
        self.clear_memory()
        start_time = time.time()

        self.log_step("starting_report", {"task": task[:100]})

        try:
            report = self.generate_report(
                research_findings=research_findings,
                insight_findings=insight_findings,
                report_title=task
            )

            duration = round(time.time() - start_time, 2)
            self.log_step("report_complete", {"duration": duration})

            return AgentResult(
                agent_name=self.name,
                task=task,
                output=report,
                success=True,
                duration_seconds=duration
            ).to_dict()

        except Exception as e:
            logger.error("report_agent_failed", error=str(e))
            return AgentResult(
                agent_name=self.name,
                task=task,
                output={"error": str(e)},
                success=False,
                error=str(e),
                duration_seconds=round(time.time() - start_time, 2)
            ).to_dict()
    