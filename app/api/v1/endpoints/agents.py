"""
app/api/v1/endpoints/agents.py

API endpoints for the agentic AI system.
"""

from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel
from typing import Optional
from app.agents.orchestrator import AgentOrchestrator
from app.core.logging import get_logger

logger = get_logger(__name__)

router = APIRouter(
    prefix="/agents",
    tags=["agents"],
)


# ─────────────────────────────────────────
# REQUEST MODELS
# ─────────────────────────────────────────

class AgentTaskRequest(BaseModel):
    topic: str
    workflow: str = "quick_analysis"

    model_config = {
        "json_schema_extra": {
            "example": {
                "topic": "delivery and shipping complaints",
                "workflow": "quick_analysis"
            }
        }
    }


# ─────────────────────────────────────────
# ENDPOINTS
# ─────────────────────────────────────────

@router.post(
    "/run",
    status_code=status.HTTP_200_OK,
    summary="Run agent workflow",
)
async def run_agent(request: AgentTaskRequest):
    """
    Run an agent workflow.

    WORKFLOW OPTIONS:
    - quick_analysis  → research only (5-10s)
    - insights_report → insights + report (15-20s)
    - full_report     → all agents (30-40s)
    """
    logger.info(
        "agent_api_request",
        topic=request.topic[:100],
        workflow=request.workflow
    )

    try:
        orchestrator = AgentOrchestrator()

        if request.workflow == "quick_analysis":
            result = orchestrator.run_quick_analysis(request.topic)
        elif request.workflow == "insights_report":
            result = orchestrator.run_insights_report(request.topic)
        elif request.workflow == "full_report":
            result = orchestrator.run_full_report(request.topic)
        else:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Unknown workflow: {request.workflow}. "
                       f"Use: quick_analysis, insights_report, full_report"
            )

        return result

    except HTTPException:
        raise
    except Exception as e:
        logger.error("agent_api_failed", error=str(e))
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Agent workflow failed: {str(e)}"
        )


@router.get(
    "/workflows",
    status_code=status.HTTP_200_OK,
    summary="List available workflows",
)
async def list_workflows():
    """List all available agent workflows."""
    return {
        "workflows": [
            {
                "name": "quick_analysis",
                "description": "Fast research analysis",
                "estimated_seconds": "5-10",
                "agents": ["ResearchAgent"]
            },
            {
                "name": "insights_report",
                "description": "Insights and executive report",
                "estimated_seconds": "15-20",
                "agents": ["InsightAgent", "ReportAgent"]
            },
            {
                "name": "full_report",
                "description": "Complete analysis with all agents",
                "estimated_seconds": "30-40",
                "agents": ["ResearchAgent", "InsightAgent", "ReportAgent"]
            }
        ]
    }