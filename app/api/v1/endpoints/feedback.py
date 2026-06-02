"""
app/api/v1/endpoints/feedback.py

FastAPI route handlers for feedback operations.

RESPONSIBILITIES:
- Define HTTP endpoints (URL + method)
- Accept and validate incoming requests
- Call service layer for business logic
- Return appropriate HTTP responses
- Handle HTTP-level errors

WHAT THIS LAYER DOES NOT DO:
- No database queries directly
- No business logic
- No AI processing

VERSIONING — WHY /api/v1/?
When you change your API in a breaking way,
you create /api/v2/ while keeping /api/v1/ alive.
Existing clients keep working. New clients use v2.
This is industry standard API versioning.
"""

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.base import get_db
from app.models.feedback import FeedbackCreate, FeedbackResponse
from app.services.feedback_service import FeedbackService
from app.core.logging import get_logger

logger = get_logger(__name__)

# ─────────────────────────────────────────
# ROUTER
# Groups all feedback-related routes together.
# Mounted in main.py with a prefix.
# ─────────────────────────────────────────
router = APIRouter(
    prefix="/feedback",
    tags=["feedback"],          # groups endpoints in API docs
)


# ─────────────────────────────────────────
# POST /api/v1/feedback
# Submit new feedback
# ─────────────────────────────────────────
@router.post(
    "/",
    response_model=FeedbackResponse,
    status_code=status.HTTP_201_CREATED,    # 201 = Created (not 200)
    summary="Submit new feedback",
    description="Accept feedback from any channel and store for processing",
)
async def create_feedback(
    feedback_data: FeedbackCreate,          # Pydantic validates automatically
    db: AsyncSession = Depends(get_db),     # DB session injected by FastAPI
):
    """
    Submit a new piece of feedback.

    FastAPI automatically:
    - Parses JSON body into FeedbackCreate
    - Validates all fields (required, types, constraints)
    - Returns 422 with details if validation fails
    - Returns 201 with FeedbackResponse on success
    """
    logger.info(
        "feedback_submit_request",
        source_channel=feedback_data.source_channel,
    )

    service = FeedbackService(db)
    result = await service.create_feedback(feedback_data)

    return result


# ─────────────────────────────────────────
# GET /api/v1/feedback/{feedback_id}
# Get single feedback by ID
# ─────────────────────────────────────────
@router.get(
    "/{feedback_id}",
    response_model=FeedbackResponse,
    status_code=status.HTTP_200_OK,
    summary="Get feedback by ID",
)
async def get_feedback(
    feedback_id: str,
    db: AsyncSession = Depends(get_db),
):
    """
    Retrieve a single feedback record by its UUID.
    Returns 404 if not found.
    """
    service = FeedbackService(db)
    result = await service.get_feedback(feedback_id)

    if result is None:
        # Raise HTTP 404 — FastAPI converts this to JSON error response
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Feedback {feedback_id} not found",
        )

    return result


# ─────────────────────────────────────────
# GET /api/v1/feedback
# List feedback with optional filters
# ─────────────────────────────────────────
@router.get(
    "/",
    response_model=list[FeedbackResponse],
    status_code=status.HTTP_200_OK,
    summary="List feedback with filters",
)
async def list_feedback(
    source_channel: str  = Query(default=None, description="Filter by channel"),
    processing_stage: str = Query(default=None, description="Filter by stage"),
    sentiment_label: str  = Query(default=None, description="Filter by sentiment"),
    limit: int            = Query(default=50, ge=1, le=200, description="Max records"),
    offset: int           = Query(default=0, ge=0, description="Skip N records"),
    db: AsyncSession      = Depends(get_db),
):
    """
    List feedback records with optional filters and pagination.

    WHY QUERY PARAMETERS AND NOT REQUEST BODY?
    GET requests should not have a body — REST convention.
    Filters go in the URL: /feedback?source_channel=api&limit=20
    This makes URLs bookmarkable and cacheable.
    """
    service = FeedbackService(db)
    results = await service.list_feedback(
        source_channel=source_channel,
        processing_stage=processing_stage,
        sentiment_label=sentiment_label,
        limit=limit,
        offset=offset,
    )

    return results


# ─────────────────────────────────────────
# PATCH /api/v1/feedback/{feedback_id}/stage
# Update processing stage
# ─────────────────────────────────────────
@router.patch(
    "/{feedback_id}/stage",
    status_code=status.HTTP_200_OK,
    summary="Update processing stage",
)
async def update_stage(
    feedback_id: str,
    stage: str = Query(..., description="New processing stage"),
    db: AsyncSession = Depends(get_db),
):
    """
    Update the processing stage of a feedback record.
    Called by workers as feedback moves through the pipeline.

    WHY PATCH AND NOT PUT?
    PUT = replace entire resource
    PATCH = update specific fields only
    We're only updating the stage — PATCH is correct.
    """
    service = FeedbackService(db)
    updated = await service.update_stage(feedback_id, stage)

    if not updated:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Feedback {feedback_id} not found",
        )

    return {"feedback_id": feedback_id, "stage": stage, "updated": True}
