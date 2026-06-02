"""
app/services/feedback_service.py

Business logic layer for feedback operations.

RESPONSIBILITIES:
- Receive validated input from API layer
- Convert Pydantic models to database models
- Save to PostgreSQL
- Return structured responses

WHAT THIS LAYER DOES NOT DO:
- No HTTP concerns (no Request/Response objects)
- No direct SQL (uses SQLAlchemy ORM)
- No AI processing (that goes to workers)

This separation means:
- Service can be called from API routes
- Service can be called from Celery workers
- Service can be called from CLI scripts
- Service can be tested without starting FastAPI
"""

import uuid
from datetime import datetime, timezone
from typing import Optional
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, update
from sqlalchemy.exc import SQLAlchemyError

from app.models.feedback import (
    FeedbackCreate,
    FeedbackRecord,
    FeedbackResponse,
    SentimentResult,
)
from app.db.models import FeedbackTable
from app.core.logging import get_logger

logger = get_logger(__name__)


class FeedbackService:
    """
    Service class for feedback operations.

    WHY A CLASS AND NOT JUST FUNCTIONS?
    - Groups related operations together
    - Easy to inject dependencies (db session)
    - Easy to mock in tests
    - Scales well as methods grow

    USAGE:
        service = FeedbackService(db)
        result = await service.create_feedback(feedback_data)
    """

    def __init__(self, db: AsyncSession):
        """
        Inject database session.
        Session is created per-request by FastAPI dependency.
        """
        self.db = db

    # ─────────────────────────────────────────
    # CREATE
    # ─────────────────────────────────────────
    async def create_feedback(
        self,
        feedback_data: FeedbackCreate
    ) -> FeedbackResponse:
        """
        Create a new feedback record.

        FLOW:
        1. Convert FeedbackCreate → FeedbackRecord (adds system fields)
        2. Convert FeedbackRecord → FeedbackTable (database row)
        3. Save to PostgreSQL
        4. Return FeedbackResponse (API-safe output)

        WHY THREE CONVERSIONS?
        Each layer has a specific contract.
        Never skip layers — it creates hidden coupling.
        """

        # Step 1 — Generate internal record with system fields
        record = FeedbackRecord.from_create(feedback_data)

        logger.info(
            "feedback_create_started",
            feedback_id=record.feedback_id,
            source_channel=record.source_channel,
        )

        try:
            # Step 2 — Convert to database row
            db_feedback = FeedbackTable(
                id=record.feedback_id,
                feedback_text=record.feedback_text,
                source_channel=record.source_channel,
                customer_name=record.customer_name,
                customer_email=record.customer_email,
                rating=record.rating,
                product=record.product.model_dump() if record.product else None,
                extra_metadata=record.metadata,
                processing_stage=record.processing_stage,
                priority=record.priority,
                language=record.language,
                is_pii_detected=record.is_pii_detected,
                sentiment_label=record.sentiment.label,
                sentiment_score=record.sentiment.score,
                sentiment_model=record.sentiment.model_used,
                created_at=record.created_at,
                updated_at=record.updated_at,
            )

            # Step 3 — Save to database
            self.db.add(db_feedback)
            await self.db.flush()  # sends SQL but doesn't commit yet
                                   # commit happens in get_db() after route returns

            logger.info(
                "feedback_created",
                feedback_id=record.feedback_id,
                stage=record.processing_stage,
            )

            # Step 4 — Return API response
            return self._to_response(db_feedback)

        except SQLAlchemyError as e:
            logger.error(
                "feedback_create_failed",
                feedback_id=record.feedback_id,
                error=str(e),
            )
            raise

    # ─────────────────────────────────────────
    # READ — GET BY ID
    # ─────────────────────────────────────────
    async def get_feedback(
        self,
        feedback_id: str
    ) -> Optional[FeedbackResponse]:
        """
        Retrieve a single feedback record by ID.
        Returns None if not found — caller decides how to handle.
        """
        try:
            result = await self.db.execute(
                select(FeedbackTable).where(FeedbackTable.id == feedback_id)
            )
            row = result.scalar_one_or_none()

            if row is None:
                logger.info(
                    "feedback_not_found",
                    feedback_id=feedback_id
                )
                return None

            return self._to_response(row)

        except SQLAlchemyError as e:
            logger.error(
                "feedback_get_failed",
                feedback_id=feedback_id,
                error=str(e),
            )
            raise

    # ─────────────────────────────────────────
    # READ — LIST WITH FILTERS
    # ─────────────────────────────────────────
    async def list_feedback(
        self,
        source_channel: Optional[str] = None,
        processing_stage: Optional[str] = None,
        sentiment_label: Optional[str] = None,
        limit: int = 50,
        offset: int = 0,
    ) -> list[FeedbackResponse]:
        """
        List feedback records with optional filters.

        WHY LIMIT AND OFFSET?
        Never return unlimited records from a database.
        1 million records × JSON serialization = server crash.
        Always paginate. Default limit = 50 is safe.
        """
        try:
            query = select(FeedbackTable)

            # Apply filters only if provided
            if source_channel:
                query = query.where(
                    FeedbackTable.source_channel == source_channel
                )
            if processing_stage:
                query = query.where(
                    FeedbackTable.processing_stage == processing_stage
                )
            if sentiment_label:
                query = query.where(
                    FeedbackTable.sentiment_label == sentiment_label
                )

            # Always sort newest first
            # Always apply limit — never unlimited queries
            query = (
                query
                .order_by(FeedbackTable.created_at.desc())
                .limit(limit)
                .offset(offset)
            )

            result = await self.db.execute(query)
            rows = result.scalars().all()

            logger.info(
                "feedback_listed",
                count=len(rows),
                filters={
                    "source_channel": source_channel,
                    "processing_stage": processing_stage,
                    "sentiment_label": sentiment_label,
                }
            )

            return [self._to_response(row) for row in rows]

        except SQLAlchemyError as e:
            logger.error("feedback_list_failed", error=str(e))
            raise

    # ─────────────────────────────────────────
    # UPDATE — PROCESSING STAGE
    # Called by workers as feedback moves
    # through the processing pipeline
    # ─────────────────────────────────────────
    async def update_stage(
        self,
        feedback_id: str,
        stage: str,
        error_message: Optional[str] = None,
    ) -> bool:
        """
        Update the processing stage of a feedback record.
        Returns True if updated, False if not found.
        """
        try:
            values = {
                "processing_stage": stage,
                "updated_at": datetime.now(timezone.utc),
            }

            if error_message:
                values["error_message"] = error_message

            if stage == "completed":
                values["processed_at"] = datetime.now(timezone.utc)

            result = await self.db.execute(
                update(FeedbackTable)
                .where(FeedbackTable.id == feedback_id)
                .values(**values)
            )

            updated = result.rowcount > 0

            logger.info(
                "feedback_stage_updated",
                feedback_id=feedback_id,
                stage=stage,
                updated=updated,
            )

            return updated

        except SQLAlchemyError as e:
            logger.error(
                "feedback_stage_update_failed",
                feedback_id=feedback_id,
                error=str(e),
            )
            raise

    # ─────────────────────────────────────────
    # PRIVATE HELPER
    # ─────────────────────────────────────────
    def _to_response(self, row: FeedbackTable) -> FeedbackResponse:
        """
        Convert database row → API response model.

        WHY A PRIVATE METHOD?
        Every public method needs this conversion.
        One place to change if FeedbackResponse changes.
        Private (underscore prefix) = internal use only.
        """
        return FeedbackResponse(
            feedback_id=row.id,
            source_channel=row.source_channel,
            feedback_text=row.feedback_text,
            customer_name=row.customer_name,
            rating=row.rating,
            processing_stage=row.processing_stage,
            priority=row.priority,
            sentiment=SentimentResult(
                label=row.sentiment_label,
                score=row.sentiment_score,
                model_used=row.sentiment_model,
            ),
            language=row.language,
            created_at=row.created_at,
            processed_at=row.processed_at,
        )