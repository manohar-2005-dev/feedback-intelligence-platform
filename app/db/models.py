"""
app/db/models.py

SQLAlchemy database table definitions.

DIFFERENCE FROM app/models/feedback.py:
- Pydantic models = data shape for API layer
- SQLAlchemy models = data shape for database layer

This file defines the actual PostgreSQL tables,
columns, types, indexes, and constraints.
"""

from datetime import datetime, timezone
from sqlalchemy import (
    String,
    Integer,
    Float,
    Boolean,
    DateTime,
    Text,
    Index,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import Mapped, mapped_column
import uuid

from app.db.base import Base


class FeedbackTable(Base):
    """
    PostgreSQL table for storing feedback records.

    TABLE DESIGN DECISIONS:

    1. UUID as primary key
       → Distributed-safe, no collision across servers

    2. JSONB for product and metadata
       → Flexible schema for varying source data
       → PostgreSQL JSONB is indexable and queryable
       → Better than multiple nullable columns

    3. Indexes on high-query columns
       → source_channel: we filter by channel often
       → processing_stage: workers query for pending records
       → created_at: dashboards sort by time
       → sentiment_label: analytics filter by sentiment

    4. server_default for timestamps
       → Database sets the time, not application
       → Prevents clock skew between app servers
    """

    __tablename__ = "feedback"

    # ─────────────────────────────────────────
    # PRIMARY KEY
    # ─────────────────────────────────────────
    id: Mapped[str] = mapped_column(
        String(36),
        primary_key=True,
        default=lambda: str(uuid.uuid4()),
        comment="UUID primary key — distributed safe"
    )

    # ─────────────────────────────────────────
    # LAYER 2: BUSINESS FIELDS
    # ─────────────────────────────────────────
    feedback_text: Mapped[str] = mapped_column(
        Text,
        nullable=False,
        comment="Raw feedback content from customer"
    )

    source_channel: Mapped[str] = mapped_column(
        String(50),
        nullable=False,
        comment="Origin channel: web_form, api, email, csv, mobile, social"
    )

    customer_name: Mapped[str | None] = mapped_column(
        String(255),
        nullable=True,
        comment="Customer name — PII, handle carefully"
    )

    customer_email: Mapped[str | None] = mapped_column(
        String(255),
        nullable=True,
        comment="Customer email — PII, handle carefully"
    )

    rating: Mapped[int | None] = mapped_column(
        Integer,
        nullable=True,
        comment="Numeric rating 1-5 if provided"
    )

    # JSONB stores structured data flexibly
    # product = {"product_name": "...", "category": "..."}
    product: Mapped[dict | None] = mapped_column(
        JSONB,
        nullable=True,
        comment="Product details as flexible JSON"
    )

    # metadata = {"browser": "Chrome", "device": "mobile"}
    extra_metadata: Mapped[dict] = mapped_column(
        JSONB,
        nullable=False,
        default=dict,
        server_default="{}",
        comment="Source-specific metadata as flexible JSON"
    )

    # ─────────────────────────────────────────
    # LAYER 3: SYSTEM FIELDS
    # ─────────────────────────────────────────
    processing_stage: Mapped[str] = mapped_column(
        String(50),
        nullable=False,
        default="received",
        server_default="received",
        comment="Current pipeline stage"
    )

    priority: Mapped[str] = mapped_column(
        String(20),
        nullable=False,
        default="medium",
        server_default="medium",
        comment="Priority level: low, medium, high, critical"
    )

    language: Mapped[str] = mapped_column(
        String(10),
        nullable=False,
        default="unknown",
        server_default="unknown",
        comment="Detected language code e.g. en, hi, es"
    )

    is_pii_detected: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
        default=False,
        server_default="false",
        comment="Whether PII was found and masked"
    )

    error_message: Mapped[str | None] = mapped_column(
        Text,
        nullable=True,
        comment="Error details if processing failed"
    )

    # ─────────────────────────────────────────
    # SENTIMENT FIELDS
    # Stored flat (not nested JSON) for
    # efficient filtering and indexing
    # ─────────────────────────────────────────
    sentiment_label: Mapped[str] = mapped_column(
        String(20),
        nullable=False,
        default="neutral",
        server_default="neutral",
        comment="Sentiment: positive, negative, neutral, mixed"
    )

    sentiment_score: Mapped[float] = mapped_column(
        Float,
        nullable=False,
        default=0.0,
        server_default="0.0",
        comment="Confidence score 0.0 to 1.0"
    )

    sentiment_model: Mapped[str] = mapped_column(
        String(100),
        nullable=False,
        default="pending",
        server_default="pending",
        comment="Which model produced the sentiment result"
    )

    # ─────────────────────────────────────────
    # TIMESTAMPS
    # server_default = database sets the value
    # onupdate = automatically updates on change
    # ─────────────────────────────────────────
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
        comment="When feedback entered the system"
    )

    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
        onupdate=func.now(),
        comment="Last time this record was modified"
    )

    processed_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
        comment="When processing completed"
    )

    # ─────────────────────────────────────────
    # INDEXES
    # Add indexes on columns you filter/sort by
    # Too many indexes slow down writes
    # Too few indexes slow down reads
    # Balance is key
    # ─────────────────────────────────────────
    __table_args__ = (
        # Filter by channel: "show me all API feedback"
        Index("ix_feedback_source_channel", "source_channel"),

        # Workers query: "give me all received records to process"
        Index("ix_feedback_processing_stage", "processing_stage"),

        # Analytics: "show me all negative feedback"
        Index("ix_feedback_sentiment_label", "sentiment_label"),

        # Dashboards: "show me feedback from last 7 days"
        Index("ix_feedback_created_at", "created_at"),

        # Priority queue: "show me critical unprocessed items"
        Index("ix_feedback_priority", "priority"),

        # Composite: workers query stage + created_at together
        Index(
            "ix_feedback_stage_created",
            "processing_stage",
            "created_at"
        ),
    )

    def __repr__(self) -> str:
        return (
            f"<FeedbackTable("
            f"id={self.id}, "
            f"channel={self.source_channel}, "
            f"stage={self.processing_stage}, "
            f"sentiment={self.sentiment_label}"
            f")>"
        )