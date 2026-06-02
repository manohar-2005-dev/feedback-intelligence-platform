"""
app/models/feedback.py

Pydantic models (schemas) for the Feedback Intelligence Platform.
"""

import uuid
from datetime import datetime, timezone
from typing import Optional
from enum import Enum
import arrow
from pydantic import BaseModel, Field, field_validator


# ─────────────────────────────────────────
# ENUMS
# ─────────────────────────────────────────

class SourceChannel(str, Enum):
    WEB_FORM = "web_form"
    API      = "api"
    EMAIL    = "email"
    CSV      = "csv"
    MOBILE   = "mobile"
    SOCIAL   = "social"


class ProcessingStage(str, Enum):
    RECEIVED  = "received"
    CLEANING  = "cleaning"
    ANALYSIS  = "analysis"
    EMBEDDING = "embedding"
    COMPLETED = "completed"
    FAILED    = "failed"


class PriorityLevel(str, Enum):
    LOW      = "low"
    MEDIUM   = "medium"
    HIGH     = "high"
    CRITICAL = "critical"


class SentimentLabel(str, Enum):
    POSITIVE = "positive"
    NEGATIVE = "negative"
    NEUTRAL  = "neutral"
    MIXED    = "mixed"


# ─────────────────────────────────────────
# NESTED MODELS
# ─────────────────────────────────────────

class SentimentResult(BaseModel):
    # REPLACE WITH
    label: SentimentLabel = Field(default="neutral")
    score:      float          = Field(default=0.0, ge=0.0, le=1.0)
    model_used: str            = Field(default="pending")

    model_config = {"use_enum_values": True,
                    "protected_namespaces": ()}


class ProductMetadata(BaseModel):
    product_id:   Optional[str] = None
    product_name: Optional[str] = None
    category:     Optional[str] = None
    version:      Optional[str] = None


# ─────────────────────────────────────────
# MODEL 1 — FEEDBACK CREATE (INPUT)
# ─────────────────────────────────────────

class FeedbackCreate(BaseModel):
    # Required fields
    feedback_text:  str           = Field(
        ...,
        min_length=1,
        max_length=10000,
        description="The actual feedback content"
    )
    source_channel: SourceChannel = Field(
        ...,
        description="Which channel this feedback came from"
    )

    # Optional business fields
    customer_name:  Optional[str]             = Field(default=None, max_length=255)
    customer_email: Optional[str]             = Field(default=None)
    rating:         Optional[int]             = Field(default=None, ge=1, le=5)
    product:        Optional[ProductMetadata] = None
    metadata:       dict                      = Field(default_factory=dict)

    @field_validator("feedback_text")
    @classmethod
    def clean_feedback_text(cls, value: str) -> str:
        return " ".join(value.split())

    @field_validator("customer_email")
    @classmethod
    def validate_email(cls, value: Optional[str]) -> Optional[str]:
        if value is None or value.strip() == "":
            return None
        if "@" not in value or "." not in value.split("@")[-1]:
            raise ValueError("Invalid email format")
        return value.lower().strip()

    model_config = {
        "use_enum_values": True,
        "json_schema_extra": {
            "example": {
                "feedback_text": "The product quality is excellent but delivery was slow",
                "source_channel": "web_form",
                "customer_name": "John Doe",
                "customer_email": "john@example.com",
                "rating": 3,
                "product": {
                    "product_name": "Wireless Headphones",
                    "category": "Electronics"
                },
                "metadata": {
                    "browser": "Chrome",
                    "page": "/checkout"
                }
            }
        }
    }


# ─────────────────────────────────────────
# MODEL 2 — FEEDBACK RECORD (INTERNAL)
# ─────────────────────────────────────────

class FeedbackRecord(BaseModel):
    # ── LAYER 1: IDENTITY ──────────────────
    feedback_id:    str = Field(
        default_factory=lambda: str(uuid.uuid4()),
        description="System-generated unique identifier"
    )
    source_channel: SourceChannel

    # ── LAYER 2: BUSINESS ──────────────────
    feedback_text:  str
    customer_name:  Optional[str]             = None
    customer_email: Optional[str]             = None
    rating:         Optional[int]             = None
    product:        Optional[ProductMetadata] = None
    metadata:       dict                      = Field(default_factory=dict)

    # ── LAYER 3: SYSTEM ────────────────────
    # REPLACE WITH
    processing_stage: ProcessingStage = Field(default="received")
    priority:         PriorityLevel   = Field(default="medium")
    sentiment:        SentimentResult = Field(default_factory=SentimentResult)
    language:         str             = Field(default="unknown")
    is_pii_detected:  bool            = False
    error_message:    Optional[str]   = None

    # ── TIMESTAMPS ─────────────────────────
    created_at:   datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )
    updated_at:   datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )
    processed_at: Optional[datetime] = None

    @classmethod
    def from_create(cls, feedback_create: FeedbackCreate) -> "FeedbackRecord":
        return cls(
            feedback_text=feedback_create.feedback_text,
            source_channel=feedback_create.source_channel,
            customer_name=feedback_create.customer_name,
            customer_email=feedback_create.customer_email,
            rating=feedback_create.rating,
            product=feedback_create.product,
            metadata=feedback_create.metadata,
        )

    model_config = {"use_enum_values": True}


# ─────────────────────────────────────────
# MODEL 3 — FEEDBACK RESPONSE (OUTPUT)
# ─────────────────────────────────────────

class FeedbackResponse(BaseModel):
    feedback_id:      str
    source_channel:   str
    feedback_text:    str
    customer_name:    Optional[str]   = None
    rating:           Optional[int]   = None
    processing_stage: str
    priority:         str
    sentiment:        SentimentResult
    language:         str
    created_at:       datetime
    processed_at:     Optional[datetime] = None

    model_config = {"use_enum_values": True}
