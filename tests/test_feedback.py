"""
tests/test_feedback.py
"""

import pytest
import pytest_asyncio
from httpx import AsyncClient, ASGITransport
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine, async_sessionmaker

from app.main import app
from app.core.config import settings
from app.models.feedback import FeedbackCreate, FeedbackRecord
from app.db.base import Base, get_db
from app.services.feedback_service import FeedbackService
from app.workers.feedback_worker import (
    analyze_sentiment_simple,
    detect_pii,
    calculate_priority,
)

# ─────────────────────────────────────────
# TEST ENGINE — function scope
# New connection per test, no sharing
# ─────────────────────────────────────────
test_engine = create_async_engine(
    settings.database_url,
    echo=False,
    # Use NullPool in tests — no connection reuse
    # Prevents "another operation in progress" errors
    poolclass=__import__(
        "sqlalchemy.pool", fromlist=["NullPool"]
    ).NullPool,
)

TestSessionLocal = async_sessionmaker(
    bind=test_engine,
    class_=AsyncSession,
    expire_on_commit=False,
)


# ─────────────────────────────────────────
# FIXTURES
# ─────────────────────────────────────────

@pytest_asyncio.fixture(scope="session", autouse=True)
async def setup_database():
    """Create tables once, drop after all tests."""
    async with test_engine.begin() as conn:
        from app.db import models  # noqa
        await conn.run_sync(Base.metadata.create_all)
    yield
    async with test_engine.begin() as conn:
        await conn.run_sync(Base.metadata.drop_all)


@pytest_asyncio.fixture
async def db_session():
    """Fresh isolated session per test."""
    async with TestSessionLocal() as session:
        yield session
        await session.rollback()


@pytest_asyncio.fixture
async def client():
    """
    HTTP test client with overridden DB dependency.
    Each test gets a fresh client and DB session.
    """
    async def override_get_db():
        async with TestSessionLocal() as session:
            try:
                yield session
                await session.commit()
            except Exception:
                await session.rollback()
                raise

    app.dependency_overrides[get_db] = override_get_db

    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://test"
    ) as ac:
        yield ac

    app.dependency_overrides.clear()


@pytest.fixture
def sample_feedback_data():
    return {
        "feedback_text": "The product quality is excellent but delivery was slow",
        "source_channel": "web_form",
        "customer_name": "Test User",
        "customer_email": "test@example.com",
        "rating": 3,
        "product": {
            "product_name": "Headphones",
            "category": "Electronics"
        },
        "metadata": {"browser": "Chrome"}
    }


# ─────────────────────────────────────────
# SECTION 1 — PYDANTIC MODEL TESTS
# ─────────────────────────────────────────

class TestFeedbackModels:

    def test_feedback_create_valid(self, sample_feedback_data):
        feedback = FeedbackCreate(**sample_feedback_data)
        assert feedback.feedback_text == "The product quality is excellent but delivery was slow"
        assert feedback.source_channel == "web_form"
        assert feedback.rating == 3

    def test_feedback_text_cleaned(self):
        feedback = FeedbackCreate(
            feedback_text="  too   many    spaces   ",
            source_channel="api"
        )
        assert feedback.feedback_text == "too many spaces"

    def test_feedback_text_required(self):
        with pytest.raises(Exception):
            FeedbackCreate(source_channel="api")

    def test_invalid_rating(self):
        with pytest.raises(Exception):
            FeedbackCreate(
                feedback_text="test",
                source_channel="api",
                rating=10
            )

    def test_invalid_email(self):
        with pytest.raises(Exception):
            FeedbackCreate(
                feedback_text="test",
                source_channel="api",
                customer_email="not-an-email"
            )

    def test_invalid_source_channel(self):
        with pytest.raises(Exception):
            FeedbackCreate(
                feedback_text="test",
                source_channel="unknown_channel"
            )

    def test_feedback_record_from_create(self, sample_feedback_data):
        feedback_in = FeedbackCreate(**sample_feedback_data)
        record = FeedbackRecord.from_create(feedback_in)
        assert record.feedback_id is not None
        assert len(record.feedback_id) == 36
        assert record.processing_stage == "received"
        assert record.priority == "medium"
        assert record.sentiment.label == "neutral"

    def test_feedback_record_uuid_unique(self, sample_feedback_data):
        feedback_in = FeedbackCreate(**sample_feedback_data)
        record1 = FeedbackRecord.from_create(feedback_in)
        record2 = FeedbackRecord.from_create(feedback_in)
        assert record1.feedback_id != record2.feedback_id


# ─────────────────────────────────────────
# SECTION 2 — WORKER FUNCTION TESTS
# ─────────────────────────────────────────

class TestWorkerFunctions:

    def test_sentiment_negative(self):
        result = analyze_sentiment_simple(
            "This product is terrible and horrible. Worst purchase ever."
        )
        assert result["label"] == "negative"
        assert result["score"] > 0.5
        assert result["model_used"] == "rule_based"

    def test_sentiment_positive(self):
        result = analyze_sentiment_simple(
            "Amazing product! Excellent quality, absolutely love it."
        )
        assert result["label"] == "positive"
        assert result["score"] > 0.5

    def test_sentiment_neutral(self):
        result = analyze_sentiment_simple("I bought a product.")
        assert result["label"] == "neutral"

    def test_pii_detects_email(self):
        assert detect_pii("Contact me at john@example.com") is True

    def test_pii_detects_phone(self):
        assert detect_pii("Call me at 9876543210") is True

    def test_pii_clean_text(self):
        assert detect_pii("The product quality was great") is False

    def test_priority_critical(self):
        priority = calculate_priority(
            sentiment_label="negative",
            rating=1,
            text="I will file a lawsuit against this company"
        )
        assert priority == "critical"

    def test_priority_high(self):
        priority = calculate_priority(
            sentiment_label="negative",
            rating=1,
            text="terrible product"
        )
        assert priority == "high"

    def test_priority_low(self):
        priority = calculate_priority(
            sentiment_label="positive",
            rating=5,
            text="great product"
        )
        assert priority == "low"


# ─────────────────────────────────────────
# SECTION 3 — SERVICE LAYER TESTS
# ─────────────────────────────────────────

class TestFeedbackService:

    async def test_create_feedback(self, db_session, sample_feedback_data):
        service = FeedbackService(db_session)
        feedback_in = FeedbackCreate(**sample_feedback_data)
        result = await service.create_feedback(feedback_in)
        await db_session.commit()
        assert result.feedback_id is not None
        assert result.source_channel == "web_form"
        assert result.processing_stage == "received"

    async def test_get_feedback(self, db_session, sample_feedback_data):
        service = FeedbackService(db_session)
        feedback_in = FeedbackCreate(**sample_feedback_data)
        created = await service.create_feedback(feedback_in)
        await db_session.commit()
        fetched = await service.get_feedback(created.feedback_id)
        assert fetched is not None
        assert fetched.feedback_id == created.feedback_id

    async def test_get_feedback_not_found(self, db_session):
        service = FeedbackService(db_session)
        result = await service.get_feedback("non-existent-id")
        assert result is None

    async def test_update_stage(self, db_session, sample_feedback_data):
        service = FeedbackService(db_session)
        feedback_in = FeedbackCreate(**sample_feedback_data)
        created = await service.create_feedback(feedback_in)
        await db_session.commit()
        updated = await service.update_stage(created.feedback_id, "analysis")
        assert updated is True

    async def test_list_feedback(self, db_session, sample_feedback_data):
        service = FeedbackService(db_session)
        feedback_in = FeedbackCreate(**sample_feedback_data)
        await service.create_feedback(feedback_in)
        await db_session.commit()
        results = await service.list_feedback(source_channel="web_form")
        assert len(results) >= 1


# ─────────────────────────────────────────
# SECTION 4 — API ENDPOINT TESTS
# ─────────────────────────────────────────

class TestFeedbackAPI:

    async def test_health_check(self, client):
        response = await client.get("/health")
        assert response.status_code == 200
        assert response.json()["status"] == "healthy"

    async def test_create_feedback_api(self, client, sample_feedback_data):
        response = await client.post(
            "/api/v1/feedback/",
            json=sample_feedback_data
        )
        assert response.status_code == 201
        data = response.json()
        assert "feedback_id" in data
        assert data["source_channel"] == "web_form"
        assert data["processing_stage"] == "received"

    async def test_create_feedback_invalid(self, client):
        response = await client.post(
            "/api/v1/feedback/",
            json={"source_channel": "api"}
        )
        assert response.status_code == 422

    async def test_get_feedback_api(self, client, sample_feedback_data):
        create_response = await client.post(
            "/api/v1/feedback/",
            json=sample_feedback_data
        )
        feedback_id = create_response.json()["feedback_id"]
        get_response = await client.get(f"/api/v1/feedback/{feedback_id}")
        assert get_response.status_code == 200
        assert get_response.json()["feedback_id"] == feedback_id

    async def test_get_feedback_not_found_api(self, client):
        response = await client.get("/api/v1/feedback/non-existent-id")
        assert response.status_code == 404

    async def test_list_feedback_api(self, client, sample_feedback_data):
        await client.post("/api/v1/feedback/", json=sample_feedback_data)
        response = await client.get("/api/v1/feedback/")
        assert response.status_code == 200
        assert isinstance(response.json(), list)