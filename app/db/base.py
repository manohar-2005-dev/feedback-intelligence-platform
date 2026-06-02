"""
app/db/base.py

Database connection and session management.

WHY THIS FILE EXISTS:
- Creates the async SQLAlchemy engine (connection to PostgreSQL)
- Creates the session factory (how we get database sessions)
- Provides the base class all database models inherit from
- Provides the get_db dependency for FastAPI route injection

KEY CONCEPTS:
- Engine    → the actual connection pool to PostgreSQL
- Session   → a single unit of work with the database
- Base      → parent class for all ORM table definitions
- get_db    → FastAPI dependency that provides a session per request
"""

from sqlalchemy.ext.asyncio import (
    AsyncSession,
    AsyncEngine,
    create_async_engine,
    async_sessionmaker,
)
from sqlalchemy.orm import DeclarativeBase
from sqlalchemy import event
import logging

from app.core.config import settings
from app.core.logging import get_logger

logger = get_logger(__name__)


# ─────────────────────────────────────────
# DATABASE ENGINE
# The engine manages the connection pool.
# Connection pool = a set of pre-opened
# database connections ready to be reused.
#
# WHY A POOL?
# Opening a new DB connection takes ~50-100ms.
# With a pool, connections are reused.
# 1000 requests reuse 10 connections = fast.
# ─────────────────────────────────────────
engine: AsyncEngine = create_async_engine(
    url=settings.database_url,

    # Print SQL queries in development
    # NEVER enable in production — leaks sensitive data in logs
    echo=settings.debug,

    # Connection pool settings
    pool_size=10,          # maintain 10 open connections
    max_overflow=20,       # allow 20 extra connections under heavy load
    pool_pre_ping=True,    # test connection before using it
                           # prevents "connection closed" errors
    pool_recycle=3600,     # recycle connections every hour
                           # prevents stale connection issues
)


# ─────────────────────────────────────────
# SESSION FACTORY
# Creates new Session objects on demand.
# Each request gets its own session.
# Sessions are NOT shared between requests.
#
# WHY NOT SHARE SESSIONS?
# Sessions track changes (dirty state).
# Sharing sessions between requests causes
# data corruption and race conditions.
# ─────────────────────────────────────────
AsyncSessionLocal = async_sessionmaker(
    bind=engine,
    class_=AsyncSession,
    expire_on_commit=False,  # don't expire objects after commit
                             # so we can still read them after saving
    autocommit=False,        # we control when to commit
    autoflush=False,         # we control when to flush
)


# ─────────────────────────────────────────
# DECLARATIVE BASE
# All database table models inherit from this.
# SQLAlchemy uses it to track all tables.
#
# USAGE in app/db/models.py:
#   from app.db.base import Base
#   class FeedbackTable(Base):
#       __tablename__ = "feedback"
#       ...
# ─────────────────────────────────────────
class Base(DeclarativeBase):
    pass


# ─────────────────────────────────────────
# DATABASE DEPENDENCY
# FastAPI injects this into route handlers.
# Automatically opens and closes sessions.
# Automatically rolls back on errors.
#
# USAGE in route handlers:
#   async def create_feedback(db: AsyncSession = Depends(get_db)):
#       ...
# ─────────────────────────────────────────
async def get_db():
    """
    FastAPI dependency that provides a database session.

    HOW IT WORKS:
    1. Opens a new session for each request
    2. Yields it to the route handler
    3. If no error → commits transaction
    4. If error → rolls back transaction
    5. Always closes session when done

    The try/finally pattern ensures the session
    is ALWAYS closed, even if an exception occurs.
    This prevents connection leaks.
    """
    async with AsyncSessionLocal() as session:
        try:
            yield session
            await session.commit()
        except Exception as e:
            await session.rollback()
            logger.error(
                "database_session_error",
                error=str(e),
                error_type=type(e).__name__
            )
            raise
        finally:
            await session.close()


# ─────────────────────────────────────────
# DATABASE INITIALIZATION
# Creates all tables on startup if they
# don't exist yet.
#
# NOTE: In production, use Alembic migrations
# instead of create_all. Alembic tracks schema
# changes like Git tracks code changes.
# create_all is fine for development only.
# ─────────────────────────────────────────
async def init_db() -> None:
    """
    Initialize database tables.
    Called once at application startup.
    """
    try:
        async with engine.begin() as conn:
            # Import all models so Base knows about them
            from app.db import models  # noqa: F401

            # Create tables that don't exist yet
            # Does NOT modify existing tables
            await conn.run_sync(Base.metadata.create_all)

        logger.info("database_initialized", status="success")

    except Exception as e:
        logger.error(
            "database_initialization_failed",
            error=str(e)
        )
        raise


async def close_db() -> None:
    """
    Close database connection pool.
    Called when application shuts down.
    """
    await engine.dispose()
    logger.info("database_connection_closed")