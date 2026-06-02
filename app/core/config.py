"""
app/core/config.py

Central configuration management for the platform.

WHY THIS EXISTS:
- Single source of truth for all settings
- Reads from environment variables automatically
- Validates config values at startup (not at runtime)
- If a required variable is missing, the app fails IMMEDIATELY
  with a clear error — not silently later when it's used

INDUSTRY PATTERN: The Settings class pattern is used in
virtually every production FastAPI application.
"""

from pydantic_settings import BaseSettings
from pydantic import Field, computed_field
from functools import lru_cache
from typing import Optional


class Settings(BaseSettings):
    """
    Pydantic reads each field from environment variables automatically.
    Field names map directly to .env variable names.
    If a required field is missing from .env, app startup fails immediately.
    """

    # ─────────────────────────────────────────
    # APPLICATION
    # ─────────────────────────────────────────
    app_name: str = Field(default="Feedback Intelligence Platform")
    app_version: str = Field(default="1.0.0")
    app_env: str = Field(default="development")
    debug: bool = Field(default=False)
    secret_key: str = Field(default="change-me-in-production")

    # ─────────────────────────────────────────
    # API
    # ─────────────────────────────────────────
    api_host: str = Field(default="0.0.0.0")
    api_port: int = Field(default=8000)
    api_prefix: str = Field(default="/api/v1")

    # ─────────────────────────────────────────
    # POSTGRESQL
    # ─────────────────────────────────────────
    postgres_user: str = Field(default="feedback_user")
    postgres_password: str = Field(default="feedback_pass")
    postgres_host: str = Field(default="localhost")
    postgres_port: int = Field(default=5432)
    postgres_db: str = Field(default="feedback_db")

    # ─────────────────────────────────────────
    # REDIS
    # ─────────────────────────────────────────
    redis_host: str = Field(default="localhost")
    redis_port: int = Field(default=6379)
    redis_db: int = Field(default=0)

    # ─────────────────────────────────────────
    # CELERY
    # ─────────────────────────────────────────
    celery_broker_url: str = Field(default="redis://localhost:6379/0")
    celery_result_backend: str = Field(default="redis://localhost:6379/1")

    # ─────────────────────────────────────────
    # AI
    # ─────────────────────────────────────────
    # AI
    openai_api_key: Optional[str] = Field(default=None)
    groq_api_key:   Optional[str] = Field(default=None)
    groq_model: str = Field(default="llama-3.3-70b-versatile")  
    # Render deployment — overrides individual fields
    database_url_override: Optional[str] = Field(default=None, alias="DATABASE_URL")
    redis_url_override:    Optional[str] = Field(default=None, alias="REDIS_URL")

    # ─────────────────────────────────────────
    # COMPUTED FIELDS
    # These are built FROM other fields automatically
    # No need to set them in .env
    # ─────────────────────────────────────────
    @computed_field
    @property
    def database_url(self) -> str:
    # Render provides DATABASE_URL directly
    # Local dev uses individual postgres_* fields
       if self.database_url_override:
           
           url = self.database_url_override
           url = url.replace("postgres://", "postgresql+asyncpg://")
           url = url.replace("postgresql://", "postgresql+asyncpg://")
           url = url.strip().strip("<>")
           return url
       return (
        f"postgresql+asyncpg://"
        f"{self.postgres_user}:{self.postgres_password}"
        f"@{self.postgres_host}:{self.postgres_port}"
        f"/{self.postgres_db}"
       )

    @computed_field
    @property
    def redis_url(self) -> str:
    # Render provides REDIS_URL directly
    # Local dev uses individual redis_* fields
       if self.redis_url_override:
           url = self.redis_url_override
           url = url.strip().strip("<>")
           return url
       return f"redis://{self.redis_host}:{self.redis_port}/{self.redis_db}"

    @computed_field
    @property
    def is_production(self) -> bool:
        """
        Simple helper — lets us write:
            if settings.is_production:
                # enable strict security
        Instead of:
            if settings.app_env == "production":
        """
        return self.app_env == "production"
    @computed_field
    @property
    def celery_broker(self) -> str:
        
        if self.redis_url_override:
            url = self.redis_url_override.strip().strip("<>")
            return f"{url}/0"
        return self.celery_broker_url

    @computed_field
    @property
    def celery_backend(self) -> str:
        if self.redis_url_override:
            url = self.redis_url_override.strip().strip("<>")
            return f"{url}/1"
        return self.celery_result_backend

    class Config:
        """
        Tells Pydantic where to read environment variables from.
        env_file = read from .env file
        case_sensitive = False means POSTGRES_HOST and postgres_host both work
        """
        env_file = ".env"
        case_sensitive = False
        extra = "ignore"  # ignore unknown env variables silently


# ─────────────────────────────────────────
# SINGLETON PATTERN
# ─────────────────────────────────────────
@lru_cache()
def get_settings() -> Settings:
    """
    WHY lru_cache?

    Without cache: every time something calls get_settings(),
    Python re-reads the .env file from disk. Wasteful.

    With lru_cache: .env is read ONCE on first call.
    Every subsequent call returns the same Settings object from memory.

    This is the Singleton pattern — one shared instance across the app.
    """
    return Settings()


# ─────────────────────────────────────────
# CONVENIENCE IMPORT
# ─────────────────────────────────────────
# Other files import like this:
#   from app.core.config import settings
settings = get_settings()

