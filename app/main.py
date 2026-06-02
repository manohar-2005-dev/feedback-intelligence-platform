"""
app/main.py

FastAPI application entry point.

THIS FILE:
- Creates the FastAPI app instance
- Registers startup and shutdown events
- Mounts all API routers
- Adds middleware (CORS, logging)
- Provides health check endpoint

STARTUP ORDER MATTERS:
1. Logging must initialize first (everything else logs)
2. Database must initialize second (routes need it)
3. Routes register last (they depend on DB + logging)
"""

from contextlib import asynccontextmanager
from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import time

from app.core.config import settings
from app.core.logging import setup_logging, get_logger
from app.db.base import init_db, close_db
from app.api.v1.endpoints.feedback import router as feedback_router
from app.api.v1.endpoints.agents import router as agents_router

# Initialize logging FIRST before anything else
setup_logging()
logger = get_logger(__name__)


# ─────────────────────────────────────────
# LIFESPAN
# Handles startup and shutdown events.
# Replaces deprecated @app.on_event pattern.
# ─────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Everything before yield → runs on startup
    Everything after yield  → runs on shutdown

    WHY LIFESPAN AND NOT @app.on_event?
    @app.on_event is deprecated in FastAPI 0.93+
    Lifespan is the modern recommended approach.
    It's also cleaner — startup and shutdown in one place.
    """

    # ── STARTUP ────────────────────────────
    logger.info(
        "application_starting",
        app_name=settings.app_name,
        version=settings.app_version,
        environment=settings.app_env,
    )

    # Initialize database tables
    await init_db()

    logger.info("application_ready", host=settings.api_host, port=settings.api_port)

    yield  # Application runs here

    # ── SHUTDOWN ───────────────────────────
    logger.info("application_shutting_down")
    await close_db()
    logger.info("application_stopped")


# ─────────────────────────────────────────
# APP INSTANCE
# ─────────────────────────────────────────
app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description="Enterprise-grade feedback intelligence platform",

    # API docs available at /docs (Swagger) and /redoc
    docs_url="/docs",
    redoc_url="/redoc",

    # Disable docs in production — security best practice
    # docs_url=None if settings.is_production else "/docs",

    lifespan=lifespan,
)


# ─────────────────────────────────────────
# CORS MIDDLEWARE
# Allows frontend (React) to call this API
# from a different domain/port.
#
# WHY CORS?
# Browsers block cross-origin requests by default.
# Your React app on localhost:3000 can't call
# your API on localhost:8000 without CORS headers.
# ─────────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",    # React dev server
        "http://localhost:8080",    # Alternative frontend port
    ],
    allow_credentials=True,
    allow_methods=["*"],            # GET, POST, PUT, PATCH, DELETE
    allow_headers=["*"],
)


# ─────────────────────────────────────────
# REQUEST LOGGING MIDDLEWARE
# Logs every incoming request and response time.
# Critical for debugging and monitoring.
# ─────────────────────────────────────────
@app.middleware("http")
async def log_requests(request: Request, call_next):
    """
    Runs for EVERY request before and after the route handler.

    Logs:
    - Method and path
    - Response status code
    - Time taken (latency)

    This is how you track slow endpoints in production.
    If p95 latency > 200ms, something needs optimization.
    """
    start_time = time.time()

    response = await call_next(request)

    duration_ms = round((time.time() - start_time) * 1000, 2)

    logger.info(
        "http_request",
        method=request.method,
        path=request.url.path,
        status_code=response.status_code,
        duration_ms=duration_ms,
    )

    return response


# ─────────────────────────────────────────
# GLOBAL EXCEPTION HANDLER
# Catches any unhandled exception.
# Returns clean JSON instead of HTML error page.
# ─────────────────────────────────────────
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    """
    Catches any unhandled exception across the entire app.

    WHY IMPORTANT?
    Without this, unhandled errors return HTML error pages.
    API clients expect JSON. Always return JSON from an API.

    In production, never expose internal error details.
    Log the full error internally, return safe message externally.
    """
    logger.error(
        "unhandled_exception",
        path=request.url.path,
        method=request.method,
        error=str(exc),
        error_type=type(exc).__name__,
    )

    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "error": "internal_server_error",
            "message": "An unexpected error occurred",
            # Never expose internal details in production
        },
    )


# ─────────────────────────────────────────
# ROUTES
# ─────────────────────────────────────────

# Health check — no auth required
# Load balancers ping this to know if app is alive
@app.get(
    "/health",
    tags=["system"],
    summary="Health check",
)
async def health_check():
    """
    Returns system health status.

    WHY A HEALTH ENDPOINT?
    - Kubernetes liveness probe pings this
    - Load balancers check this before routing traffic
    - Monitoring systems alert if this returns non-200

    If this returns 200 → app is alive
    If this returns 500 → app is broken, stop sending traffic
    """
    return {
        "status": "healthy",
        "app": settings.app_name,
        "version": settings.app_version,
        "environment": settings.app_env,
    }


# Mount feedback routes under /api/v1/feedback
app.include_router(
    feedback_router,
    prefix=settings.api_prefix,    # /api/v1
)

app.include_router(
    agents_router,
    prefix=settings.api_prefix,
)