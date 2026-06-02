# ─────────────────────────────────────────
# BASE IMAGE
# Python 3.11 slim — smaller than full image
# Less attack surface, faster pulls
# ─────────────────────────────────────────
FROM python:3.11-slim

# ─────────────────────────────────────────
# ENVIRONMENT VARIABLES
# Prevents Python from writing .pyc files
# Ensures logs appear immediately (no buffering)
# ─────────────────────────────────────────
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app

# ─────────────────────────────────────────
# WORKING DIRECTORY
# All commands run from here
# ─────────────────────────────────────────
WORKDIR /app

# ─────────────────────────────────────────
# SYSTEM DEPENDENCIES
# Required for asyncpg and some ML packages
# ─────────────────────────────────────────
RUN apt-get update && apt-get install -y \
    gcc \
    g++ \
    curl \
    && rm -rf /var/lib/apt/lists/*

# ─────────────────────────────────────────
# PYTHON DEPENDENCIES
# Copy requirements first — Docker layer caching
# If requirements don't change, this layer
# is cached and skipped on rebuilds
# ─────────────────────────────────────────
COPY requirements.txt .

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir -r requirements.txt

# ─────────────────────────────────────────
# APPLICATION CODE
# Copy after dependencies — faster rebuilds
# when only code changes
# ─────────────────────────────────────────
COPY . .

# ─────────────────────────────────────────
# PORT
# Document which port the app uses
# ─────────────────────────────────────────
EXPOSE 8000

# ─────────────────────────────────────────
# STARTUP COMMAND
# --workers 1 for simple deployment
# --host 0.0.0.0 to accept external connections
# ─────────────────────────────────────────
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]