# Enterprise Feedback Intelligence Platform

A production-grade AI-powered platform that collects, processes, and analyzes
customer feedback using transformer models, vector databases, RAG retrieval,
and multi-agent orchestration.

Built with FastAPI, PostgreSQL, Redis, Celery, ChromaDB, and Groq LLaMA 3.3.

---

## Architecture
[ FEEDBACK SOURCES ]
     Web Forms | Mobile API | Email | CSV | Social
                        │
                        ▼
                [ FastAPI REST API ]
                Validation + Storage
                        │
                        ▼
                [ Redis Message Queue ]
                        │
                        ▼
            [ Celery Background Worker ]
                        │
          ┌─────────────┼─────────────┐
          ▼             ▼             ▼
 Language Detection  DistilBERT   PII Detection
                    Sentiment
                        │
          ┌─────────────┼─────────────┐
          ▼             ▼             ▼
  Sentence-BERT     ChromaDB       Groq LLM
  Embeddings      Vector Store     Analysis
                        │
                        ▼
             [ Multi-Agent System ]
      ResearchAgent + InsightAgent + ReportAgent
                        │
                        ▼
                [ PostgreSQL Storage ]
               Structured Data + Results
---

## Tech Stack

| Layer | Technology | Purpose |
|-------|-----------|---------|
| API Framework | FastAPI 0.111 | REST API + async |
| Validation | Pydantic v2 | Schema validation |
| Database | PostgreSQL 15 | Persistent storage |
| ORM | SQLAlchemy 2.0 | Async DB operations |
| Cache + Queue | Redis 7 | Message broker |
| Task Queue | Celery 5.4 | Background processing |
| Sentiment Model | DistilBERT | Transformer sentiment |
| Embeddings | Sentence-BERT | Semantic vectors |
| Vector Database | ChromaDB 0.5 | Semantic search + RAG |
| LLM | Groq LLaMA 3.3 70B | Deep analysis |
| Agents | Custom ReAct | Multi-agent orchestration |
| Logging | Structlog | Structured JSON logs |
| Testing | Pytest + AsyncIO | 28 automated tests |
| Containerization | Docker | Deployment |

---

## Features

### Core Pipeline
- Multi-channel feedback ingestion (API, web form, email, CSV, mobile, social)
- Async processing with Celery workers
- Real-time sentiment analysis using DistilBERT transformer
- Language detection (langdetect)
- PII detection using regex patterns
- Priority scoring (low / medium / high / critical)

### AI Layer
- Transformer-based sentiment (DistilBERT — runs locally, no API cost)
- Semantic embeddings (Sentence-BERT, 384 dimensions)
- Vector storage and retrieval (ChromaDB)
- RAG retrieval — finds similar past feedback before LLM analysis
- Deep analysis with Groq LLaMA 3.3 70B

### Agentic System
- **ResearchAgent** — searches feedback, analyzes patterns, identifies root causes
- **InsightAgent** — detects trends, anomalies, and business risks
- **ReportAgent** — generates executive markdown reports
- **AgentOrchestrator** — coordinates agents for complex workflows

### Workflows
| Workflow | Agents Used | Time |
|----------|-------------|------|
| quick_analysis | ResearchAgent | 5-10s |
| insights_report | InsightAgent + ReportAgent | 15-20s |
| full_report | All three agents | 30-40s |

---

## Project Structure


feedback_intelligence_platform/
│
├── app/
│   ├── main.py                          # FastAPI entry point
│   ├── core/
│   │   ├── config.py                    # Environment settings
│   │   └── logging.py                   # Structured logging
│   ├── models/
│   │   └── feedback.py                  # Pydantic schemas
│   ├── db/
│   │   ├── base.py                      # SQLAlchemy engine + sessions
│   │   └── models.py                    # Database table definitions
│   ├── services/
│   │   ├── feedback_service.py          # Business logic layer
│   │   └── ai/
│   │       ├── sentiment.py             # DistilBERT sentiment
│   │       ├── embeddings.py            # Sentence-BERT embeddings
│   │       ├── vector_store.py          # ChromaDB operations
│   │       └── llm.py                   # Groq LLM integration
│   ├── agents/
│   │   ├── base_agent.py                # Base agent class
│   │   ├── research_agent.py            # Research agent
│   │   ├── insight_agent.py             # Insight agent
│   │   ├── report_agent.py              # Report agent
│   │   └── orchestrator.py             # Agent coordinator
│   ├── api/
│   │   └── v1/
│   │       └── endpoints/
│   │           ├── feedback.py          # Feedback endpoints
│   │           └── agents.py            # Agent endpoints
│   └── workers/
│       └── feedback_worker.py           # Celery async worker
│
├── tests/
│   └── test_feedback.py                 # 28 automated tests
│
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── .env.example
└── README.md



---

## Quick Start

### Prerequisites

- Python 3.11+
- Docker Desktop
- Groq API key — free at [console.groq.com](https://console.groq.com)

### 1. Clone The Repository

```bash
git clone https://github.com/YOUR_USERNAME/feedback-intelligence-platform.git
cd feedback-intelligence-platform
```

### 2. Set Up Environment

```bash
cp .env.example .env
```

Open `.env` and add your Groq API key:

```bash
GROQ_API_KEY="gsk_your_key_here"
```

### 3. Start Infrastructure

```bash
docker-compose up -d postgres redis
```

### 4. Install Python Dependencies

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Mac/Linux
source venv/bin/activate

pip install -r requirements.txt
```

### 5. Start The API

```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

### 6. Start The Worker (New Terminal)

```bash
# Windows
celery -A app.workers.feedback_worker.celery_app worker --loglevel=info --pool=solo

# Mac/Linux
celery -A app.workers.feedback_worker.celery_app worker --loglevel=info
```

### 7. Groq Documentation

http://localhost:8000/docs


---

## API Reference

### Feedback Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/api/v1/feedback/` | Submit new feedback |
| GET | `/api/v1/feedback/{id}` | Get feedback by ID |
| GET | `/api/v1/feedback/` | List feedback with filters |
| PATCH | `/api/v1/feedback/{id}/stage` | Update processing stage |

#### Submit Feedback

```bash
POST /api/v1/feedback/
Content-Type: application/json

{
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
```

#### List Feedback With Filters

```bash
GET /api/v1/feedback/?source_channel=web_form&sentiment_label=negative&limit=20
```

---

### Agent Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/api/v1/agents/run` | Run agent workflow |
| GET | `/api/v1/agents/workflows` | List available workflows |

#### Run Quick Analysis

```bash
POST /api/v1/agents/run
Content-Type: application/json

{
  "topic": "delivery and shipping complaints",
  "workflow": "quick_analysis"
}
```

#### Run Full Report

```bash
POST /api/v1/agents/run
Content-Type: application/json

{
  "topic": "weekly customer feedback summary",
  "workflow": "full_report"
}
```

---

### System Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/health` | Health check |
| GET | `/docs` | Swagger UI |
| GET | `/redoc` | ReDoc documentation |

---

## Running Tests

```bash
pytest tests/test_feedback.py -v
```

Expected output:

28 passed in 3.20s

---

## Docker Deployment

### Build Image

```bash
docker build -t feedback-platform .
```

### Run Full Stack

```bash
docker-compose up -d
```

### Check All Services

```bash
docker-compose ps
```

### View Logs

```bash
docker-compose logs -f api
docker-compose logs -f worker
```

---

## Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `APP_ENV` | Environment (development/production) | development |
| `DEBUG` | Enable debug mode | False |
| `SECRET_KEY` | Application secret key | change-me |
| `POSTGRES_HOST` | PostgreSQL host | localhost |
| `POSTGRES_PORT` | PostgreSQL port | 5433 |
| `POSTGRES_USER` | PostgreSQL user | feedback_user |
| `POSTGRES_PASSWORD` | PostgreSQL password | feedback_pass |
| `POSTGRES_DB` | PostgreSQL database | feedback_db |
| `REDIS_HOST` | Redis host | localhost |
| `REDIS_PORT` | Redis port | 6379 |
| `GROQ_API_KEY` | Groq API key (required) | — |
| `GROQ_MODEL` | Groq model name | llama-3.3-70b-versatile |

---

## Key Engineering Decisions

**Why async FastAPI?**
Handles thousands of concurrent requests without blocking.
Critical for processing feedback from multiple channels simultaneously.

**Why Celery + Redis queue?**
Decouples API from heavy AI processing.
API responds in <100ms while AI pipeline runs in background.
Supports horizontal scaling — add more workers for more throughput.

**Why DistilBERT locally instead of GPT?**
65x cheaper (free vs per-token cost).
No rate limits.
For classification tasks, fine-tuned small models match large LLMs.

**Why ChromaDB + RAG?**
Gives LLM relevant context from past feedback before analysis.
Semantic search finds similar complaints even with different wording.
Enables trend detection across thousands of records.

**Why custom agents instead of LangChain?**
Full control over agent behavior.
Easier to debug in production.
No framework magic — every step is explicit and traceable.

---

## Roadmap

- [ ] JWT authentication + API key management
- [ ] Rate limiting per API key
- [ ] Alembic database migrations
- [ ] Prometheus metrics + Grafana dashboards
- [ ] Webhook notifications for critical feedback
- [ ] Feedback analytics dashboard
- [ ] Multi-language sentiment support
- [ ] Kubernetes deployment manifests
- [ ] CI/CD pipeline with GitHub Actions

---

## License

MIT License — free to use for portfolio and commercial projects.

---

## Author

Built as an enterprise AI engineering learning project.
Demonstrates production-grade Python backend + AI/ML integration.