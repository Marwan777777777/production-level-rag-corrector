# RAG Corrector — Production-Grade Corrective RAG System

> Most RAG systems answer confidently even when they shouldn't. This one doesn't.

RAG Corrector is a production-ready Corrective RAG (CRAG) pipeline built on Llama 3.1 8B that retrieves, verifies, and only then answers — with a confidence tier system that determines not just *what* to say, but *whether* to say anything at all.

---

## What Makes This Different

### The LLM Doesn't Grade Its Own Homework

Most hallucination detection pipelines ask the LLM to evaluate its own output. That's a conflict of interest — a model that hallucinated an answer will often hallucinate that the answer is correct.

RAG Corrector uses a **cross-encoder reranker as an independent judge**. The reranker has no knowledge of what the LLM said — it scores the generated answer against the source chunks using a separate model entirely. Combined with cosine similarity and token overlap scoring, this creates a multi-signal confidence score the LLM cannot influence.

### 4-Source Minimum Requirement

The system requires a minimum of **4 relevant source chunks** before generating any answer. A single highly-scored chunk is not enough. This forces the pipeline to confirm consensus across multiple sources before committing to a response — eliminating confident answers built on a single point of failure.

### Confidence-Tiered Responses

Rather than returning a binary answer or refusal, RAG Corrector maps confidence scores to five distinct response behaviors:

| Confidence | Behavior |
|---|---|
| **85–100%** | ✅ Full detailed answer with all sources cited |
| **60–85%** | 🚩 Red flag warning + top 2 conflicting answers presented |
| **40–60%** | ⚠️ Warning + short best-available answer |
| **15–40%** | 🔒 Hard warning + gated content behind explicit user consent ("I agree to view this content") |
| **<15%** | ❌ Full refusal — no answer returned under any circumstance |

The consent gate at 15–40% is deliberate. It shifts responsibility to the user while making the system's uncertainty impossible to ignore.

---

## Architecture

### Stack

| Layer | Technology |
|---|---|
| LLM | Llama 3.1 8B via Ollama |
| Embeddings | BGE-M3 via sentence-transformers |
| Vector Store | Qdrant (self-hosted, Docker) |
| API | FastAPI + SSE streaming |
| Observability | PostgreSQL + Prometheus + Grafana |
| Infrastructure | Docker Compose, K8s-ready |

### Pipeline Flow

```
User Query
    │
    ▼
[HyDE] Generate hypothetical answer → embed it
    │         (only when initial retrieval confidence is low)
    ▼
[Retriever] Search Qdrant (hierarchical: parent + child chunks)
    │
    ▼
[Reranker] Cross-encoder scores chunks independently
    │
    ▼
[Relevance Filter] Drop chunks below threshold
    │         (minimum 4 sources required to proceed)
    ▼
[Answerer] Generate answer from verified chunks only (SSE stream)
    │
    ▼
[Hallucination Detector] Multi-signal confidence scoring:
    ├── Cosine similarity: answer embeddings vs source chunks
    ├── Token overlap: keyword matching against verified sources  
    └── Reranker score: cross-encoder judges answer against sources
                        independently (no LLM self-evaluation)
    │
    ├─ 85–100% → Full answer + sources
    ├─ 60–85%  → Red flag + top 2 answers
    ├─ 40–60%  → Warning + short answer
    ├─ 15–40%  → Consent gate → answer on agreement
    └─ <15%    → Hard refusal
    │
    ▼
[Refiner] If weak → rewrite query → loop (max 3 iterations)
    │
    ▼
[PostgreSQL] Log everything: query, chunks, scores, flags
[Prometheus] Emit metrics: latency, confidence distribution, refine rate
```

---

## Project Structure

```
rag-corrector/
├── docker-compose.yml
├── .env.example
├── app/
│   ├── main.py                  # FastAPI entrypoint + SSE
│   ├── config.py                # Settings via pydantic-settings
│   ├── api/
│   │   ├── routes/
│   │   │   ├── query.py         # POST /query (SSE stream)
│   │   │   └── ingest.py        # POST /ingest (PDF/URL/text)
│   │   └── middleware.py        # Logging, error handling
│   ├── core/
│   │   ├── ingestion/
│   │   │   ├── loader.py        # PDF, URL, text loaders
│   │   │   ├── chunker.py       # Semantic + hierarchical hybrid
│   │   │   └── embedder.py      # BGE-M3 embeddings
│   │   ├── retrieval/
│   │   │   ├── retriever.py     # Qdrant search
│   │   │   ├── reranker.py      # Cross-encoder reranking + hallucination judge
│   │   │   ├── hyde.py          # HyDE hypothetical doc generation
│   │   │   └── relevance.py     # Relevance scoring & filtering
│   │   ├── generation/
│   │   │   ├── llm.py           # Ollama Llama 3.1 8B client
│   │   │   ├── answerer.py      # Answer generation with source grounding
│   │   │   ├── hallucination.py # Multi-signal confidence scoring
│   │   │   └── refiner.py       # Iterative refinement loop
│   │   └── pipeline.py          # Full pipeline orchestration
│   ├── db/
│   │   ├── postgres.py          # Async SQLAlchemy
│   │   └── models.py            # QueryLog, RetrievalLog, HallucinationFlag
│   └── observability/
│       ├── metrics.py           # Prometheus metrics
│       └── logger.py            # Structured JSON logging
├── infra/
│   ├── prometheus.yml
│   ├── grafana/dashboards/
│   └── k8s/                     # K8s manifests
├── tests/
│   ├── test_chunker.py
│   ├── test_retrieval.py
│   └── test_pipeline.py
└── requirements.txt
```

---

## Getting Started

### Prerequisites

- Docker + Docker Compose
- Ollama installed locally
- 16GB RAM minimum (BGE-M3 ~570MB + Llama 3.1 8B ~5GB)

### Run

```bash
# Pull the LLM
ollama pull llama3.1:8b

# Clone and configure
git clone https://github.com/Marwan7777777/production-level-rag-corrector
cd production-level-rag-corrector
cp .env.example .env

# Start all services
docker-compose up -d
```

API available at `http://localhost:8000`
Swagger UI at `http://localhost:8000/docs`
Grafana at `http://localhost:3000`

### Ingest a Document

```bash
# From URL
curl -X POST http://localhost:8000/api/v1/ingest/url \
  -H "Content-Type: application/json" \
  -d '{"url": "https://example.com/doc", "collection_name": "my_docs"}'

# From file
curl -X POST http://localhost:8000/api/v1/ingest/file \
  -F "file=@document.pdf"
```

### Query

```bash
curl -X POST http://localhost:8000/api/v1/query \
  -H "Content-Type: application/json" \
  -d '{"query": "your question here", "collection_name": "my_docs"}'
```

---

## Observability

Every query is logged to PostgreSQL with full traceability:
- Query text and timestamp
- Retrieved chunks and relevance scores
- Reranker scores per chunk
- Confidence tier assigned
- Number of refinement iterations
- Final answer and sources

Prometheus metrics include confidence score distribution, retrieval latency, refinement rate, and hallucination flag frequency — all visualized in Grafana.

---

## Engineering Decisions

**Why not let the LLM evaluate itself?** A model that hallucinated will hallucinate that it didn't. The reranker is a separate model with no access to the generation process — it scores purely on semantic alignment between the answer and the source material.

**Why 4 sources minimum?** Single-source answers are one citation away from being wrong. Requiring 4 relevant chunks forces genuine consensus before the pipeline commits to a response.

**Why a consent gate instead of just refusing?** Hard refusals at low confidence lose potentially useful information. The consent gate at 15–40% preserves user autonomy while making the system's uncertainty explicit and impossible to miss.

**Why HyDE only when needed?** Running HyDE on every query adds latency for clear, specific queries that retrieve well on their own. HyDE activates only when initial retrieval confidence is below threshold.

---

## Built With

Python · FastAPI · Llama 3.1 8B · BGE-M3 · Qdrant · PostgreSQL · Prometheus · Grafana · Docker

---

*Built by [Marwan Mahmoud](https://www.linkedin.com/in/marwan-mahmoud-78a2aa371) — Cairo, Egypt*
