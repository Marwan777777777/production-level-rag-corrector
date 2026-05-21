from prometheus_client import Counter, Histogram, Info

APP_INFO = Info("rag_corrector", "RAG Corrector app info")

QUERY_COUNTER = Counter(
    "rag_query_total",
    "Total number of queries received",
)

QUERY_LATENCY = Histogram(
    "rag_query_latency_seconds",
    "Query end-to-end latency",
    buckets=[0.5, 1.0, 2.0, 5.0, 10.0, 30.0, 60.0],
)

REFINEMENT_COUNTER = Counter(
    "rag_refinement_total",
    "Total number of refinement iterations triggered",
)

HALLUCINATION_FLAG_COUNTER = Counter(
    "rag_hallucination_flag_total",
    "Total number of hallucination flags raised",
)

INGEST_COUNTER = Counter(
    "rag_ingest_total",
    "Total number of documents ingested",
)

INGEST_CHUNK_COUNTER = Counter(
    "rag_ingest_chunks_total",
    "Total number of chunks indexed",
)
