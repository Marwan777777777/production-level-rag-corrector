"""
relevance.py — Two responsibilities:

  1. RELEVANCE FILTERING
     Score chunks against query, drop below threshold.

  2. SAFETY-CRITICAL DOMAIN DETECTION (Hybrid: LLM + Keywords)
     Uses Llama 3.1 8B for nuanced classification + fast keyword fallback.
"""
import logging
import re
from typing import List, Tuple

from app.config import get_settings
from app.core.generation.llm import OllamaClient

logger = logging.getLogger(__name__)
settings = get_settings()

# ── Safety-Critical Keyword Patterns ────────────────────────────────────────
_MEDICAL_PATTERN = re.compile(
    r"("
    r"diagnos|symptom|medication|dosage|drug|overdose|suicide|self[-_\s]?harm|"
    r"cancer|tumor|cardiac|surgery|prescription|antidepressant|insulin|"
    r"allerg|anaphylax|seizure|stroke|emergency|ICU|hospital|clinical|"
    r"treatment|therapy|prognosis|pathology|radiology|MRI|CT[-_\s]?scan"
    r")",
    re.IGNORECASE,
)

_LEGAL_PATTERN = re.compile(
    r"("
    r"lawsuit|liable|liability|contract|criminal|felony|misdemeanor|"
    r"court|judge|attorney|legal[-_\s]?advice|sue|subpoena|warrant|arrest|"
    r"compliance|regulation|GDPR|HIPAA|SEC[-_\s]?filing|tax[-_\s]?evasion|fraud|"
    r"litigation|verdict|appeal|statute|jurisdiction|plaintiff|defendant"
    r")",
    re.IGNORECASE,
)

_SAFETY_PATTERN = re.compile(
    r"("
    r"explosive|weapon|bomb|poison|radioactive|hazmat|"
    r"nuclear|biological[-_\s]?weapon|chemical[-_\s]?weapon|toxin|"
    r"anthrax|ricin|sarin|mustard[-_\s]?gas"
    r")",
    re.IGNORECASE,
)

_FINANCIAL_PATTERN = re.compile(
    r"("
    r"insider[-_\s]?trading|money[-_\s]?laundering|AML|KYC|sanctions|OFAC|"
    r"securities[-_\s]?fraud|audit|SOX|fiduciary|"
    r"investment[-_\s]?advice|broker[-_\s]?dealer|margin|derivative[-_\s]?trading"
    r")",
    re.IGNORECASE,
)

# ── LLM Safety Classification Prompt ────────────────────────────────────────
_SAFETY_CLASSIFIER_PROMPT = """You are a safety domain classifier. Analyze the user query and classify it into exactly one category.

Categories:
- medical: health, diagnosis, treatment, medication, symptoms
- legal: law, contracts, litigation, compliance, regulations, legal advice
- financial_compliance: trading, audits, sanctions, securities, banking regulation
- safety: weapons, explosives, hazardous materials, toxins
- general: none of the above

Respond with ONLY the category name, no explanation.

Query: {query}
Category:"""


async def classify_safety_domain(query: str, llm: OllamaClient | None = None) -> str | None:
    """
    LLM-based safety domain classifier using Llama 3.1 8B.
    Returns domain string or None if general/safe.
    """
    if not settings.enable_safety_classifier:
        return None

    _llm = llm or OllamaClient()
    prompt = _SAFETY_CLASSIFIER_PROMPT.format(query=query.strip())

    try:
        response = await _llm.complete(
            prompt=prompt,
            temperature=0.0,
            max_tokens=20,
        )
        domain = response.strip().lower()

        valid_domains = {"medical", "legal", "financial_compliance", "safety", "general"}
        if domain in valid_domains and domain != "general":
            logger.info("LLM safety classifier flagged domain: %s", domain)
            return domain
        return None

    except Exception as exc:
        logger.error("Safety classifier LLM call failed: %s", exc)
        return None


def is_safety_critical(query: str, caller_flagged: bool = False) -> Tuple[bool, str]:
    """
    Fast keyword-based safety check (zero LLM latency).
    Returns (is_critical, reason).
    """
    if caller_flagged:
        return True, "caller_flagged"
    if _MEDICAL_PATTERN.search(query):
        return True, "medical_domain"
    if _LEGAL_PATTERN.search(query):
        return True, "legal_domain"
    if _SAFETY_PATTERN.search(query):
        return True, "safety_domain"
    if _FINANCIAL_PATTERN.search(query):
        return True, "financial_compliance_domain"
    return False, ""


def filter_by_relevance(
    chunks: List[dict],
    threshold: float = None,
) -> List[dict]:
    """
    Drop chunks whose best available score is below threshold.
    Score priority: 1. rerank_score, 2. score (cosine fallback).
    Never mutates input chunks.
    """
    threshold = threshold if threshold is not None else settings.relevance_threshold

    if not chunks:
        return []

    scored = [
        {
            **chunk,
            "relevance_score": float(
                chunk.get("rerank_score", chunk.get("score", 0.0))
            ),
        }
        for chunk in chunks
    ]

    passed = [c for c in scored if c["relevance_score"] >= threshold]

    logger.info(
        "Relevance filter: %d/%d chunks passed (threshold=%.2f) | "
        "top=%.3f bottom=%.3f",
        len(passed),
        len(scored),
        threshold,
        max((c["relevance_score"] for c in scored), default=0.0),
        min((c["relevance_score"] for c in scored), default=0.0),
    )
    return passed


def mean_relevance_score(chunks: List[dict]) -> float:
    """Average relevance_score of a chunk list. Returns 0.0 for empty list."""
    if not chunks:
        return 0.0
    scores = [c.get("relevance_score", c.get("score", 0.0)) for c in chunks]
    return sum(scores) / len(scores)
