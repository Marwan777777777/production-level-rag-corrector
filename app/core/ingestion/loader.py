"""
loader.py — DocumentLoader
Extracts plain text from:
  • PDF bytes (via pypdf)
  • URL (via httpx + BeautifulSoup)
  • Plain text/MD (passthrough)
Returns utf-8 string. All errors are propagated; callers handle them.
"""
import logging
from io import BytesIO
from typing import Tuple

import httpx
from bs4 import BeautifulSoup
from pypdf import PdfReader
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

from app.config import get_settings

logger = logging.getLogger(__name__)
settings = get_settings()

# Max bytes allowed — enforced before any parsing
_MAX_BYTES = settings.max_file_size_mb * 1024 * 1024


class DocumentLoader:

    # ── Public interface ──────────────────────────────────────────────────

    async def extract_text(self, raw: bytes, *, media_type: str) -> str:
        """Dispatch on media_type and return clean text."""
        self._check_size(raw)

        if "pdf" in media_type:
            return self._from_pdf(raw)
        if any(t in media_type for t in ("html", "xml")):
            return self._from_html(raw)
        # text/plain, text/markdown, application/octet-stream fallback
        return raw.decode("utf-8", errors="replace")

    @retry(
        retry=retry_if_exception_type((httpx.TimeoutException, httpx.ConnectError)),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        reraise=True,
    )
    async def from_url(self, url: str) -> Tuple[bytes, str]:
        """Fetch URL with retry. Returns (raw_bytes, content_type)."""
        headers = {
            "User-Agent": "RAGCorrector/1.0 (+https://github.com/you/rag-corrector)"
        }
        async with httpx.AsyncClient(timeout=30, follow_redirects=True) as client:
            response = await client.get(url, headers=headers)
            response.raise_for_status()
            # Read content INSIDE the context manager
            content = response.content
            content_type = (
                response.headers.get("content-type", "text/html")
                .split(";")[0]
                .strip()
            )

        self._check_size(content)
        logger.info("Fetched URL %s — %d bytes, type=%s", url, len(content), content_type)
        return content, content_type

    # ── Private helpers ───────────────────────────────────────────────────

    def _check_size(self, raw: bytes) -> None:
        """Raise early if content exceeds configured size limit."""
        if len(raw) > _MAX_BYTES:
            raise ValueError(
                f"Content size {len(raw) / 1024 / 1024:.1f}MB "
                f"exceeds limit of {settings.max_file_size_mb}MB"
            )

    def _from_pdf(self, raw: bytes) -> str:
        reader = PdfReader(BytesIO(raw))
        pages = []
        empty_pages = 0

        for i, page in enumerate(reader.pages):
            text = page.extract_text() or ""
            if text.strip():
                pages.append(f"[Page {i + 1}]\n{text}")
            else:
                empty_pages += 1

        if empty_pages == len(reader.pages):
            logger.warning(
                "PDF has %d pages but all are empty — "
                "this may be a scanned/image PDF. "
                "Text extraction will be empty.",
                len(reader.pages),
            )
        elif empty_pages > 0:
            logger.warning(
                "%d/%d PDF pages had no extractable text (possibly scanned)",
                empty_pages,
                len(reader.pages),
            )

        result = "\n\n".join(pages)
        logger.debug(
            "PDF extracted %d/%d pages, %d chars",
            len(pages),
            len(reader.pages),
            len(result),
        )
        return result

    def _from_html(self, raw: bytes) -> str:
        soup = BeautifulSoup(raw, "lxml")

        # Remove boilerplate
        for tag in soup(["script", "style", "nav", "footer", "header", "aside", "form"]):
            tag.decompose()

        # Prefer semantic content containers
        body = soup.find("article") or soup.find("main") or soup.body or soup
        text = body.get_text(separator="\n", strip=True)

        # Collapse runs of blank lines
        lines = [ln for ln in text.splitlines() if ln.strip()]
        return "\n".join(lines)
