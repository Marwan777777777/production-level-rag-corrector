import asyncio
import logging
import os
from typing import AsyncGenerator

from dotenv import load_dotenv
from groq import AsyncGroq
from tenacity import AsyncRetrying, stop_after_attempt, wait_exponential

load_dotenv()

logger = logging.getLogger(__name__)


class GroqClient:
    def __init__(self, model: str | None = None):
        self.api_key = os.getenv("GROQ_API_KEY")
        if not self.api_key:
            raise ValueError("❌ GROQ_API_KEY not found in .env file")

        self.client = AsyncGroq(api_key=self.api_key)
        self.model = model or "llama-3.1-8b-instant"

    async def stream(
        self,
        prompt: str,
        system: str = "",
        temperature: float = 0.1,
        max_tokens: int = 1024,
    ) -> AsyncGenerator[str, None]:
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        try:
            stream = await self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                stream=True,
            )

            async for chunk in stream:
                if chunk.choices and chunk.choices[0].delta.content:
                    yield chunk.choices[0].delta.content

        except Exception as exc:
            logger.error("Groq stream failed: %s", exc)
            raise

    async def complete(
        self,
        prompt: str,
        system: str = "",
        temperature: float = 0.1,
        max_tokens: int = 512,
    ) -> str:
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        async for attempt in AsyncRetrying(
            stop=stop_after_attempt(3),
            wait=wait_exponential(min=1, max=8),
            reraise=True,
        ):
            with attempt:
                response = await self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    stream=False,
                )
                return response.choices[0].message.content.strip()

    async def logprob_binary(self, prompt: str) -> float:
        """Simple fallback since Groq doesn't support logprobs"""
        try:
            response = await self.complete(prompt=prompt, temperature=0.0, max_tokens=10)
            first_token = response.strip().lower()
            if first_token.startswith("true"):
                return 0.85
            if first_token.startswith("false"):
                return 0.15
            return 0.5
        except Exception as exc:
            logger.warning("logprob_binary failed: %s", exc)
            return 0.5


# ================== COMPATIBILITY ALIAS ==================
# This allows the rest of your code (hyde.py, pipeline, etc.) to keep working
OllamaClient = GroqClient