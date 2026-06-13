"""
LLM Client — Multi-provider support (Claude / DeepSeek / OpenAI-compatible).

Handles:
  - Non-streaming answer generation
  - Streaming token-by-token generation (SSE)
  - Auto-detects provider type from config
"""

from dataclasses import dataclass
from typing import AsyncIterator, List, Optional

from app.core.config import get_settings
from app.core.exceptions import LLMError
from app.core.logging import get_logger
from app.services.reranker.bge_reranker import ChunkResult
from app.services.llm.prompts import (
    build_direct_prompt,
    build_rag_prompt,
    build_system_prompt,
)

logger = get_logger(__name__)


@dataclass
class GenerationResult:
    """Result of LLM text generation."""
    text: str
    prompt_tokens: int
    completion_tokens: int
    model: str
    finish_reason: str


class LLMClient:
    """Multi-provider LLM client — supports Claude and OpenAI-compatible APIs.

    For Claude: uses the Anthropic SDK.
    For DeepSeek/OpenAI-compatible: uses httpx to call the chat/completions endpoint.
    """

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        base_url: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ):
        settings = get_settings()
        llm_config = settings.llm

        self.provider = llm_config.provider
        self.api_key = api_key or llm_config.api_key
        self.model = model or llm_config.model
        self.base_url = (base_url or llm_config.base_url).rstrip("/")
        self.max_tokens = max_tokens if max_tokens is not None else llm_config.max_tokens
        self.temperature = temperature if temperature is not None else llm_config.temperature
        self._client = None

    def _is_openai_compatible(self) -> bool:
        """Check if the current provider uses OpenAI-compatible API."""
        return self.provider in ("deepseek", "openai", "openai_compatible")

    # ── Anthropic client ──────────────────────────────────────

    def _get_anthropic_client(self):
        """Lazy-init the Anthropic async client."""
        if self._client is None:
            from anthropic import AsyncAnthropic
            if not self.api_key:
                raise LLMError("LLM API key not configured. Set LLM_API_KEY in .env")
            self._client = AsyncAnthropic(api_key=self.api_key)
        return self._client

    # ── OpenAI-compatible (DeepSeek) async HTTP ───────────────

    async def _openai_chat(self, messages: list[dict]) -> dict:
        """Call OpenAI-compatible chat/completions (non-streaming)."""
        import httpx

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model,
            "messages": messages,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "stream": False,
        }

        url = f"{self.base_url}/chat/completions"
        logger.debug("LLM API call", provider=self.provider, model=self.model, url=url)

        try:
            async with httpx.AsyncClient(timeout=120.0) as client:
                resp = await client.post(url, json=payload, headers=headers)
                if resp.status_code != 200:
                    raise LLMError(f"API error {resp.status_code}: {resp.text[:500]}")
                data = resp.json()
                choice = data.get("choices", [{}])[0]
                return {
                    "text": choice.get("message", {}).get("content", ""),
                    "prompt_tokens": data.get("usage", {}).get("prompt_tokens", 0),
                    "completion_tokens": data.get("usage", {}).get("completion_tokens", 0),
                    "model": data.get("model", self.model),
                    "finish_reason": choice.get("finish_reason", "stop"),
                }
        except httpx.HTTPError as e:
            logger.error(f"{self.provider} API HTTP error", error=str(e))
            raise LLMError(f"LLM API call failed: {e}") from e

    async def _openai_chat_stream(self, messages: list[dict]) -> AsyncIterator[str]:
        """Call OpenAI-compatible chat/completions (streaming). Yields tokens."""
        import json as _json
        import httpx

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model,
            "messages": messages,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "stream": True,
        }

        url = f"{self.base_url}/chat/completions"
        logger.debug("LLM stream API call", provider=self.provider, model=self.model)

        try:
            async with httpx.AsyncClient(timeout=120.0) as client:
                async with client.stream("POST", url, json=payload, headers=headers) as resp:
                    if resp.status_code != 200:
                        body = await resp.aread()
                        raise LLMError(f"API error {resp.status_code}: {body.decode()[:500]}")
                    async for line in resp.aiter_lines():
                        if line.startswith("data: "):
                            data = line[6:].strip()
                            if data == "[DONE]":
                                break
                            try:
                                chunk = _json.loads(data)
                                delta = chunk.get("choices", [{}])[0].get("delta", {})
                                content = delta.get("content", "")
                                if content:
                                    yield content
                            except _json.JSONDecodeError:
                                continue
        except httpx.HTTPError as e:
            logger.error(f"{self.provider} API stream error", error=str(e))
            raise LLMError(f"LLM streaming failed: {e}") from e

    def _build_openai_messages(self, system_text: str, user_prompt: str) -> list[dict]:
        """Build messages list for OpenAI-compatible API."""
        return [
            {"role": "system", "content": system_text},
            {"role": "user", "content": user_prompt},
        ]

    # ── RAG Generation ────────────────────────────────────────

    async def generate_rag_answer(
        self,
        question: str,
        chunks: List[ChunkResult],
        system_prompt: str | None = None,
    ) -> GenerationResult:
        """Generate an answer using RAG context chunks."""
        system_text = system_prompt or build_system_prompt()
        user_prompt = build_rag_prompt(question, chunks, system_text)

        if self._is_openai_compatible():
            messages = self._build_openai_messages(system_text, user_prompt)
            result = await self._openai_chat(messages)
            return GenerationResult(
                text=result["text"],
                prompt_tokens=result["prompt_tokens"],
                completion_tokens=result["completion_tokens"],
                model=result["model"],
                finish_reason=result["finish_reason"],
            )
        else:
            client = self._get_anthropic_client()
            try:
                response = await client.messages.create(
                    model=self.model,
                    max_tokens=self.max_tokens,
                    temperature=self.temperature,
                    system=system_text,
                    messages=[{"role": "user", "content": user_prompt}],
                )
                return GenerationResult(
                    text=response.content[0].text if response.content else "",
                    prompt_tokens=response.usage.input_tokens if response.usage else 0,
                    completion_tokens=response.usage.output_tokens if response.usage else 0,
                    model=response.model,
                    finish_reason=response.stop_reason or "unknown",
                )
            except Exception as e:
                logger.error("Claude API call failed (RAG)", error=str(e))
                raise LLMError(f"LLM generation failed: {e}") from e

    async def generate_direct_answer(
        self,
        question: str,
        system_prompt: str | None = None,
    ) -> GenerationResult:
        """Generate a direct answer (no RAG context)."""
        system_text = system_prompt or build_system_prompt()
        user_prompt = build_direct_prompt(question, system_text)

        if self._is_openai_compatible():
            messages = self._build_openai_messages(system_text, user_prompt)
            result = await self._openai_chat(messages)
            return GenerationResult(
                text=result["text"],
                prompt_tokens=result["prompt_tokens"],
                completion_tokens=result["completion_tokens"],
                model=result["model"],
                finish_reason=result["finish_reason"],
            )
        else:
            client = self._get_anthropic_client()
            try:
                response = await client.messages.create(
                    model=self.model,
                    max_tokens=self.max_tokens,
                    temperature=self.temperature,
                    system=system_text,
                    messages=[{"role": "user", "content": user_prompt}],
                )
                return GenerationResult(
                    text=response.content[0].text if response.content else "",
                    prompt_tokens=response.usage.input_tokens if response.usage else 0,
                    completion_tokens=response.usage.output_tokens if response.usage else 0,
                    model=response.model,
                    finish_reason=response.stop_reason or "unknown",
                )
            except Exception as e:
                logger.error("Claude API call failed (direct)", error=str(e))
                raise LLMError(f"LLM generation failed: {e}") from e

    # ── Streaming ─────────────────────────────────────────────

    async def generate_rag_answer_stream(
        self,
        question: str,
        chunks: List[ChunkResult],
        system_prompt: str | None = None,
    ) -> AsyncIterator[str]:
        """Stream RAG answer tokens."""
        system_text = system_prompt or build_system_prompt()
        user_prompt = build_rag_prompt(question, chunks, system_text)

        if self._is_openai_compatible():
            messages = self._build_openai_messages(system_text, user_prompt)
            async for token in self._openai_chat_stream(messages):
                yield token
        else:
            client = self._get_anthropic_client()
            try:
                async with client.messages.stream(
                    model=self.model,
                    max_tokens=self.max_tokens,
                    temperature=self.temperature,
                    system=system_text,
                    messages=[{"role": "user", "content": user_prompt}],
                ) as stream:
                    async for text in stream.text_stream:
                        yield text
            except Exception as e:
                logger.error("Claude streaming call failed (RAG)", error=str(e))
                raise LLMError(f"LLM streaming failed: {e}") from e

    async def generate_direct_answer_stream(
        self,
        question: str,
        system_prompt: str | None = None,
    ) -> AsyncIterator[str]:
        """Stream direct answer tokens."""
        system_text = system_prompt or build_system_prompt()
        user_prompt = build_direct_prompt(question, system_text)

        if self._is_openai_compatible():
            messages = self._build_openai_messages(system_text, user_prompt)
            async for token in self._openai_chat_stream(messages):
                yield token
        else:
            client = self._get_anthropic_client()
            try:
                async with client.messages.stream(
                    model=self.model,
                    max_tokens=self.max_tokens,
                    temperature=self.temperature,
                    system=system_text,
                    messages=[{"role": "user", "content": user_prompt}],
                ) as stream:
                    async for text in stream.text_stream:
                        yield text
            except Exception as e:
                logger.error("Claude streaming call failed (direct)", error=str(e))
                raise LLMError(f"LLM streaming failed: {e}") from e


# --- Module-level convenience ---

_global_llm: Optional[LLMClient] = None


def get_llm_client() -> LLMClient:
    """Get or create the global LLM client instance."""
    global _global_llm
    if _global_llm is None:
        _global_llm = LLMClient()
    return _global_llm
