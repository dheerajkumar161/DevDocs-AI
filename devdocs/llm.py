"""Minimal async client for Ollama's chat API."""

import json
from collections.abc import AsyncIterator

import httpx

from .config import Settings


class LLMError(RuntimeError):
    """A problem with the language model that is safe and useful to show the user."""


class OllamaClient:
    def __init__(self, settings: Settings, transport: httpx.AsyncBaseTransport | None = None):
        self._configured = settings.llm_model
        self._http = httpx.AsyncClient(
            base_url=settings.ollama_url,
            timeout=httpx.Timeout(180, connect=5),
            transport=transport,
        )

    async def models(self) -> list[str]:
        try:
            response = await self._http.get("/api/tags", timeout=5)
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise LLMError("Cannot reach Ollama. Start it with: ollama serve") from exc
        return [
            m["name"]
            for m in response.json().get("models", [])
            if "completion" in m.get("capabilities", ["completion"])
        ]

    async def model(self) -> str:
        if self._configured:
            return self._configured
        installed = await self.models()
        if not installed:
            raise LLMError("No Ollama model installed. Try: ollama pull qwen2.5:3b")
        return installed[0]

    async def stream(self, messages: list[dict], max_tokens: int = 512) -> AsyncIterator[str]:
        model = await self.model()
        payload = {
            "model": model,
            "messages": messages,
            "stream": True,
            "options": {"temperature": 0.1, "num_ctx": 4096, "num_predict": max_tokens},
        }
        try:
            async with self._http.stream("POST", "/api/chat", json=payload) as response:
                if response.status_code == 404:
                    raise LLMError(f"Model '{model}' is missing. Run: ollama pull {model}")
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if not line:
                        continue
                    event = json.loads(line)
                    if event.get("error"):
                        raise LLMError(f"Ollama error: {event['error']}")
                    if text := event.get("message", {}).get("content"):
                        yield text
        except httpx.HTTPError as exc:
            raise LLMError(f"Ollama request failed ({type(exc).__name__})") from exc

    async def complete(self, messages: list[dict], max_tokens: int = 512) -> str:
        return "".join([part async for part in self.stream(messages, max_tokens)]).strip()

    async def close(self) -> None:
        await self._http.aclose()
