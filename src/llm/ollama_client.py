"""Back-compat shim — keeps `from src.llm import OllamaLLM` working.

In Phase C the OpenAI-compatible client was generalised. Ollama is now
just one of many providers in `providers.yaml`. This subclass pre-fills
the provider/base_url/json_mode so existing constructor calls behave
identically.

New code should prefer `LLMRouter.from_env()` so a hosted-API task can
fall back to Ollama automatically.
"""
from __future__ import annotations

import os
from typing import Any

from .openai_compatible import OpenAICompatibleLLM
from .profile import ProfileBook


class OllamaLLM(OpenAICompatibleLLM):
    def __init__(
        self,
        model: str | None = None,
        base_url: str | None = None,
        strict_schema: bool = False,
        client: Any = None,
        async_client: Any = None,
        profiles: ProfileBook | None = None,
    ) -> None:
        super().__init__(
            provider="ollama",
            model=model or os.getenv("OLLAMA_MODEL", "qwen2.5:7b-instruct"),
            base_url=base_url or os.getenv(
                "OLLAMA_BASE_URL", "http://localhost:11434/v1"
            ),
            api_key=None,
            json_mode="format_param",
            strict_schema=strict_schema,
            client=client,
            async_client=async_client,
            profiles=profiles,
        )
