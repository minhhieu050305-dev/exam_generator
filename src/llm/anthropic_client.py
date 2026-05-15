"""Back-compat shim — keeps `from src.llm import AnthropicLLM` working.

In Phase C the OpenAI-compatible client was generalised. Anthropic is
reached via its OpenAI-compat endpoint (https://api.anthropic.com/v1).
This subclass pre-fills provider/base_url so existing constructor calls
behave identically.

`resolve(task)` keeps the Phase B behaviour: code-flavoured tasks route
to Sonnet, everything else to Haiku, both at temperature 0. The router
reads its own routing decisions from `llm_profile.yaml`, so this method
is only consulted when AnthropicLLM is used directly (e.g. in tests).
"""
from __future__ import annotations

import os
from typing import Any

from . import MODEL_CODE, MODEL_VARIATION
from .openai_compatible import OpenAICompatibleLLM
from .profile import ProfileBook


class AnthropicLLM(OpenAICompatibleLLM):
    def __init__(
        self,
        api_key: str | None = None,
        max_tokens: int = 2048,
        client: Any = None,
        async_client: Any = None,
        profiles: ProfileBook | None = None,
    ) -> None:
        super().__init__(
            provider="anthropic",
            model=MODEL_VARIATION,
            base_url=os.getenv(
                "ANTHROPIC_BASE_URL", "https://api.anthropic.com/v1"
            ),
            api_key=api_key or os.getenv("ANTHROPIC_API_KEY"),
            json_mode="native",
            client=client,
            async_client=async_client,
            profiles=profiles,
            max_tokens=max_tokens,
        )

    def resolve(self, task: str | None) -> tuple[str, float]:
        if task and ("programming" in task or "code" in task):
            return MODEL_CODE, 0.0
        return MODEL_VARIATION, 0.0
