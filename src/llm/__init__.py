"""LLM backend clients + a factory that picks one based on `LLM_BACKEND`.

Public surface:
    LLMClient        Protocol every backend implements
    AnthropicLLM     remote Claude API
    OllamaLLM        local model via Ollama's OpenAI-compatible endpoint
    FakeLLM          test / demo client
    make_llm()       factory keyed on env var

Models default to the brief-recommended ones; per-task overrides land in
Phase B slice 2 via a profile YAML.
"""
from __future__ import annotations

import json
import re
from typing import Protocol

# --- Models hard-coded for now; per-task profiles arrive in slice 2 ----------
MODEL_VARIATION = "claude-haiku-4-5"
MODEL_CODE = "claude-sonnet-4-6"


class LLMClient(Protocol):
    """Anything that can return parsed JSON from a (system, user) prompt.

    Backends may accept additional keyword arguments (temperature,
    response_schema, etc.); the Protocol only nails down the required
    `system`, `user`, `model`.
    """

    def complete_json(self, *, system: str, user: str, model: str) -> dict: ...


def _parse_json_response(text: str) -> dict:
    """Strip an optional ```json fence and parse. Used by every backend."""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```\s*$", "", cleaned)
    return json.loads(cleaned)


# Imported here so `from src.llm import OllamaLLM` works without users
# knowing the submodule names.
from .openai_compatible import OpenAICompatibleLLM  # noqa: E402
from .anthropic_client import AnthropicLLM  # noqa: E402
from .fake_client import FakeLLM  # noqa: E402
from .ollama_client import OllamaLLM  # noqa: E402
from .providers import ProviderRegistry, ProviderSpec  # noqa: E402
from .router import LLMRouter  # noqa: E402
from .factory import (  # noqa: E402
    make_llm,
    make_router,
    reload_project_env,
    env_shorthand_active,
    env_shorthand_spec,
    ENV_PROFILE_SENTINEL,
)


def warm_up(llm: LLMClient) -> bool:
    """Best-effort first-request to load the local model into memory.

    Ollama unloads idle models — without a warm-up, the first real call
    after a few minutes' inactivity pays a 10-30s model-load cost. A tiny
    ping at app start hides that latency from the user.

    Returns True on success, False on any failure. Errors are silenced
    because warm-up is a UX optimisation, not a correctness one.
    """
    try:
        llm.complete_json(
            system='Reply with the JSON object {"ok": true}.',
            user="ping",
            task=None,
            temperature=0,
            max_retries=0,
        )
        return True
    except Exception:
        return False


__all__ = [
    "LLMClient",
    "OpenAICompatibleLLM",
    "AnthropicLLM",
    "OllamaLLM",
    "FakeLLM",
    "ProviderRegistry",
    "ProviderSpec",
    "LLMRouter",
    "make_llm",
    "make_router",
    "reload_project_env",
    "env_shorthand_active",
    "env_shorthand_spec",
    "ENV_PROFILE_SENTINEL",
    "warm_up",
    "MODEL_VARIATION",
    "MODEL_CODE",
]
