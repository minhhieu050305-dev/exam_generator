"""Profile-resolution behaviour for both LLM backends."""
from __future__ import annotations

from pathlib import Path

import pytest

from src.llm import OllamaLLM
from src.llm.anthropic_client import AnthropicLLM
from src.llm.profile import ProfileBook, TaskProfile

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_profilebook_falls_back_to_defaults_for_unknown_task():
    book = ProfileBook(
        default=TaskProfile(model="m-default", temperature=0.3),
        profiles={"mcq_rephrase": TaskProfile(model="m-mcq", temperature=0.5)},
    )
    assert book.resolve("mcq_rephrase").model == "m-mcq"
    assert book.resolve("unknown_task").model == "m-default"
    assert book.resolve(None).model == "m-default"


def test_repo_profile_yaml_loads_and_has_recommended_tasks():
    book = ProfileBook.load(PROJECT_ROOT / "llm_profile.yaml")
    # Sanity: every task the generator passes is profiled OR falls back.
    expected = {
        "mcq_rephrase", "mcq_synthesise",
        "short_rephrase", "short_synthesise",
        "programming_bug", "short_grade", "programming_grade", "rubric_build",
    }
    for task in expected:
        p = book.resolve(task)
        assert p.model  # always resolvable
        assert 0 <= p.temperature <= 2


def test_repo_profile_assigns_coder_model_for_programming_bug():
    book = ProfileBook.load(PROJECT_ROOT / "llm_profile.yaml")
    p = book.resolve("programming_bug")
    assert "coder" in p.model, f"expected coder model for programming_bug, got {p.model}"


def test_repo_profile_uses_zero_temperature_for_grading():
    book = ProfileBook.load(PROJECT_ROOT / "llm_profile.yaml")
    assert book.resolve("short_grade").temperature == 0.0
    assert book.resolve("programming_grade").temperature == 0.0


def test_ollama_resolve_uses_profile():
    book = ProfileBook(
        default=TaskProfile(model="default", temperature=0.3),
        profiles={"mcq_rephrase": TaskProfile(model="mcq-special", temperature=0.5)},
    )
    from unittest.mock import MagicMock
    llm = OllamaLLM(client=MagicMock(), profiles=book)
    assert llm.resolve("mcq_rephrase") == ("mcq-special", 0.5)
    assert llm.resolve("nothing") == ("default", 0.3)


def test_anthropic_resolve_routes_code_tasks_to_sonnet():
    # resolve() reads no instance state — bypass __init__ to avoid the
    # lazy `from anthropic import Anthropic` in environments without the SDK.
    llm = AnthropicLLM.__new__(AnthropicLLM)
    code_model, _ = llm.resolve("programming_bug")
    other_model, _ = llm.resolve("mcq_rephrase")
    assert "sonnet" in code_model.lower()
    assert "haiku" in other_model.lower()
