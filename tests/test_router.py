"""LLMRouter — primary→fallback + audit log behaviour.

No network: tests inject a `client_factory` that hands the router a
`FakeLLM_AlwaysRaise` (or its working sibling) per leg. Audit-log writes
land in tmp_path so the suite stays self-contained.
"""
from __future__ import annotations

import asyncio
import re
from pathlib import Path

import pytest

from src.llm import LLMRouter
from src.llm.profile import ProfileBook, TaskProfile, TaskRoute
from src.llm.providers import ProviderRegistry


# ---- Fakes -----------------------------------------------------------------
class FakeLLM_AlwaysRaise:
    """Like FakeLLM but its complete_json variants always raise.

    Used to drive the router's primary→fallback path under test.
    """

    class _SimulatedAPIError(RuntimeError):
        pass

    def __init__(self, status: int = 429, message: str = "rate_limited") -> None:
        self.status = status
        self.message = message
        self.calls: list[dict] = []

    def _raise(self, **kw):
        self.calls.append(kw)
        raise self._SimulatedAPIError(f"{self.status} {self.message}")

    def complete_json(self, **kw):
        self._raise(**kw)

    async def complete_json_async(self, **kw):
        self._raise(**kw)

    def complete_json_stream(self, **kw):
        self._raise(**kw)


class FakeLLM_Returns:
    """Records args; returns a fixed dict."""

    def __init__(self, response: dict | None = None) -> None:
        self.response = response or {"ok": True}
        self.calls: list[dict] = []

    def complete_json(self, **kw):
        self.calls.append(kw)
        return self.response

    async def complete_json_async(self, **kw):
        self.calls.append(kw)
        return self.response


# ---- Fixtures --------------------------------------------------------------
@pytest.fixture
def route_book():
    """Profile book where every task routes primary=groq, fallback=ollama."""
    primary = TaskProfile(model="llama-3.1-70b-versatile",
                          temperature=0.5, provider="groq")
    fallback = TaskProfile(model="qwen2.5:7b-instruct",
                           temperature=0.5, provider="ollama")
    return ProfileBook(
        default=TaskRoute(primary=primary, fallback=fallback),
        profiles={
            "mcq_rephrase": TaskRoute(primary=primary, fallback=fallback),
        },
    )


@pytest.fixture
def registry():
    return ProviderRegistry.load()


# ---- Tests -----------------------------------------------------------------
def test_primary_success_does_not_invoke_fallback(route_book, registry, tmp_path):
    primary = FakeLLM_Returns({"prompt": "p"})
    fallback = FakeLLM_AlwaysRaise()

    def factory(leg):
        return primary if leg.provider == "groq" else fallback

    router = LLMRouter(
        profiles=route_book, registry=registry,
        audit_path=tmp_path / "audit.log",
        client_factory=factory,
    )
    resp = router.complete_json(system="s", user="u", task="mcq_rephrase")
    assert resp == {"prompt": "p"}
    assert len(primary.calls) == 1
    assert len(fallback.calls) == 0


def test_router_ignores_caller_model_hint(route_book, registry, tmp_path):
    """Generator cache code passes model=router.resolve(task)[0].
    Router should still own the route model and avoid duplicate kwargs."""
    primary = FakeLLM_Returns({"prompt": "p"})
    router = LLMRouter(
        profiles=route_book,
        registry=registry,
        audit_path=tmp_path / "audit.log",
        client_factory=lambda leg: primary,
    )

    out = router.complete_json(
        system="s",
        user="u",
        task="mcq_rephrase",
        model="caller-cache-hint",
    )

    assert out == {"prompt": "p"}
    assert primary.calls[0]["model"] == "llama-3.1-70b-versatile"


def test_primary_failure_falls_over_to_fallback(route_book, registry, tmp_path):
    primary = FakeLLM_AlwaysRaise(status=429, message="rate_limited")
    fallback = FakeLLM_Returns({"prompt": "from-fallback"})

    def factory(leg):
        return primary if leg.provider == "groq" else fallback

    audit_path = tmp_path / "audit.log"
    router = LLMRouter(
        profiles=route_book, registry=registry,
        audit_path=audit_path, client_factory=factory,
    )
    resp = router.complete_json(system="s", user="u", task="mcq_rephrase")
    assert resp == {"prompt": "from-fallback"}
    assert len(primary.calls) == 1
    assert len(fallback.calls) == 1

    log = audit_path.read_text(encoding="utf-8")
    # Audit log captures both legs: failure on primary, success on fallback.
    assert "primary=groq:llama-3.1-70b-versatile  status=fail" in log
    assert "rate_limited" in log
    assert "-> fallback=ollama:qwen2.5:7b-instruct" in log
    assert "primary=ollama:qwen2.5:7b-instruct  status=ok" in log
    assert "(fallback)" in log


def test_fallback_also_fails_raises_to_caller(route_book, registry, tmp_path):
    primary = FakeLLM_AlwaysRaise(status=429)
    fallback = FakeLLM_AlwaysRaise(status=500)

    def factory(leg):
        return primary if leg.provider == "groq" else fallback

    router = LLMRouter(
        profiles=route_book, registry=registry,
        audit_path=tmp_path / "audit.log",
        client_factory=factory,
    )
    with pytest.raises(FakeLLM_AlwaysRaise._SimulatedAPIError):
        router.complete_json(system="s", user="u", task="mcq_rephrase")


def test_no_fallback_means_no_retry(registry, tmp_path):
    primary = FakeLLM_AlwaysRaise()
    book = ProfileBook(
        default=TaskRoute(primary=TaskProfile(model="m", temperature=0.0,
                                              provider="groq"),
                          fallback=None),
        profiles={},
    )
    router = LLMRouter(
        profiles=book, registry=registry,
        audit_path=tmp_path / "audit.log",
        client_factory=lambda leg: primary,
    )
    with pytest.raises(FakeLLM_AlwaysRaise._SimulatedAPIError):
        router.complete_json(system="s", user="u", task="anything")
    assert len(primary.calls) == 1


def test_audit_log_redacts_api_keys_in_error_messages(route_book, registry, tmp_path):
    """A 401 from a hosted API often echoes the bad key — must NOT be logged."""

    class FakeLLM_LeakyError(FakeLLM_AlwaysRaise):
        def _raise(self, **kw):
            self.calls.append(kw)
            leaked_key = "sk-ant-" + "AAAA1111BBBB2222CCCC3333DDDD4444"
            raise RuntimeError(
                f"401 Authorization: Bearer {leaked_key}"
            )

    audit_path = tmp_path / "audit.log"
    fallback = FakeLLM_Returns({"prompt": "ok"})
    router = LLMRouter(
        profiles=route_book, registry=registry,
        audit_path=audit_path,
        client_factory=lambda leg: (
            FakeLLM_LeakyError() if leg.provider == "groq" else fallback
        ),
    )
    router.complete_json(system="s", user="u", task="mcq_rephrase")

    log = audit_path.read_text(encoding="utf-8")
    assert "sk-ant-" + "AAAA1111BBBB2222CCCC3333DDDD4444" not in log
    assert "***REDACTED***" in log


def test_async_fallback_path(route_book, registry, tmp_path):
    primary = FakeLLM_AlwaysRaise(status=503)
    fallback = FakeLLM_Returns({"async": "ok"})

    def factory(leg):
        return primary if leg.provider == "groq" else fallback

    router = LLMRouter(
        profiles=route_book, registry=registry,
        audit_path=tmp_path / "audit.log",
        client_factory=factory,
    )
    resp = asyncio.run(router.complete_json_async(
        system="s", user="u", task="mcq_rephrase",
    ))
    assert resp == {"async": "ok"}


def test_resolve_returns_primary_tuple(route_book, registry, tmp_path):
    router = LLMRouter(
        profiles=route_book, registry=registry,
        audit_path=tmp_path / "audit.log",
        client_factory=lambda leg: FakeLLM_Returns(),
    )
    model, temp = router.resolve("mcq_rephrase")
    assert model == "llama-3.1-70b-versatile"
    assert temp == 0.5


def test_router_enables_strict_schema_for_ollama_provider(registry):
    book = ProfileBook(
        default=TaskRoute(primary=TaskProfile(
            model="qwen2.5:3b-instruct",
            temperature=0.0,
            provider="ollama",
        )),
        profiles={},
    )
    router = LLMRouter(profiles=book, registry=registry, audit_path=None)

    client = router._build_client(book.default.primary)

    assert client.provider == "ollama"
    assert client.strict_schema is True
