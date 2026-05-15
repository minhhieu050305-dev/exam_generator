"""AI_PROVIDER / AI_MODEL env-var shorthand.

When both env vars are set and LLM_PROFILE_PATH is not, the router uses
a synthetic ProfileBook routing every task to the configured provider/model.
The /api/profile endpoint surfaces this as a synthetic 'Environment' entry
in the dropdown.
"""
from __future__ import annotations

import os
from contextlib import contextmanager

import pytest
from fastapi.testclient import TestClient

from src.generator import FakeLLM
from src.llm import env_shorthand_active, env_shorthand_spec, make_router
from src.llm import factory as factory_mod
from src.llm import ENV_PROFILE_SENTINEL
from web.server import app, limiter, set_llm


@contextmanager
def _clean_env(**overrides):
    """Snapshot + replace env vars for the duration of the test."""
    keys = list(overrides) + [
        "LLM_PROFILE_PATH", "LLM_BACKEND",
        "AI_PROVIDER", "AI_MODEL", "AI_TEMPERATURE",
    ]
    saved = {k: os.environ.get(k) for k in keys}
    try:
        for k in keys:
            os.environ.pop(k, None)
        for k, v in overrides.items():
            os.environ[k] = v
        # Prevent factory.load_project_env from re-reading .env during the
        # test and restoring whatever the developer's local LLM_PROFILE_PATH
        # happens to be.
        prev_loaded = factory_mod._DOTENV_LOADED
        factory_mod._DOTENV_LOADED = True
        try:
            yield
        finally:
            factory_mod._DOTENV_LOADED = prev_loaded
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


# ---------------------------------------------------------------------------
# env_shorthand_active / env_shorthand_spec
# ---------------------------------------------------------------------------
def test_shorthand_inactive_when_no_env():
    with _clean_env():
        assert not env_shorthand_active()
        assert env_shorthand_spec() is None


def test_shorthand_active_when_both_set():
    with _clean_env(AI_PROVIDER="gemini", AI_MODEL="gemini-1.5-flash"):
        assert env_shorthand_active() is True
        spec = env_shorthand_spec()
        assert spec == {"provider": "gemini", "model": "gemini-1.5-flash", "temperature": 0.3}


def test_shorthand_inactive_when_only_provider():
    with _clean_env(AI_PROVIDER="gemini"):
        assert not env_shorthand_active()


def test_shorthand_overridden_by_LLM_PROFILE_PATH():
    with _clean_env(
        AI_PROVIDER="gemini",
        AI_MODEL="gemini-1.5-flash",
        LLM_PROFILE_PATH="llm_profile_openai.yaml",
    ):
        assert env_shorthand_active() is False


def test_temperature_override():
    with _clean_env(
        AI_PROVIDER="anthropic", AI_MODEL="claude-haiku-4-5", AI_TEMPERATURE="0.5",
    ):
        assert env_shorthand_spec()["temperature"] == 0.5


# ---------------------------------------------------------------------------
# make_router with env shorthand
# ---------------------------------------------------------------------------
def test_make_router_uses_shorthand():
    with _clean_env(
        AI_PROVIDER="gemini",
        AI_MODEL="gemini-1.5-flash",
        AI_TEMPERATURE="0.42",
        GEMINI_API_KEY="fake-key-for-test",
    ):
        router = make_router()
        route = router.profiles.resolve(None)
        assert route.primary.provider == "gemini"
        assert route.primary.model == "gemini-1.5-flash"
        assert route.primary.temperature == 0.42

        # Per-task lookups fall back to the synthetic default since no
        # per-task overrides exist in env shorthand.
        for task in ("mcq_rephrase", "short_synthesise", "verify_mcq"):
            assert router.profiles.resolve(task).primary.model == "gemini-1.5-flash"


# ---------------------------------------------------------------------------
# /api/profile surfaces the env shorthand
# ---------------------------------------------------------------------------
@pytest.fixture
def client() -> TestClient:
    set_llm(FakeLLM({"ok": True}))
    limiter.reset()
    return TestClient(app)


def test_profile_listing_includes_env_entry(client: TestClient):
    with _clean_env(
        AI_PROVIDER="gemini",
        AI_MODEL="gemini-1.5-flash",
        GEMINI_API_KEY="fake-key-for-test",
    ):
        r = client.get("/api/profile")
    assert r.status_code == 200
    data = r.json()
    filenames = [p["filename"] for p in data["profiles"]]
    assert ENV_PROFILE_SENTINEL in filenames
    env_entry = next(p for p in data["profiles"] if p["filename"] == ENV_PROFILE_SENTINEL)
    assert "gemini" in env_entry["label"].lower()
    assert "gemini-1.5-flash" in env_entry["models"]


def test_profile_listing_omits_env_entry_when_unset(client: TestClient):
    with _clean_env():  # no AI_PROVIDER / AI_MODEL
        r = client.get("/api/profile")
    assert r.status_code == 200
    filenames = [p["filename"] for p in r.json()["profiles"]]
    assert ENV_PROFILE_SENTINEL not in filenames
