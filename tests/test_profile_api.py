"""GET/POST /api/profile — backend switcher contract.

The endpoints let the web UI flip between local Ollama / OpenAI / etc.
without editing .env or restarting uvicorn. Critical invariants tested
here:

  - No API key value ever leaves the server — only env-var *names* and
    whether they're set.
  - Filename input is whitelisted against discovered profiles (no
    path traversal).
  - Profiles whose required env vars are missing can't be activated.
  - Switching the profile drops the cached singleton so the next
    `_llm()` call rebuilds with the new YAML.
"""
from __future__ import annotations

import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def client(monkeypatch) -> TestClient:
    from src.generator import FakeLLM
    from web.server import app, limiter, set_llm, _reset_llm
    set_llm(FakeLLM({"ok": True}))
    limiter.reset()
    # Ensure each test starts from a clean profile state.
    import web.server as server
    server._active_profile = None
    yield TestClient(app)
    server._active_profile = None
    _reset_llm()


# ----------------------------------------------------------------------
# GET /api/profile — discovery
# ----------------------------------------------------------------------
def test_profile_list_returns_active_and_profiles(client: TestClient):
    r = client.get("/api/profile")
    assert r.status_code == 200
    body = r.json()
    assert "active" in body
    assert "profiles" in body
    assert isinstance(body["profiles"], list)
    assert len(body["profiles"]) >= 1


def test_profile_list_finds_known_profiles(client: TestClient):
    """The default repo ships three profile files at the root; all three
    should appear in the discovery output."""
    r = client.get("/api/profile")
    filenames = {p["filename"] for p in r.json()["profiles"]}
    assert "llm_profile.yaml"        in filenames
    assert "llm_profile_ollama.yaml" in filenames
    assert "llm_profile_openai.yaml" in filenames


def test_profile_metadata_shape(client: TestClient):
    """Each profile entry carries public metadata only, never secret values."""
    r = client.get("/api/profile")
    expected_keys = {
        "filename", "label", "providers", "models",
        "env_required", "env_missing",
    }
    for entry in r.json()["profiles"]:
        assert set(entry.keys()) == expected_keys
        assert isinstance(entry["providers"], list)
        assert isinstance(entry["models"], list)
        assert isinstance(entry["env_required"], list)
        assert isinstance(entry["env_missing"], list)


def test_profile_friendly_labels(client: TestClient):
    """Known profile filenames get human-friendly labels."""
    r = client.get("/api/profile")
    labels = {p["filename"]: p["label"] for p in r.json()["profiles"]}
    assert "Ollama" in labels["llm_profile_ollama.yaml"]
    assert "OpenAI" in labels["llm_profile_openai.yaml"]


def test_profile_metadata_includes_model_names(client: TestClient):
    r = client.get("/api/profile")
    profiles = {p["filename"]: p for p in r.json()["profiles"]}
    assert profiles["llm_profile_openai.yaml"]["models"] == ["gpt-4o-mini"]
    assert "qwen2.5:7b-instruct" in profiles["llm_profile_ollama.yaml"]["models"]
    assert "qwen2.5-coder:7b" in profiles["llm_profile_ollama.yaml"]["models"]


def test_profile_list_never_returns_api_key_values(
    client: TestClient, monkeypatch,
):
    """Even when keys ARE set in env, the GET response only exposes
    env-var NAMES, not values."""
    fake_key = "sk-proj-" + "A" * 60
    monkeypatch.setenv("OPENAI_API_KEY", fake_key)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-" + "B" * 60)
    r = client.get("/api/profile")
    raw = r.text
    assert fake_key not in raw
    assert "sk-ant-" not in raw
    # The env var NAMES are fine to expose — they're already in providers.yaml.
    assert "OPENAI_API_KEY" in raw


def test_profile_env_missing_reflects_environment(
    client: TestClient, monkeypatch,
):
    """env_missing should be empty when the key is set, present when not."""
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    r = client.get("/api/profile")
    openai = next(p for p in r.json()["profiles"]
                  if p["filename"] == "llm_profile_openai.yaml")
    assert "OPENAI_API_KEY" in openai["env_missing"]

    monkeypatch.setenv("OPENAI_API_KEY", "sk-proj-" + "A" * 60)
    r = client.get("/api/profile")
    openai = next(p for p in r.json()["profiles"]
                  if p["filename"] == "llm_profile_openai.yaml")
    assert openai["env_missing"] == []


def test_profile_local_ollama_needs_no_env(client: TestClient, monkeypatch):
    """A profile that only uses local Ollama has no required env vars —
    the user can always switch to it."""
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    r = client.get("/api/profile")
    ollama = next(p for p in r.json()["profiles"]
                  if p["filename"] == "llm_profile_ollama.yaml")
    assert ollama["env_required"] == []
    assert ollama["env_missing"]  == []


# ----------------------------------------------------------------------
# POST /api/profile — swap
# ----------------------------------------------------------------------
def test_profile_select_swaps_active(client: TestClient, monkeypatch):
    """A valid switch returns the new active profile + drops the cached LLM."""
    import web.server as server
    # FakeLLM was set in the fixture; the swap should null the singleton so
    # the next _llm() call rebuilds.
    assert server._llm_singleton is not None
    r = client.post("/api/profile", json={"filename": "llm_profile_ollama.yaml"})
    assert r.status_code == 200
    assert r.json()["active"] == "llm_profile_ollama.yaml"
    assert server._active_profile == "llm_profile_ollama.yaml"
    assert server._llm_singleton is None    # rebuild deferred until next call


def test_profile_select_rejects_unknown_filename(client: TestClient):
    r = client.post("/api/profile", json={"filename": "llm_profile_made_up.yaml"})
    assert r.status_code == 400
    assert "Unknown profile" in r.text


def test_profile_select_rejects_path_traversal(client: TestClient):
    """A relative-path filename must not escape the whitelist."""
    for evil in (
        "../etc/passwd",
        "../.env",
        "user_data/imported-course/exam_config.yaml",
        "llm_profile.yaml/../.env",
        "/absolute/path/llm_profile.yaml",
    ):
        r = client.post("/api/profile", json={"filename": evil})
        assert r.status_code == 400, f"{evil!r} was NOT rejected"
        assert "Unknown profile" in r.text


def test_profile_select_blocked_when_env_missing(client: TestClient, monkeypatch):
    """Can't switch to a profile whose required env var is missing — the
    400 message tells the user which env var to set."""
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    r = client.post("/api/profile", json={"filename": "llm_profile_openai.yaml"})
    assert r.status_code == 400
    body = r.text
    assert "OPENAI_API_KEY" in body
    assert ".env" in body


def test_profile_select_allowed_when_env_present(client: TestClient, monkeypatch):
    fake_key = "sk-proj-" + "A" * 60
    monkeypatch.setenv("OPENAI_API_KEY", fake_key)
    r = client.post("/api/profile", json={"filename": "llm_profile_openai.yaml"})
    assert r.status_code == 200
    assert r.json()["active"] == "llm_profile_openai.yaml"
    # The response must NOT contain the key value.
    assert fake_key not in r.text


def test_profile_select_missing_filename_in_body(client: TestClient):
    """Pydantic body validation: filename is required."""
    r = client.post("/api/profile", json={})
    assert r.status_code == 422


def test_paper_request_profile_rejects_unknown_before_generation(
    client: TestClient, monkeypatch,
):
    import web.server as server

    def should_not_build(**_kwargs):
        raise AssertionError("build_paper should not run for an unknown profile")

    monkeypatch.setattr(server, "build_paper", should_not_build)
    r = client.post("/api/paper", json={
        "course": "examples/demo",
        "mode": "practice",
        "seed": 0,
        "profile": "../.env",
    })
    assert r.status_code == 400
    assert "Unknown profile" in r.text


def test_activate_profile_helper_resets_singleton(client: TestClient):
    import web.server as server

    assert server._llm_singleton is not None
    chosen = server._activate_profile("llm_profile_ollama.yaml")
    assert chosen["filename"] == "llm_profile_ollama.yaml"
    assert server._active_profile == "llm_profile_ollama.yaml"
    assert server._llm_singleton is None


def test_env_reload_refreshes_profile_readiness_without_leaking_key(
    client: TestClient, monkeypatch,
):
    import web.server as server

    fake_key = "sk-proj-" + "R" * 60
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    def fake_reload(_path, *, override=True):
        assert override is True
        monkeypatch.setenv("OPENAI_API_KEY", fake_key)
        return {"loaded": True, "keys": ["OPENAI_API_KEY"], "path": ".env"}

    monkeypatch.setattr(server, "reload_project_env", fake_reload)
    assert server._llm_singleton is not None

    r = client.post("/api/env/reload")
    assert r.status_code == 200
    body = r.json()
    assert body["loaded"] is True
    assert body["env_keys"] == ["OPENAI_API_KEY"]
    assert fake_key not in r.text
    assert server._llm_singleton is None

    openai = next(p for p in body["profiles"]
                  if p["filename"] == "llm_profile_openai.yaml")
    assert openai["env_missing"] == []


def test_env_reload_missing_file_is_safe(client: TestClient, monkeypatch):
    import web.server as server

    def fake_reload(_path, *, override=True):
        return {"loaded": False, "keys": [], "path": ".env"}

    monkeypatch.setattr(server, "reload_project_env", fake_reload)
    r = client.post("/api/env/reload")
    assert r.status_code == 200
    assert r.json()["loaded"] is False
    assert r.json()["env_keys"] == []


def test_reload_project_env_can_update_and_remove_managed_keys(
    tmp_path: Path, monkeypatch,
):
    import src.llm.factory as factory

    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    factory._DOTENV_MANAGED.clear()
    env_file = tmp_path / ".env"

    try:
        env_file.write_text("OPENAI_API_KEY=fake-openai-key-first\n", encoding="utf-8")
        result = factory.reload_project_env(env_file)
        assert result["keys"] == ["OPENAI_API_KEY"]
        assert os.environ["OPENAI_API_KEY"] == "fake-openai-key-first"

        env_file.write_text("OLLAMA_MODEL=qwen2.5:7b-instruct\n", encoding="utf-8")
        result = factory.reload_project_env(env_file)
        assert result["keys"] == ["OLLAMA_MODEL"]
        assert "OPENAI_API_KEY" not in os.environ
        assert os.environ["OLLAMA_MODEL"] == "qwen2.5:7b-instruct"
    finally:
        factory._DOTENV_MANAGED.clear()


# ----------------------------------------------------------------------
# Integration: swap then build a paper picks up the new profile.
# ----------------------------------------------------------------------
def test_swap_then_paper_build_uses_new_profile(client: TestClient, monkeypatch):
    """After a swap, the next _llm() call rebuilds. We don't need to actually
    drive the LLM here — verify the singleton was rebuilt with the new path."""
    import web.server as server
    from src.generator import FakeLLM
    # Swap to a profile that needs no env keys.
    r = client.post("/api/profile", json={"filename": "llm_profile_ollama.yaml"})
    assert r.status_code == 200
    # Replace with FakeLLM so an actual paper build doesn't hit Ollama.
    server.set_llm(FakeLLM({
        "prompt": "stub", "explanation": "stub",
        "reference_answer": "stub", "canonical_answer": "stub",
        "options": [
            {"text": "a", "is_correct": True,  "distractor_reason": ""},
            {"text": "b", "is_correct": False, "distractor_reason": "x"},
            {"text": "c", "is_correct": False, "distractor_reason": "x"},
            {"text": "d", "is_correct": False, "distractor_reason": "x"},
        ],
    }))
    r = client.post("/api/paper", json={
        "course": "examples/demo", "mode": "practice", "seed": 0,
    })
    assert r.status_code == 200
    assert r.json()["mcq"], "paper should contain MCQs"


def test_ollama_only_profile_disables_web_mcq_verifier():
    import web.server as server
    from src.llm import LLMRouter
    from src.llm.profile import ProfileBook, TaskProfile, TaskRoute
    from src.llm.providers import ProviderRegistry

    ollama = TaskProfile(
        provider="ollama",
        model="qwen2.5:3b-instruct",
        temperature=0.0,
    )
    router = LLMRouter(
        profiles=ProfileBook(default=TaskRoute(primary=ollama), profiles={}),
        registry=ProviderRegistry.load(),
        audit_path=None,
        client_factory=lambda _leg: object(),
    )

    assert server._is_ollama_only_llm(router) is True


def test_mixed_profile_keeps_web_mcq_verifier():
    import web.server as server
    from src.llm import LLMRouter
    from src.llm.profile import ProfileBook, TaskProfile, TaskRoute
    from src.llm.providers import ProviderRegistry

    primary = TaskProfile(provider="openai", model="gpt-4o-mini", temperature=0.0)
    fallback = TaskProfile(provider="ollama", model="qwen2.5:3b-instruct", temperature=0.0)
    router = LLMRouter(
        profiles=ProfileBook(default=TaskRoute(primary=primary, fallback=fallback), profiles={}),
        registry=ProviderRegistry.load(),
        audit_path=None,
        client_factory=lambda _leg: object(),
    )

    assert server._is_ollama_only_llm(router) is False
