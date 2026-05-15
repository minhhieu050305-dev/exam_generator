"""Provider-registry invariants."""
from __future__ import annotations

import pytest

from src.llm import ProviderRegistry, ProviderSpec


def test_registry_loads_seven_or_more_providers():
    reg = ProviderRegistry.load()
    # Adding an 8th must be a one-line YAML diff — this asserts the floor.
    assert len(reg) >= 7, f"registry only has {len(reg)} providers"


def test_well_known_providers_present():
    reg = ProviderRegistry.load()
    required = {"anthropic", "openai", "openrouter", "groq", "ollama"}
    assert required.issubset(set(reg.names())), (
        f"missing required providers: {required - set(reg.names())}"
    )


def test_every_provider_has_a_base_url():
    reg = ProviderRegistry.load()
    for spec in reg:
        assert spec.base_url.startswith("http"), f"{spec.name}: bad base_url"


def test_every_provider_picks_a_known_json_mode():
    reg = ProviderRegistry.load()
    valid = {"native", "format_param", "prompt_only"}
    for spec in reg:
        assert spec.json_mode in valid, (
            f"{spec.name}: bad json_mode {spec.json_mode!r}"
        )


def test_local_providers_have_no_auth_env():
    reg = ProviderRegistry.load()
    assert reg.get("ollama").auth_env is None
    assert reg.get("lmstudio").auth_env is None


def test_hosted_providers_declare_auth_env():
    reg = ProviderRegistry.load()
    for name in ("anthropic", "openai", "groq", "openrouter"):
        spec = reg.get(name)
        assert spec.auth_env, f"{name}: hosted provider must declare auth_env"


def test_openrouter_extra_headers():
    """OpenRouter requires HTTP-Referer / X-Title attribution headers."""
    spec = ProviderRegistry.load().get("openrouter")
    assert "HTTP-Referer" in spec.extra_headers
    assert "X-Title" in spec.extra_headers


def test_unknown_provider_raises_with_helpful_message():
    reg = ProviderRegistry.load()
    with pytest.raises(KeyError, match="unknown provider 'bogus'"):
        reg.get("bogus")


def test_unknown_json_mode_is_rejected(tmp_path):
    bad = tmp_path / "providers.yaml"
    bad.write_text(
        "providers:\n"
        "  badmode:\n"
        "    base_url: https://example.com/v1\n"
        "    auth_env: X\n"
        "    json_mode: invented\n"
    )
    with pytest.raises(ValueError, match="unknown json_mode"):
        ProviderRegistry.load(bad)
