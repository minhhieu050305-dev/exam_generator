"""LLM construction helpers.

Two flavours:

  * `make_llm(backend=...)` returns a single client (legacy / direct usage,
    when you know you want one specific provider). Reads `LLM_BACKEND` env.
  * `make_router()` returns an `LLMRouter` reading `providers.yaml` +
    `llm_profile.yaml`. This is the production path and gives per-task
    primary/fallback routing automatically.

CLI / web default to `make_router()`. Tests that want determinism use
`make_llm(backend="ollama")` or inject a `FakeLLM` directly.
"""
from __future__ import annotations

import os
from pathlib import Path

from .anthropic_client import AnthropicLLM
from .ollama_client import OllamaLLM
from .profile import ProfileBook, TaskProfile, TaskRoute
from .providers import ProviderRegistry
from .router import LLMRouter

ENV_PROFILE_SENTINEL = "<env>"   # synthetic "filename" for the env shorthand
ENV_SHORTHAND_TEMPERATURE_DEFAULT = 0.3

PROJECT_ROOT = Path(__file__).resolve().parents[2]
_DOTENV_LOADED = False
_DOTENV_MANAGED: dict[str, str] = {}


def load_project_env() -> None:
    """Load project-root .env once, without overriding real environment vars."""
    global _DOTENV_LOADED
    if _DOTENV_LOADED:
        return
    _DOTENV_LOADED = True
    try:
        from dotenv import dotenv_values
    except Exception:
        return
    values = dotenv_values(PROJECT_ROOT / ".env", encoding="utf-8-sig")
    for key, value in values.items():
        if value is None or key in os.environ:
            continue
        os.environ[key] = value
        _DOTENV_MANAGED[key] = value


def reload_project_env(path: Path | str | None = None, *, override: bool = True) -> dict:
    """Reload a .env file into this process.

    The return value deliberately contains names only, never values. When
    `override` is true, values in the .env file replace current process values,
    which is what the web "Reload .env" button needs after the user edits keys.
    Keys previously loaded from .env are removed if they disappear from the file,
    but external environment variables that this helper did not manage are left
    alone.
    """
    global _DOTENV_LOADED
    env_path = Path(path) if path is not None else PROJECT_ROOT / ".env"
    if not env_path.is_file():
        return {"loaded": False, "keys": [], "path": env_path.name}
    try:
        from dotenv import dotenv_values
    except Exception as exc:
        raise RuntimeError("python-dotenv is not installed") from exc

    raw = dotenv_values(env_path, encoding="utf-8-sig")
    values = {k: v for k, v in raw.items() if v is not None}

    for key, previous in list(_DOTENV_MANAGED.items()):
        if key not in values and os.environ.get(key) == previous:
            os.environ.pop(key, None)
            _DOTENV_MANAGED.pop(key, None)

    for key, value in values.items():
        if override or key not in os.environ:
            os.environ[key] = value
            _DOTENV_MANAGED[key] = value

    _DOTENV_LOADED = True
    return {"loaded": True, "keys": sorted(values), "path": env_path.name}


def make_llm(backend: str | None = None):
    """Return a single configured LLMClient. No routing, no fallback."""
    load_project_env()
    name = (backend or os.getenv("LLM_BACKEND", "ollama")).lower()
    if name == "ollama":
        return OllamaLLM()
    if name == "anthropic":
        return AnthropicLLM()
    raise ValueError(
        f"Unknown LLM_BACKEND={name!r}. Set LLM_BACKEND=ollama or anthropic."
    )


def env_shorthand_active() -> bool:
    """True when AI_PROVIDER + AI_MODEL are set AND no explicit profile is
    selected via LLM_PROFILE_PATH.

    Order of precedence (highest first):
        1. Explicit profile_path argument to make_router()
        2. LLM_PROFILE_PATH env var
        3. AI_PROVIDER + AI_MODEL env shorthand   <-- this layer
        4. Default llm_profile.yaml at the repo root
    """
    if os.getenv("LLM_PROFILE_PATH"):
        return False
    return bool(os.getenv("AI_PROVIDER")) and bool(os.getenv("AI_MODEL"))


def env_shorthand_spec() -> dict | None:
    """The provider+model currently active via the env shorthand, or None."""
    if not env_shorthand_active():
        return None
    provider = os.getenv("AI_PROVIDER", "").strip()
    model = os.getenv("AI_MODEL", "").strip()
    if not provider or not model:
        return None
    raw_temp = os.getenv("AI_TEMPERATURE")
    try:
        temperature = float(raw_temp) if raw_temp else ENV_SHORTHAND_TEMPERATURE_DEFAULT
    except ValueError:
        temperature = ENV_SHORTHAND_TEMPERATURE_DEFAULT
    return {"provider": provider, "model": model, "temperature": temperature}


def _synthetic_book_from_env() -> ProfileBook:
    """Build a one-route ProfileBook from AI_PROVIDER/AI_MODEL/AI_TEMPERATURE."""
    spec = env_shorthand_spec()
    if spec is None:
        raise RuntimeError(
            "env_shorthand profilebook requested but AI_PROVIDER / AI_MODEL "
            "are not set in the environment."
        )
    primary = TaskProfile(
        provider=spec["provider"],
        model=spec["model"],
        temperature=spec["temperature"],
    )
    # All tasks fall through to the same primary — no per-task tuning is
    # possible via env shorthand. Users who want that should author a YAML.
    return ProfileBook(default=TaskRoute(primary=primary), profiles={})


def make_router(profile_path: Path | str | None = None) -> LLMRouter:
    """Return provider registry + per-task profile dispatcher.

    Args:
        profile_path: explicit path to a `llm_profile_*.yaml`. When None,
            we consult `LLM_PROFILE_PATH`, then the AI_PROVIDER/AI_MODEL
            env shorthand, then the default `llm_profile.yaml`. The web
            `/api/profile` endpoint passes an explicit path here so the
            user can swap backends at runtime without editing .env or
            restarting uvicorn.
    """
    load_project_env()
    if profile_path is not None:
        return LLMRouter(
            profiles=ProfileBook.load(Path(profile_path)),
            registry=ProviderRegistry.load(),
        )

    # No explicit path. Honour LLM_PROFILE_PATH first (existing convention),
    # then fall through to AI_PROVIDER/AI_MODEL env shorthand if set.
    if env_shorthand_active():
        return LLMRouter(
            profiles=_synthetic_book_from_env(),
            registry=ProviderRegistry.load(),
        )
    return LLMRouter.from_env()
