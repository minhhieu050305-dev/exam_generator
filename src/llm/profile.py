"""Per-task LLM routing.

Each task in `llm_profile.yaml` declares a `primary` provider+model and
an optional `fallback`. The router calls `primary`; on rate-limit /
network / 5xx, it transparently falls over to `fallback` and logs the
event to `data/llm_audit.log`.

Back-compat: `TaskRoute.model` and `TaskRoute.temperature` delegate to
`primary`, so older code reading `route.model` still works.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_PROFILE_PATH = PROJECT_ROOT / "llm_profile.yaml"


@dataclass(frozen=True)
class TaskProfile:
    """One leg of a task route (primary OR fallback).

    `provider` is the key into `providers.yaml`. `model` is whatever name
    that provider exposes (e.g. "claude-haiku-4-5" for anthropic,
    "qwen2.5:7b-instruct" for ollama, "llama-3.1-70b-versatile" for groq).
    """

    model: str
    temperature: float
    provider: str = "ollama"  # default keeps pre-Phase-C constructors valid


@dataclass(frozen=True)
class TaskRoute:
    primary: TaskProfile
    fallback: TaskProfile | None = None

    # ---- back-compat: pre-route callers read .model / .temperature ----
    @property
    def model(self) -> str:
        return self.primary.model

    @property
    def temperature(self) -> float:
        return self.primary.temperature


@dataclass(frozen=True)
class ProfileBook:
    default: TaskRoute
    profiles: dict[str, TaskRoute]

    def __post_init__(self) -> None:
        # Back-compat: tolerate pre-Phase-C callers that pass TaskProfile
        # directly. Wrap each leg into a TaskRoute(primary=...) lazily.
        if isinstance(self.default, TaskProfile):
            object.__setattr__(self, "default", TaskRoute(primary=self.default))
        fixed = {
            k: (v if isinstance(v, TaskRoute) else TaskRoute(primary=v))
            for k, v in self.profiles.items()
        }
        object.__setattr__(self, "profiles", fixed)

    def resolve(self, task: str | None) -> TaskRoute:
        if task and task in self.profiles:
            return self.profiles[task]
        return self.default

    @classmethod
    def load(cls, path: Path | None = None) -> "ProfileBook":
        path = path or Path(os.getenv("LLM_PROFILE_PATH", DEFAULT_PROFILE_PATH))
        if not path.is_file():
            # Hard-coded fallback so nothing breaks on a fresh clone.
            return cls(
                default=TaskRoute(
                    primary=TaskProfile(
                        model="qwen2.5:7b-instruct",
                        temperature=0.3,
                        provider="ollama",
                    ),
                ),
                profiles={},
            )
        with path.open(encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}

        default_route = _parse_route(
            raw.get("defaults"),
            fallback_default=TaskProfile(
                model="qwen2.5:7b-instruct", temperature=0.3, provider="ollama",
            ),
        )
        profiles: dict[str, TaskRoute] = {}
        for name, spec in (raw.get("profiles") or {}).items():
            profiles[name] = _parse_route(spec, fallback_default=default_route.primary)
        return cls(default=default_route, profiles=profiles)


def _parse_route(spec: dict | None, *, fallback_default: TaskProfile) -> TaskRoute:
    """Tolerate both shapes:

      OLD (Phase B):   {model: X, temperature: T}
      NEW (Phase C):   {primary: {provider, model, temperature}, fallback: {...}}

    Anything missing falls back to `fallback_default`.
    """
    spec = spec or {}
    if "primary" in spec or "fallback" in spec:
        primary = _parse_leg(spec.get("primary"), fallback_default)
        fb_raw = spec.get("fallback")
        fallback = _parse_leg(fb_raw, primary) if fb_raw else None
        return TaskRoute(primary=primary, fallback=fallback)
    # OLD shape — flat {model, temperature}
    return TaskRoute(primary=_parse_leg(spec, fallback_default))


def _parse_leg(spec: dict | None, default: TaskProfile) -> TaskProfile:
    spec = spec or {}
    return TaskProfile(
        model=spec.get("model", default.model),
        temperature=float(spec.get("temperature", default.temperature)),
        provider=spec.get("provider", default.provider),
    )
