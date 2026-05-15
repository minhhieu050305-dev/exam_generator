"""Provider registry — one YAML entry per OpenAI-compatible backend.

Loaded once at process start. The router asks for `registry.get("groq")`
to discover (base_url, auth_env, json_mode, headers) — no Python change
is needed to add an 8th, 9th, Nth provider, just a YAML diff.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import yaml

JsonMode = Literal["native", "format_param", "prompt_only"]

PROVIDERS_YAML = Path(__file__).resolve().parent / "providers.yaml"


@dataclass(frozen=True)
class ProviderSpec:
    name: str
    base_url: str
    auth_env: str | None
    json_mode: JsonMode
    strict_schema: bool = False
    extra_headers: dict[str, str] = field(default_factory=dict)
    notes: str = ""


@dataclass(frozen=True)
class ProviderRegistry:
    _by_name: dict[str, ProviderSpec]

    @classmethod
    def load(cls, path: Path | None = None) -> "ProviderRegistry":
        path = path or PROVIDERS_YAML
        with path.open(encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        out: dict[str, ProviderSpec] = {}
        for name, settings in (raw.get("providers") or {}).items():
            mode = settings.get("json_mode", "native")
            if mode not in ("native", "format_param", "prompt_only"):
                raise ValueError(
                    f"provider {name!r}: unknown json_mode {mode!r}"
                )
            out[name] = ProviderSpec(
                name=name,
                base_url=settings["base_url"],
                auth_env=settings.get("auth_env"),
                json_mode=mode,
                strict_schema=bool(settings.get("strict_schema", False)),
                extra_headers=dict(settings.get("extra_headers") or {}),
                notes=settings.get("notes", ""),
            )
        return cls(_by_name=out)

    def get(self, name: str) -> ProviderSpec:
        try:
            return self._by_name[name]
        except KeyError:
            raise KeyError(
                f"unknown provider {name!r}. Known: {sorted(self._by_name)}"
            ) from None

    def names(self) -> list[str]:
        return sorted(self._by_name)

    def __iter__(self):
        return iter(self._by_name.values())

    def __len__(self) -> int:
        return len(self._by_name)
