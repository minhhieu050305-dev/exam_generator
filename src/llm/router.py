"""Task-aware LLM router with primary/fallback graceful degradation.

Implements the `LLMClient` Protocol so callers don't know it's a router:

    router = LLMRouter.from_env()
    resp = router.complete_json(system=..., user=..., task="mcq_rephrase")

On every call:

  1. Look up the task's primary in llm_profile.yaml.
  2. Try primary. If it raises (rate-limit, network, 5xx, bad-key, etc.),
     fall through to fallback and try again.
  3. Write one line to data/llm_audit.log either way:

       2026-05-14T11:42:01Z  task=mcq_rephrase  primary=groq:llama-3.1-70b  status=ok
       2026-05-14T11:42:08Z  task=mcq_rephrase  primary=groq:llama-3.1-70b  status=fail [429]  -> fallback=ollama:qwen2.5:7b  status=ok

The audit log goes through `redact()` (Phase D) before flushing, so a
401 body containing an API key never leaks to disk.
"""
from __future__ import annotations

import datetime as _dt
import os
from pathlib import Path
from typing import Any, Iterator

from ..security.redact import redact as _redact
from .openai_compatible import OpenAICompatibleLLM
from .profile import ProfileBook, TaskProfile, TaskRoute
from .providers import ProviderRegistry

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_AUDIT_PATH = PROJECT_ROOT / "data" / "llm_audit.log"


class LLMRouter:
    """Wraps multiple `OpenAICompatibleLLM` clients, one per (provider, model)
    pair we've seen, and routes per-task with primary→fallback retry."""

    def __init__(
        self,
        profiles: ProfileBook,
        registry: ProviderRegistry,
        audit_path: Path | None = DEFAULT_AUDIT_PATH,
        client_factory=None,                 # test seam — returns a fake LLMClient
        max_tokens: int = 2048,
    ) -> None:
        self.profiles = profiles
        self.registry = registry
        self.audit_path = audit_path
        self._client_factory = client_factory
        self._max_tokens = max_tokens
        self._clients: dict[tuple[str, str], Any] = {}

    # ----------------------------------------------------------------
    # Construction
    # ----------------------------------------------------------------
    @classmethod
    def from_env(cls, audit_path: Path | None = DEFAULT_AUDIT_PATH) -> "LLMRouter":
        return cls(
            profiles=ProfileBook.load(),
            registry=ProviderRegistry.load(),
            audit_path=audit_path,
        )

    def _build_client(self, leg: TaskProfile) -> Any:
        """Construct (and memoise) one OpenAI-compat client per (provider, model)."""
        key = (leg.provider, leg.model)
        if key in self._clients:
            return self._clients[key]
        if self._client_factory is not None:
            client = self._client_factory(leg)
        else:
            spec = self.registry.get(leg.provider)
            api_key = os.getenv(spec.auth_env) if spec.auth_env else None
            client = OpenAICompatibleLLM(
                provider=leg.provider,
                model=leg.model,
                base_url=spec.base_url,
                api_key=api_key,
                extra_headers=spec.extra_headers,
                json_mode=spec.json_mode,
                strict_schema=spec.strict_schema,
                max_tokens=self._max_tokens,
            )
        self._clients[key] = client
        return client

    # ----------------------------------------------------------------
    # LLMClient protocol surface
    # ----------------------------------------------------------------
    def resolve(self, task: str | None) -> tuple[str, float]:
        route = self.profiles.resolve(task)
        return route.primary.model, route.primary.temperature

    def complete_json(self, *, system: str, user: str, task: str | None = None,
                      temperature: float | None = None, **extra) -> dict:
        return self._call(
            task=task,
            method="complete_json",
            kwargs={"system": system, "user": user, "temperature": temperature, **extra},
        )

    async def complete_json_async(self, *, system: str, user: str,
                                  task: str | None = None,
                                  temperature: float | None = None,
                                  **extra) -> dict:
        return await self._call_async(
            task=task,
            method="complete_json_async",
            kwargs={"system": system, "user": user, "temperature": temperature, **extra},
        )

    def complete_json_stream(self, *, system: str, user: str,
                             task: str | None = None,
                             temperature: float | None = None,
                             **extra) -> Iterator[str]:
        """Streaming has no fallback path — we'd already be mid-render. Just
        use the primary; on failure surface the exception."""
        route = self.profiles.resolve(task)
        extra.pop("model", None)
        client = self._build_client(route.primary)
        yield from client.complete_json_stream(
            system=system, user=user, task=task,
            model=route.primary.model, temperature=temperature, **extra,
        )

    # ----------------------------------------------------------------
    # Internals — primary→fallback dispatcher
    # ----------------------------------------------------------------
    def _call(self, *, task: str | None, method: str, kwargs: dict) -> dict:
        route = self.profiles.resolve(task)
        kwargs.pop("model", None)
        # Drop the temperature override if None so client's profile lookup wins.
        if kwargs.get("temperature") is None:
            kwargs.pop("temperature", None)

        primary_client = self._build_client(route.primary)
        try:
            result = getattr(primary_client, method)(
                task=task,
                model=route.primary.model,
                **kwargs,
            )
            self._audit(task, route.primary, status="ok")
            return result
        except Exception as primary_err:
            if route.fallback is None:
                self._audit(task, route.primary, status="fail",
                            err=primary_err)
                raise
            self._audit(task, route.primary, status="fail",
                        err=primary_err, fallback=route.fallback)
            fb_client = self._build_client(route.fallback)
            result = getattr(fb_client, method)(
                task=task,
                model=route.fallback.model,
                **kwargs,
            )
            self._audit(task, route.fallback, status="ok",
                        note="(fallback)")
            return result

    async def _call_async(self, *, task: str | None, method: str, kwargs: dict) -> dict:
        route = self.profiles.resolve(task)
        kwargs.pop("model", None)
        if kwargs.get("temperature") is None:
            kwargs.pop("temperature", None)

        primary_client = self._build_client(route.primary)
        try:
            result = await getattr(primary_client, method)(
                task=task, model=route.primary.model, **kwargs,
            )
            self._audit(task, route.primary, status="ok")
            return result
        except Exception as primary_err:
            if route.fallback is None:
                self._audit(task, route.primary, status="fail", err=primary_err)
                raise
            self._audit(task, route.primary, status="fail",
                        err=primary_err, fallback=route.fallback)
            fb_client = self._build_client(route.fallback)
            result = await getattr(fb_client, method)(
                task=task, model=route.fallback.model, **kwargs,
            )
            self._audit(task, route.fallback, status="ok", note="(fallback)")
            return result

    # ----------------------------------------------------------------
    # Audit log
    # ----------------------------------------------------------------
    def _audit(
        self,
        task: str | None,
        leg: TaskProfile,
        *,
        status: str,
        err: BaseException | None = None,
        fallback: TaskProfile | None = None,
        note: str = "",
    ) -> None:
        if self.audit_path is None:
            return
        ts = _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        parts = [
            ts,
            f"task={task or '-'}",
            f"primary={leg.provider}:{leg.model}",
            f"status={status}",
        ]
        if err is not None:
            err_text = _redact(f"[{type(err).__name__}] {err}")
            # Keep the line short — long tracebacks belong in the proper logger.
            if len(err_text) > 200:
                err_text = err_text[:200] + "..."
            parts.append(f"error={err_text}")
        if fallback is not None:
            parts.append(f"-> fallback={fallback.provider}:{fallback.model}")
        if note:
            parts.append(note)
        line = "  ".join(parts) + "\n"

        self.audit_path.parent.mkdir(parents=True, exist_ok=True)
        with self.audit_path.open("a", encoding="utf-8") as f:
            f.write(line)
