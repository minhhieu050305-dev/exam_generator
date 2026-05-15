"""Test / demo client.

Three shapes for `__init__`:

  FakeLLM(response=dict)            single-response — same dict on every call
  FakeLLM(responses=[dict, ...])    queue — consumes one per call (last entry sticks)
  FakeLLM(dispatcher=fn)            fn(system, user, task) -> dict — full control

`complete_json_stream` chunks the JSON serialisation of the would-be
response with optional `chunk_delay_s` for timing demos.
"""
from __future__ import annotations

import asyncio
import json
import time
from typing import Callable, Iterator


class FakeLLM:
    def __init__(
        self,
        response: dict | None = None,
        responses: list[dict] | None = None,
        dispatcher: Callable[[str, str, str | None], dict] | None = None,
        model: str = "fake-model",
        temperature: float = 0.0,
        chunk_size: int = 20,
        chunk_delay_s: float = 0.0,
        trailing_padding: str = "",   # extra bytes after the final `}` (early-stop tests)
    ) -> None:
        provided = [x is not None for x in (response, responses, dispatcher)]
        if sum(provided) > 1:
            raise ValueError("FakeLLM: pick one of response / responses / dispatcher")
        if sum(provided) == 0:
            raise ValueError("FakeLLM: provide response / responses / dispatcher")
        self._responses: list[dict] | None = (
            [response] if response is not None else responses
        )
        self._dispatcher = dispatcher
        self._next_idx = 0
        self.calls: list[dict] = []
        # Back-compat for subclasses / tests that read `self.response`.
        self.response = (
            self._responses[0] if self._responses else None
        )
        self._model = model
        self._temperature = temperature
        self._chunk_size = chunk_size
        self._chunk_delay_s = chunk_delay_s
        self._trailing_padding = trailing_padding

    def resolve(self, task: str | None) -> tuple[str, float]:
        return self._model, self._temperature

    def _record(self, system: str, user: str, model: str, task: str | None) -> None:
        self.calls.append({
            "system": system, "user": user, "model": model, "task": task,
        })

    def _pick(self, system: str, user: str, task: str | None) -> dict:
        if self._dispatcher is not None:
            return self._dispatcher(system, user, task)
        assert self._responses
        idx = min(self._next_idx, len(self._responses) - 1)
        self._next_idx += 1
        return self._responses[idx]

    def complete_json(
        self, *,
        system: str, user: str,
        model: str | None = None,
        task: str | None = None,
        **_ignored,
    ) -> dict:
        self._record(system, user, model or self._model, task)
        return self._pick(system, user, task)

    async def complete_json_async(
        self, *,
        system: str, user: str,
        model: str | None = None,
        task: str | None = None,
        **_ignored,
    ) -> dict:
        # Yield once so sibling coroutines can schedule under a semaphore.
        await asyncio.sleep(0)
        self._record(system, user, model or self._model, task)
        return self._pick(system, user, task)

    def complete_json_stream(
        self, *,
        system: str, user: str,
        model: str | None = None,
        task: str | None = None,
        **_ignored,
    ) -> Iterator[str]:
        self._record(system, user, model or self._model, task)
        resp = self._pick(system, user, task)
        text = json.dumps(resp) + self._trailing_padding
        for i in range(0, len(text), self._chunk_size):
            if self._chunk_delay_s:
                time.sleep(self._chunk_delay_s)
            yield text[i:i + self._chunk_size]

    def complete_json_stream_early_stop(
        self, *,
        system: str, user: str,
        model: str | None = None,
        task: str | None = None,
        **_ignored,
    ) -> dict:
        """Replays the same parser+early-stop logic as the real client so
        tests can compare wall-clock cost without needing a network."""
        buf: list[str] = []
        open_braces = 0
        close_braces = 0
        first_open_seen = False
        for delta in self.complete_json_stream(
            system=system, user=user, model=model, task=task,
        ):
            buf.append(delta)
            open_braces += delta.count("{")
            close_braces += delta.count("}")
            if not first_open_seen:
                first_open_seen = open_braces > 0
            if first_open_seen and open_braces == close_braces:
                try:
                    return json.loads("".join(buf))
                except json.JSONDecodeError:
                    continue
        return json.loads("".join(buf))
