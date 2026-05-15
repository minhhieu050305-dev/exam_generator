"""Parallel rubric build + streaming preview tests.

No network — everything goes through FakeLLM / MagicMock so the suite
stays runnable on a fresh clone with no Ollama instance.
"""
from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from scripts.build_rubrics import build_rubrics_async, is_short_eligible
from src.config import Course
from src.generator import FakeLLM
from src.llm import OllamaLLM


FAKE_RUBRIC = {"rubric": ["b1", "b2", "b3", "b4", "b5"]}


def test_parallel_build_rubrics_covers_every_eligible(demo_course: Course, tmp_path):
    """Async path matches the sync coverage guarantee."""
    out = tmp_path / "rubrics.json"
    eligible = [e["id"] for e in demo_course.bank() if is_short_eligible(e)]
    assert eligible

    llm = FakeLLM(FAKE_RUBRIC)
    asyncio.run(build_rubrics_async(
        demo_course, llm, out_path=out, parallel=4, verbose=False,
    ))

    saved = json.loads(out.read_text(encoding="utf-8"))
    missing = [qid for qid in eligible if qid not in saved]
    assert not missing
    assert all(saved[qid] == FAKE_RUBRIC["rubric"] for qid in eligible)


def test_parallel_build_rubrics_skips_already_cached(demo_course: Course, tmp_path):
    eligible = [e["id"] for e in demo_course.bank() if is_short_eligible(e)]
    pre = {eligible[0]: ["already cached"]}

    llm = FakeLLM(FAKE_RUBRIC)
    out = tmp_path / "rubrics.json"
    asyncio.run(build_rubrics_async(
        demo_course, llm, out_path=out, existing=pre, parallel=2, verbose=False,
    ))

    # Skipped one entry, so the LLM was called for eligible-1.
    assert len(llm.calls) == len(eligible) - 1


def test_parallel_build_rubrics_respects_semaphore(demo_course: Course, tmp_path):
    """Verify the semaphore actually caps in-flight requests."""
    eligible = [e["id"] for e in demo_course.bank() if is_short_eligible(e)]
    in_flight = 0
    peak = 0

    class CountingLLM(FakeLLM):
        async def complete_json_async(self, **kw):
            nonlocal in_flight, peak
            in_flight += 1
            peak = max(peak, in_flight)
            await asyncio.sleep(0.01)
            in_flight -= 1
            return self.response

    llm = CountingLLM(FAKE_RUBRIC)
    asyncio.run(build_rubrics_async(
        demo_course, llm, out_path=tmp_path / "r.json",
        parallel=3, verbose=False,
    ))
    assert peak <= 3
    assert peak >= 2  # we DID get parallelism; not silently degraded to 1


# ---------------------------------------------------------------------------
# Streaming
# ---------------------------------------------------------------------------
def _fake_stream_response(text: str, chunk_size: int = 8):
    """Build a fake OpenAI streaming response — iterable of chunks."""
    pieces = [text[i:i + chunk_size] for i in range(0, len(text), chunk_size)]
    return [
        SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=p))])
        for p in pieces
    ]


def test_ollama_stream_yields_chunks_in_order():
    client = MagicMock()
    client.chat.completions.create.return_value = _fake_stream_response(
        '{"prompt":"streamed!","ok":true}', chunk_size=8,
    )
    llm = OllamaLLM(client=client)

    chunks = list(llm.complete_json_stream(
        system="...", user="...", task="mcq_rephrase",
    ))
    assert "".join(chunks) == '{"prompt":"streamed!","ok":true}'
    # `stream=True` was forwarded to the underlying client.
    assert client.chat.completions.create.call_args.kwargs["stream"] is True


def test_ollama_stream_skips_empty_deltas():
    """Real Ollama emits empty delta.content on the final chunk; skip them."""
    pieces = [
        SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="a"))]),
        SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=""))]),
        SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="b"))]),
        SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=None))]),
    ]
    client = MagicMock()
    client.chat.completions.create.return_value = pieces
    llm = OllamaLLM(client=client)
    assert list(llm.complete_json_stream(system="s", user="u")) == ["a", "b"]
