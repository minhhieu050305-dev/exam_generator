"""Streaming with early termination (Phase C step C5).

Two flavours of test:
  1. Correctness — what the parser returns is what was in the stream.
  2. Behaviour — when the stream pads the closing `}` with trailing
                 whitespace / newlines, early-stop returns BEFORE
                 consuming the padding.
"""
from __future__ import annotations

import json
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

from src.llm import OllamaLLM, OpenAICompatibleLLM


PROMPT_DICT = {
    "prompt": "Which operation normalises logits into a probability distribution?",
    "options": [
        {"label": "A", "text": "Softmax", "is_correct": True, "distractor_reason": None},
        {"label": "B", "text": "ReLU",    "is_correct": False, "distractor_reason": "clips"},
        {"label": "C", "text": "BatchNorm", "is_correct": False, "distractor_reason": "batch-axis"},
        {"label": "D", "text": "Skip conn", "is_correct": False, "distractor_reason": "wrong"},
    ],
    "explanation": "...",
}
JSON_BODY = json.dumps(PROMPT_DICT)
# Lots of trailing whitespace + newlines — a common shape from local models.
TRAILING_PADDING = "\n\n\n   \n\n" + "  " * 200


def _fake_stream(text: str, *, chunk_size: int = 24, delay_s: float = 0.0):
    """OpenAI-style streaming response — list of SimpleNamespace chunks."""
    chunks = []
    for i in range(0, len(text), chunk_size):
        chunks.append(SimpleNamespace(choices=[
            SimpleNamespace(delta=SimpleNamespace(content=text[i:i + chunk_size]))
        ]))
    if delay_s:
        # Wrap as a generator that sleeps before yielding each chunk.
        def gen():
            for c in chunks:
                time.sleep(delay_s)
                yield c
        return gen()
    return chunks


def test_early_stop_returns_full_dict():
    client = MagicMock()
    client.chat.completions.create.return_value = _fake_stream(JSON_BODY)
    llm = OllamaLLM(client=client)

    out = llm.complete_json_stream_early_stop(system="s", user="u")
    assert out == PROMPT_DICT


def test_early_stop_aborts_before_trailing_padding():
    """The deliverable timing diff: count how many chunks were consumed."""
    text = JSON_BODY + TRAILING_PADDING
    # Need an introspectable stream (each chunk-yield bumps a counter).
    consumed = [0]
    chunks = []
    for i in range(0, len(text), 24):
        chunks.append(SimpleNamespace(choices=[
            SimpleNamespace(delta=SimpleNamespace(content=text[i:i + 24]))
        ]))

    def counting_gen():
        for c in chunks:
            consumed[0] += 1
            yield c

    client = MagicMock()
    client.chat.completions.create.return_value = counting_gen()
    llm = OllamaLLM(client=client)
    out = llm.complete_json_stream_early_stop(system="s", user="u")

    assert out == PROMPT_DICT
    # Stream had ~len(text)/24 ≈ 33 chunks. We must have stopped well before
    # the end — at most the number it takes to balance the braces.
    assert consumed[0] < len(chunks) - 5, (
        f"early-stop consumed {consumed[0]}/{len(chunks)} chunks; should be much less"
    )


def test_early_stop_falls_through_when_no_padding():
    """When the stream ends exactly at the closing brace, the final
    fallback parse still succeeds."""
    client = MagicMock()
    client.chat.completions.create.return_value = _fake_stream(JSON_BODY, chunk_size=4)
    llm = OllamaLLM(client=client)
    assert llm.complete_json_stream_early_stop(system="s", user="u") == PROMPT_DICT


def test_early_stop_wall_clock_faster_than_full_stream():
    """With 5ms-per-chunk simulated latency and ~150 trailing-padding
    chunks, early-stop should beat full-stream consumption by a wide margin."""
    text = JSON_BODY + TRAILING_PADDING

    # ---- early-stop path ------------------------------------------------
    client_a = MagicMock()
    client_a.chat.completions.create.return_value = _fake_stream(
        text, chunk_size=24, delay_s=0.005,
    )
    llm_a = OllamaLLM(client=client_a)
    t0 = time.time()
    _ = llm_a.complete_json_stream_early_stop(system="s", user="u")
    fast = time.time() - t0

    # ---- full-stream path -----------------------------------------------
    client_b = MagicMock()
    client_b.chat.completions.create.return_value = _fake_stream(
        text, chunk_size=24, delay_s=0.005,
    )
    llm_b = OllamaLLM(client=client_b)
    t0 = time.time()
    chunks_consumed = 0
    for _ in llm_b.complete_json_stream(system="s", user="u"):
        chunks_consumed += 1
    slow = time.time() - t0

    # Print the measured numbers for the deliverable demo.
    print(f"\n  early_stop={fast*1000:.1f}ms  full_stream={slow*1000:.1f}ms  "
          f"saved={(1 - fast/slow)*100:.1f}%  ({chunks_consumed} chunks total)")

    # Early stop should save at least 30% of wall time on this padded stream.
    # (Brief promised 15-25% on real generations; this test is a heavier
    # padding ratio so we expect more.)
    assert fast < slow * 0.7, f"early-stop {fast:.3f}s vs full {slow:.3f}s"
