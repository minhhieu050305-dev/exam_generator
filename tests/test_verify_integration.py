"""Verify-and-retry behaviour inside the generator.

Uses a FakeLLM with a `dispatcher` callback so the same instance can return
different JSON depending on whether the call is a generation or a verify
pass — exactly what the router would do at runtime with task-keyed profiles.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from src.config import Course
from src.generator import (
    FakeLLM,
    MCQ_VERIFY_MAX_ATTEMPTS,
    STRICT_CANDIDATE_COUNT,
    generate,
)

# Two GENERATION responses with subtly different correct-label assignments
# so the dispatcher can serve "a fresh attempt" each regen.
GEN_RESPONSE_A_CORRECT = {
    "prompt": "What normalises logits into a probability distribution?",
    "options": [
        {"label": "A", "text": "Softmax", "is_correct": True, "distractor_reason": None},
        {"label": "B", "text": "ReLU", "is_correct": False, "distractor_reason": "clips negatives, doesn't normalise"},
        {"label": "C", "text": "BatchNorm", "is_correct": False, "distractor_reason": "operates on batch axis"},
        {"label": "D", "text": "Skip connections", "is_correct": False, "distractor_reason": "architectural"},
    ],
    "explanation": "Softmax exponentiates and divides by sum — converts logits to a probability distribution.",
}

GEN_RESPONSE_B_CORRECT = {
    **GEN_RESPONSE_A_CORRECT,
    "options": [
        {"label": "A", "text": "Softmax", "is_correct": False, "distractor_reason": "actually the right answer; planted bug"},
        {"label": "B", "text": "ReLU", "is_correct": True, "distractor_reason": None},
        {"label": "C", "text": "BatchNorm", "is_correct": False, "distractor_reason": "operates on batch axis"},
        {"label": "D", "text": "Skip connections", "is_correct": False, "distractor_reason": "architectural"},
    ],
}

# Verifier always says A. Combined with GEN_RESPONSE_B_CORRECT this means
# the verifier disagrees -> consistency=False.
VERIFY_PICKS_A = {"correct_label": "A", "confidence": 0.95, "reason": "Softmax matches the prompt."}


def _build_dispatcher(*, gen_seq: list[dict], verify_seq: list[dict]) -> callable:
    """Return a callable suitable for FakeLLM(dispatcher=...).

    Generation calls (system contains "multiple-choice exam questions") pop
    from gen_seq; verify calls (system contains "verify multiple-choice")
    pop from verify_seq. Last element sticks once the sequence is consumed.
    """
    gen_idx = [0]
    verify_idx = [0]

    def _next(seq, idx):
        i = min(idx[0], len(seq) - 1)
        idx[0] += 1
        return seq[i]

    def dispatch(system: str, user: str, task: str | None) -> dict:
        if "verify multiple-choice" in system.lower():
            return _next(verify_seq, verify_idx)
        return _next(gen_seq, gen_idx)
    return dispatch


def test_generator_returns_first_attempt_when_verify_passes(demo_course: Course):
    """Verifier and generator agree on first attempt -> one of each call."""
    llm = FakeLLM(dispatcher=_build_dispatcher(
        gen_seq=[GEN_RESPONSE_A_CORRECT],
        verify_seq=[VERIFY_PICKS_A],
    ))
    q = generate(
        course=demo_course, seed_id="T1-Q1", section="MCQ",
        mode="rephrase", marks=4, llm=llm, cache=None,
    )
    assert q.generation_mode == "rephrase"   # not flagged
    # One generation call, one verify call.
    gen_calls = [c for c in llm.calls if c["task"] in ("mcq_rephrase", "mcq_synthesise")]
    verify_calls = [c for c in llm.calls if c["task"] == "verify_mcq"]
    assert len(gen_calls) == 1
    assert len(verify_calls) == 1


def test_generator_regenerates_on_verify_failure(demo_course: Course):
    """First attempt has B marked correct (verifier disagrees -> regen).
    Second attempt has A marked correct (verifier agrees) -> success."""
    llm = FakeLLM(dispatcher=_build_dispatcher(
        gen_seq=[GEN_RESPONSE_B_CORRECT, GEN_RESPONSE_A_CORRECT],
        verify_seq=[VERIFY_PICKS_A, VERIFY_PICKS_A],
    ))
    q = generate(
        course=demo_course, seed_id="T1-Q1", section="MCQ",
        mode="rephrase", marks=4, llm=llm, cache=None,
    )
    # Final question is the second (consistent) generation.
    correct = next(o for o in q.options if o.is_correct)
    assert correct.label == "A"
    assert q.generation_mode == "rephrase"  # passed verification this round

    gen_calls = [c for c in llm.calls if c["task"] in ("mcq_rephrase", "mcq_synthesise")]
    verify_calls = [c for c in llm.calls if c["task"] == "verify_mcq"]
    assert len(gen_calls) == 2
    assert len(verify_calls) == 2


def test_generator_flags_when_verify_budget_exhausted(demo_course: Course):
    """Every attempt fails verification -> last attempt is returned with a
    `*_unverified` generation_mode marker (UI can render a warning)."""
    llm = FakeLLM(dispatcher=_build_dispatcher(
        gen_seq=[GEN_RESPONSE_B_CORRECT],   # sticks
        verify_seq=[VERIFY_PICKS_A],         # sticks; always disagrees
    ))
    q = generate(
        course=demo_course, seed_id="T1-Q1", section="MCQ",
        mode="rephrase", marks=4, llm=llm, cache=None,
    )
    assert q.generation_mode == "rephrase_unverified"
    assert "Verification flag" in q.explanation

    gen_calls = [c for c in llm.calls if c["task"] in ("mcq_rephrase", "mcq_synthesise")]
    verify_calls = [c for c in llm.calls if c["task"] == "verify_mcq"]
    assert len(gen_calls) == MCQ_VERIFY_MAX_ATTEMPTS
    assert len(verify_calls) == MCQ_VERIFY_MAX_ATTEMPTS


def test_strict_mode_runs_n_candidates_and_picks_verified(demo_course: Course):
    """`strict=True` generates STRICT_CANDIDATE_COUNT candidates regardless of
    verification outcome and selects the verified one with highest confidence.
    Here only the second candidate (A-correct) is verified."""
    high_conf_a = {"correct_label": "A", "confidence": 0.95, "reason": "high"}
    low_conf_a = {"correct_label": "A", "confidence": 0.55, "reason": "uncertain"}

    llm = FakeLLM(dispatcher=_build_dispatcher(
        gen_seq=[GEN_RESPONSE_B_CORRECT, GEN_RESPONSE_A_CORRECT, GEN_RESPONSE_B_CORRECT],
        verify_seq=[VERIFY_PICKS_A, high_conf_a, low_conf_a],
    ))
    q = generate(
        course=demo_course, seed_id="T1-Q1", section="MCQ",
        mode="rephrase", marks=4, llm=llm, cache=None, strict=True,
    )
    # All STRICT_CANDIDATE_COUNT candidates generated, all verified.
    gen_calls = [c for c in llm.calls if c["task"] in ("mcq_rephrase", "mcq_synthesise")]
    verify_calls = [c for c in llm.calls if c["task"] == "verify_mcq"]
    assert len(gen_calls) == STRICT_CANDIDATE_COUNT
    assert len(verify_calls) == STRICT_CANDIDATE_COUNT

    # Winner is the verified candidate (the 2nd, A-correct + high confidence).
    correct = next(o for o in q.options if o.is_correct)
    assert correct.label == "A"
    assert q.generation_mode == "rephrase_strict"
