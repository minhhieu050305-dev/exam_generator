"""generator.generate end-to-end with a mocked Claude client.

Uses the demo course as the bank source so this file is runnable on a
fresh public clone.
"""
from __future__ import annotations

import pytest

from src.config import Course
from src.generator import FakeLLM, generate
from src.schemas import Question

MCQ_RESPONSE = {
    "prompt": "What lets a CNN recognise an object wherever it appears?",
    "options": [
        {"label": "A", "text": "Pooling discards location info.", "is_correct": False,
         "distractor_reason": "Pooling adds limited robustness, not invariance."},
        {"label": "B", "text": "Filter weights are reused at every position.",
         "is_correct": True, "distractor_reason": None},
        {"label": "C", "text": "BatchNorm normalises spatially.", "is_correct": False,
         "distractor_reason": "BatchNorm stabilises training, not invariance."},
        {"label": "D", "text": "Skip connections preserve features.", "is_correct": False,
         "distractor_reason": "Skip connections aid gradients, not invariance."},
    ],
    "explanation": "Translation invariance comes from weight sharing.",
}

SHORT_RESPONSE = {
    "prompt": "Why do networks need activation functions?",
    "reference_answer": "They inject non-linearity ...",
    "rubric": ["names non-linearity", "stacked linears collapse",
               "ReLU example", "task-dependent output", "approximation"],
    "explanation": "...",
}

PROG_RESPONSE = {
    "prompt": "Find the bug.",
    "code": "x = 1\ny = 2",
    "bug_location": "line 1",
    "bug_category": "shape mismatch between consecutive layers (e.g. Conv2d out_channels != next Conv2d in_channels)",
    "reference_answer": "fix is ...",
    "explanation": "...",
}


def test_mcq_rephrase_returns_validated_question(demo_course: Course):
    q = generate(course=demo_course, seed_id="T2-Q1", section="MCQ",
                 mode="rephrase", marks=4, llm=FakeLLM(MCQ_RESPONSE),
                 verify=False)
    assert isinstance(q, Question)
    assert q.section == "MCQ"
    assert len(q.options) == 4
    assert sum(1 for o in q.options if o.is_correct) == 1
    for o in q.options:
        if not o.is_correct:
            assert o.distractor_reason


def test_mcq_reference_answer_matches_correct_option(demo_course: Course):
    q = generate(course=demo_course, seed_id="T2-Q1", section="MCQ",
                 mode="rephrase", marks=4, llm=FakeLLM(MCQ_RESPONSE),
                 verify=False)
    correct = next(o for o in q.options if o.is_correct)
    assert q.reference_answer == correct.text


def test_source_seed_id_is_preserved(demo_course: Course):
    q = generate(course=demo_course, seed_id="T2-Q1", section="MCQ",
                 mode="rephrase", marks=4, llm=FakeLLM(MCQ_RESPONSE),
                 verify=False)
    assert q.source_seed_id == "T2-Q1"
    assert q.generation_mode == "rephrase"
    assert q.id.startswith("T2-Q1-rephrase-")


def test_replay_mcq_is_rejected(demo_course: Course):
    with pytest.raises(ValueError, match="replay mode cannot build an MCQ"):
        generate(course=demo_course, seed_id="T2-Q1", section="MCQ",
                 mode="replay", marks=4, llm=FakeLLM(MCQ_RESPONSE),
                 verify=False)


def test_short_replay_uses_bank_canonical(demo_course: Course):
    q = generate(course=demo_course, seed_id="T1-Q1", section="SHORT",
                 mode="replay", marks=5)
    assert q.section == "SHORT"
    assert q.reference_answer  # from the bank


def test_short_rephrase_carries_rubric(demo_course: Course):
    q = generate(course=demo_course, seed_id="T1-Q1", section="SHORT",
                 mode="rephrase", marks=5, llm=FakeLLM(SHORT_RESPONSE))
    assert q.rubric == SHORT_RESPONSE["rubric"]


def test_buggy_pytorch_attaches_code_and_location(demo_course: Course):
    q = generate(course=demo_course, seed_id="T4-Q2", section="PROGRAMMING",
                 mode="buggy_pytorch", marks=20, llm=FakeLLM(PROG_RESPONSE))
    assert q.code == PROG_RESPONSE["code"]
    assert q.bug_location == PROG_RESPONSE["bug_location"]
    assert q.bug_category == PROG_RESPONSE["bug_category"]
    assert q.marks == 20


def test_rephrase_without_llm_raises(demo_course: Course):
    with pytest.raises(ValueError, match="LLMClient is required"):
        generate(course=demo_course, seed_id="T2-Q1", section="MCQ",
                 mode="rephrase", marks=4, verify=False)


def test_unknown_seed_raises(demo_course: Course):
    with pytest.raises(KeyError):
        generate(course=demo_course, seed_id="T99-Q99", section="MCQ",
                 mode="rephrase", marks=4, llm=FakeLLM(MCQ_RESPONSE),
                 verify=False)
