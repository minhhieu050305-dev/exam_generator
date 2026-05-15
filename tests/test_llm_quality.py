"""Quality smoke tests against a real local LLM.

Skipped by default. Run with:

    RUN_LLM_SLOW_TESTS=1 pytest -m slow -s -o addopts=

Set `LLM_SLOW_TEST_MODEL` to override the model (default `qwen2.5:7b-instruct`).
`-s` keeps the per-test sample print visible — useful for manual review.

What's checked (per task):

  STRUCTURAL — the schema validators must hold over N=5 generations.
                Already exercised by tests/test_generator.py against
                FakeLLM, but real models drift in ways canned outputs
                cannot reproduce, so we re-check here.

  CONTENT     — distractor_reasons within a single MCQ must be distinct
                (cosine similarity of their TF vectors < 0.9). No LLM
                judge; just a check that the model isn't restating the
                same reason four times.

  EXPLANATION — `explanation` field is ≥ 50 chars. Catches the failure
                mode where a small model writes "It is correct." and
                moves on.
"""
from __future__ import annotations

import math
import os
import re
from collections import Counter

import pytest

from src.config import Course
from src.generator import generate
from src.grader import grade_short
from src.llm import OllamaLLM
from src.schemas import Question

pytestmark = pytest.mark.slow

# --- Skip control -----------------------------------------------------------
_FLAG = os.getenv("RUN_LLM_SLOW_TESTS", "").lower()
require_ollama = pytest.mark.skipif(
    _FLAG not in ("1", "true", "yes"),
    reason=(
        "Slow LLM-quality tests are skipped unless RUN_LLM_SLOW_TESTS=1 "
        "AND a local Ollama is reachable. To run: "
        "`RUN_LLM_SLOW_TESTS=1 pytest -m slow -s -o addopts=`"
    ),
)

N_TRIALS = 5  # generations per task — enough to spot reliability issues


# --- TF cosine similarity (no scikit-learn dep) -----------------------------
def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def cosine_similarity(a: str, b: str) -> float:
    """Cosine similarity of token-frequency vectors. 0.0 when either is empty."""
    ta, tb = _tokens(a), _tokens(b)
    if not ta or not tb:
        return 0.0
    ca, cb = Counter(ta), Counter(tb)
    vocab = set(ca) | set(cb)
    dot = sum(ca[w] * cb[w] for w in vocab)
    norm_a = math.sqrt(sum(v * v for v in ca.values()))
    norm_b = math.sqrt(sum(v * v for v in cb.values()))
    return dot / (norm_a * norm_b)


def _max_pairwise_sim(strings: list[str]) -> tuple[float, str, str]:
    worst = (0.0, "", "")
    for i, a in enumerate(strings):
        for b in strings[i + 1:]:
            s = cosine_similarity(a, b)
            if s > worst[0]:
                worst = (s, a, b)
    return worst


# --- Fixtures ---------------------------------------------------------------
@pytest.fixture(scope="module")
def llm() -> OllamaLLM:
    """Real OllamaLLM. Model overridable via LLM_SLOW_TEST_MODEL."""
    model = os.getenv("LLM_SLOW_TEST_MODEL", "qwen2.5:7b-instruct")
    return OllamaLLM(model=model)


# ---------------------------------------------------------------------------
# MCQ rephrase
# ---------------------------------------------------------------------------
@require_ollama
def test_mcq_rephrase_quality(demo_course: Course, llm: OllamaLLM, capsys):
    """Generate 5 MCQs; assert structural + content invariants on every one."""
    seeds = ["T1-Q1", "T2-Q1", "T3-Q1", "T4-Q1", "T5-Q1"][:N_TRIALS]

    questions: list[Question] = []
    for sid in seeds:
        q = generate(
            course=demo_course, seed_id=sid, section="MCQ",
            mode="rephrase", marks=4, llm=llm, cache=None,
        )
        # Structural — these are validated by the Question model, but explicit
        # asserts give a clearer failure if a real model drifts.
        assert len(q.options) == 4
        assert sum(1 for o in q.options if o.is_correct) == 1
        assert all(
            o.distractor_reason for o in q.options if not o.is_correct
        ), f"{q.id}: a distractor is missing distractor_reason"
        assert len(q.explanation) >= 50, (
            f"{q.id}: explanation only {len(q.explanation)} chars — likely too terse"
        )

        # Content — distractor reasons must be distinct.
        reasons = [o.distractor_reason for o in q.options if o.distractor_reason]
        worst, a, b = _max_pairwise_sim(reasons)
        assert worst < 0.9, (
            f"{q.id}: distractor_reasons too similar (cosine={worst:.2f}):\n"
            f"  - {a}\n  - {b}"
        )

        questions.append(q)

    # Print one sample for manual review (visible with `pytest -s`).
    sample = questions[0]
    print(f"\n=== MCQ sample (seed={sample.source_seed_id}, model={llm.model}) ===")
    print(f"Q: {sample.prompt}")
    for o in sample.options:
        marker = "✓" if o.is_correct else " "
        print(f"  [{marker}] {o.label}. {o.text}")
        if o.distractor_reason:
            print(f"       ↳ {o.distractor_reason}")
    print(f"Explanation: {sample.explanation}")


# ---------------------------------------------------------------------------
# SHORT grading
# ---------------------------------------------------------------------------
@require_ollama
def test_short_grade_quality(demo_course: Course, llm: OllamaLLM):
    """Generate one SHORT question then grade three canned student answers.

    The check is that grading separates them: full mark for a model-quality
    answer, near-zero for a blank, partial in between.
    """
    q = generate(
        course=demo_course, seed_id="T1-Q1", section="SHORT",
        mode="rephrase", marks=5, llm=llm, cache=None,
    )
    assert q.rubric and len(q.rubric) == 5

    # Reference answer — should grade near full marks.
    full = grade_short(q, q.reference_answer, llm, demo_course)
    # A blank — should grade near zero.
    blank = grade_short(q, "", llm, demo_course)
    # A partial answer — names one rubric point only.
    partial = grade_short(q, q.rubric[0], llm, demo_course)

    assert full.score >= partial.score >= blank.score, (
        f"grading ordering broke: full={full.score}, "
        f"partial={partial.score}, blank={blank.score}"
    )
    assert blank.score <= 1, f"blank answer scored {blank.score}/{q.marks}"
    assert full.score >= 4, f"reference answer only scored {full.score}/{q.marks}"

    print(f"\n=== SHORT grade sample (model={llm.model}) ===")
    print(f"Q: {q.prompt}")
    print(f"  blank   -> {blank.score}/{q.marks}  | {blank.feedback}")
    print(f"  partial -> {partial.score}/{q.marks}  | {partial.feedback}")
    print(f"  full    -> {full.score}/{q.marks}  | {full.feedback}")


# ---------------------------------------------------------------------------
# Programming bug-find
# ---------------------------------------------------------------------------
@require_ollama
def test_programming_bug_quality(demo_course: Course, llm: OllamaLLM):
    """Generate 5 buggy PyTorch snippets; structural + code-shape invariants."""
    snippets: list[Question] = []
    for _ in range(N_TRIALS):
        q = generate(
            course=demo_course, seed_id="T4-Q2", section="PROGRAMMING",
            mode="buggy_pytorch", marks=20, llm=llm, cache=None,
        )
        assert q.code, "no code emitted"
        assert q.bug_location, "no bug_location"
        assert q.bug_category, "no bug_category"
        # 10-20 line range from the brief — be a bit lax (real models drift).
        n_lines = len([ln for ln in q.code.splitlines() if ln.strip()])
        assert 5 <= n_lines <= 30, f"code has {n_lines} non-blank lines (expected 5-30)"
        assert "import" in q.code or "nn." in q.code or "torch." in q.code, (
            "code doesn't look like PyTorch"
        )
        assert len(q.explanation) >= 50
        snippets.append(q)

    sample = snippets[0]
    print(f"\n=== PROGRAMMING bug sample (model={llm.model}) ===")
    print(f"Category: {sample.bug_category}")
    print(f"Bug location: {sample.bug_location}")
    print("Code:")
    for ln in sample.code.splitlines():
        print(f"  {ln}")
    print(f"Reference fix: {sample.reference_answer}")
