"""Pydantic validation behaviour for Question + ExamPaper."""
from __future__ import annotations

import pytest
from pydantic import ValidationError

from src.config import Course, ExamConfig, SectionSpec, TopicSpec
from src.schemas import ExamPaper, MCQOption, Question


def _full_exam_config() -> ExamConfig:
    """A full exam config shape used to drive ExamPaper validators without
    needing the private imported course directory."""
    return ExamConfig(
        course_name="test", total_marks=120, duration_minutes=120,
        sections=[
            SectionSpec(name="MCQ", count=18, marks_per_question=4),
            SectionSpec(name="SHORT", count=6, marks_per_question=[5, 5, 5, 5, 4, 4]),
            SectionSpec(name="PROGRAMMING", count=1, marks_per_question=20),
        ],
        topics=[TopicSpec(id=i, name=f"T{i}", priority="med") for i in range(1, 6)],
    )


def _good_mcq_options() -> list[MCQOption]:
    return [
        MCQOption(label="A", text="correct", is_correct=True, distractor_reason=None),
        MCQOption(label="B", text="b", is_correct=False, distractor_reason="why b"),
        MCQOption(label="C", text="c", is_correct=False, distractor_reason="why c"),
        MCQOption(label="D", text="d", is_correct=False, distractor_reason="why d"),
    ]


def _good_mcq(**overrides) -> Question:
    base = dict(
        id="T4-Q3-rephrase-x", section="MCQ", topic_id=4,
        prompt="...", reference_answer="correct", marks=4, explanation="...",
        options=_good_mcq_options(),
    )
    base.update(overrides)
    return Question(**base)


def _good_short(**overrides) -> Question:
    base = dict(
        id="s1", section="SHORT", topic_id=2,
        prompt="...", reference_answer="...", marks=5, explanation="...",
    )
    base.update(overrides)
    return Question(**base)


def _good_prog(marks=20) -> Question:
    return Question(
        id="p1", section="PROGRAMMING", topic_id=3,
        prompt="...", reference_answer="...", marks=marks, explanation="...",
        code="x = 1", bug_location="line 1", bug_category="shape mismatch",
    )


# --- Question-level ---------------------------------------------------------

def test_mcq_valid_construction():
    q = _good_mcq()
    assert q.section == "MCQ" and len(q.options) == 4


def test_mcq_rejects_three_options():
    with pytest.raises(ValidationError, match="exactly 4 options"):
        _good_mcq(options=_good_mcq_options()[:3])


def test_mcq_rejects_zero_correct():
    opts = _good_mcq_options()
    opts[0].is_correct = False
    opts[0].distractor_reason = "something"
    with pytest.raises(ValidationError, match="exactly 1 correct"):
        _good_mcq(options=opts)


def test_mcq_rejects_two_correct():
    opts = _good_mcq_options()
    opts[1].is_correct = True
    opts[1].distractor_reason = None
    with pytest.raises(ValidationError, match="exactly 1 correct"):
        _good_mcq(options=opts)


def test_mcq_distractor_must_have_reason():
    opts = _good_mcq_options()
    opts[1].distractor_reason = None
    with pytest.raises(ValidationError, match="distractor_reason"):
        _good_mcq(options=opts)


def test_programming_requires_code_and_location():
    base = dict(id="prog-1", section="PROGRAMMING", topic_id=3,
                prompt="...", reference_answer="...", marks=20, explanation="...")
    with pytest.raises(ValidationError, match="`code`"):
        Question(**base)
    with pytest.raises(ValidationError, match="`bug_location`"):
        Question(**base, code="x = 1")


# --- ExamPaper validates against config ------------------------------------

def test_paper_must_have_18_mcq():
    cfg = _full_exam_config()
    mcqs = [_good_mcq(id=f"m{i}") for i in range(17)]
    short = [_good_short(marks=5) for _ in range(6)]
    short[-1] = _good_short(id="s5", marks=4)
    short[-2] = _good_short(id="s4", marks=4)
    short_total = sum(q.marks for q in short)
    assert short_total == 28
    prog = [_good_prog()]
    with pytest.raises(ValidationError, match="expected 18 questions"):
        ExamPaper(config=cfg, mcq=mcqs, short=short, programming=prog)


def test_paper_total_must_match_config():
    cfg = _full_exam_config()
    mcqs = [_good_mcq(id=f"m{i}") for i in range(18)]
    short = [_good_short(id=f"s{i}", marks=4) for i in range(6)]  # 24, not 28
    prog = [_good_prog()]
    with pytest.raises(ValidationError, match="Section SHORT"):
        ExamPaper(config=cfg, mcq=mcqs, short=short, programming=prog)


def test_paper_rejects_section_not_in_config():
    """Demo config has only MCQ + SHORT — including a programming question must fail."""
    cfg = ExamConfig(
        course_name="demo", total_marks=25, duration_minutes=30,
        sections=[
            SectionSpec(name="MCQ", count=5, marks_per_question=4),
            SectionSpec(name="SHORT", count=1, marks_per_question=5),
        ],
        topics=[TopicSpec(id=1, name="t", priority="high")],
    )
    mcqs = [_good_mcq(id=f"m{i}", topic_id=1) for i in range(5)]
    short = [_good_short(id="s1", topic_id=1, marks=5)]
    prog = [_good_prog()]
    with pytest.raises(ValidationError, match="config does not declare a PROGRAMMING section"):
        ExamPaper(config=cfg, mcq=mcqs, short=short, programming=prog)


def test_paper_valid_full_exam_shape():
    cfg = _full_exam_config()
    mcqs = [_good_mcq(id=f"m{i}") for i in range(18)]
    short_marks = [5, 5, 5, 5, 4, 4]
    short = [_good_short(id=f"s{i}", marks=m) for i, m in enumerate(short_marks)]
    prog = [_good_prog()]
    paper = ExamPaper(config=cfg, mcq=mcqs, short=short, programming=prog)
    assert sum(q.marks for q in paper.mcq + paper.short + paper.programming) == 120
