"""Score a student's answer for any question section.

  * grade_mcq         — pure label equality (no LLM)
  * grade_short       — LLM compares against reference + rubric (rubric
                         lookup goes: question.rubric -> course rubrics
                         cache -> generic 1-bullet fallback)
  * grade_programming — LLM checks bug location + proposed fix
"""
from __future__ import annotations

from pydantic import BaseModel, ConfigDict, model_validator

from . import prompts
from .config import Course
from .generator import LLMClient, MODEL_VARIATION
from .schemas import Question

GENERIC_RUBRIC = ["Cover the main concept named in the canonical answer"]


class GradeResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question_id: str
    section: str
    score: float
    max_score: int
    correct: bool
    feedback: str
    chosen_label: str | None = None
    distractor_reason: str | None = None

    @model_validator(mode="after")
    def _validate_scores(self) -> "GradeResult":
        if self.score < 0 or self.score > self.max_score:
            raise ValueError(f"score {self.score} outside 0..{self.max_score}")
        return self


def _rubric_for(question: Question, course: Course | None) -> list[str]:
    """Resolution order: model output -> course rubrics cache -> generic."""
    if question.rubric:
        return question.rubric
    if course is not None and question.source_seed_id:
        cached = course.rubrics().get(question.source_seed_id)
        if cached:
            return cached
    return GENERIC_RUBRIC


# ---------------------------------------------------------------------------
# MCQ — no LLM
# ---------------------------------------------------------------------------
def grade_mcq(question: Question, student_label: str) -> GradeResult:
    if question.section != "MCQ":
        raise ValueError(f"grade_mcq called on a {question.section} question")
    assert question.options is not None

    correct_opt = next(o for o in question.options if o.is_correct)
    chosen = next((o for o in question.options if o.label == student_label), None)

    if chosen is None:
        return GradeResult(
            question_id=question.id,
            section="MCQ",
            score=0,
            max_score=question.marks,
            correct=False,
            feedback=(
                f"No option labelled {student_label!r}. The correct answer "
                f"was {correct_opt.label}: {correct_opt.text}"
            ),
            chosen_label=student_label,
            distractor_reason=None,
        )

    if chosen.is_correct:
        return GradeResult(
            question_id=question.id,
            section="MCQ",
            score=question.marks,
            max_score=question.marks,
            correct=True,
            feedback=f"Correct. {question.explanation}",
            chosen_label=chosen.label,
            distractor_reason=None,
        )

    return GradeResult(
        question_id=question.id,
        section="MCQ",
        score=0,
        max_score=question.marks,
        correct=False,
        feedback=(
            f"Incorrect. You picked {chosen.label}: {chosen.text}. "
            f"The correct answer was {correct_opt.label}: {correct_opt.text}"
        ),
        chosen_label=chosen.label,
        distractor_reason=chosen.distractor_reason,
    )


# ---------------------------------------------------------------------------
# SHORT — LLM-graded
# ---------------------------------------------------------------------------
def grade_short(
    question: Question,
    student_answer: str,
    llm: LLMClient,
    course: Course | None = None,
) -> GradeResult:
    if question.section != "SHORT":
        raise ValueError(f"grade_short called on a {question.section} question")

    rubric = _rubric_for(question, course)
    rubric_text = "\n".join(f"  - {b}" for b in rubric)

    user = prompts.SHORT_GRADE_USER.format(
        question=question.prompt,
        reference_answer=question.reference_answer,
        rubric_text=rubric_text,
        marks=question.marks,
        student_answer=student_answer.strip() or "(blank)",
    )
    resp = llm.complete_json(
        system=prompts.SHORT_GRADE_SYSTEM, user=user,
        model=MODEL_VARIATION, task="short_grade",
    )
    return _result_from_grade_response(resp, question, section="SHORT")


# ---------------------------------------------------------------------------
# PROGRAMMING — LLM-graded
# ---------------------------------------------------------------------------
def grade_programming(
    question: Question,
    student_bug_location: str,
    student_fix: str,
    llm: LLMClient,
) -> GradeResult:
    if question.section != "PROGRAMMING":
        raise ValueError(f"grade_programming called on a {question.section} question")
    assert question.code and question.bug_location and question.bug_category

    user = prompts.PROGRAMMING_GRADE_USER.format(
        code=question.code,
        bug_location=question.bug_location,
        reference_answer=question.reference_answer,
        bug_category=question.bug_category,
        marks=question.marks,
        student_bug_location=student_bug_location.strip() or "(blank)",
        student_fix=student_fix.strip() or "(blank)",
    )
    resp = llm.complete_json(
        system=prompts.PROGRAMMING_GRADE_SYSTEM, user=user,
        model=MODEL_VARIATION, task="programming_grade",
    )
    return _result_from_grade_response(resp, question, section="PROGRAMMING")


def _result_from_grade_response(
    resp: dict, question: Question, section: str
) -> GradeResult:
    raw_score = float(resp.get("score", 0))
    score = max(0.0, min(raw_score, float(question.marks)))
    correct = score >= 0.8 * question.marks
    return GradeResult(
        question_id=question.id,
        section=section,
        score=score,
        max_score=question.marks,
        correct=correct,
        feedback=resp.get("feedback", "").strip() or "(no feedback)",
    )
