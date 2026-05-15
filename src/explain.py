"""Post-answer explanation layer — pure assembly, no LLM.

After every grade, surface to the student:
  1. The Question's own `explanation` field.
  2. A pointer back to the source topic (via `course.topic(id)`).
  3. For MCQ wrong answers, the `distractor_reason` for the option picked.
  4. For SHORT/PROGRAMMING, the rubric or bug-location info.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .config import Course
from .grader import GradeResult
from .schemas import Question


@dataclass
class Explanation:
    correct: bool
    score: float
    max_score: int
    explanation: str
    topic_pointer: str
    why_wrong: str | None = None
    reference_answer: str | None = None
    rubric: list[str] | None = field(default=None)
    bug_location: str | None = None

    def to_text(self) -> str:
        head = "✓ Correct" if self.correct else "✗ Incorrect"
        lines = [
            f"{head}  ({self.score}/{self.max_score})",
            "",
            self.explanation,
            "",
            self.topic_pointer,
        ]
        if not self.correct:
            if self.reference_answer:
                lines += ["", f"Reference answer: {self.reference_answer}"]
            if self.why_wrong:
                lines += ["", f"Why your answer was wrong: {self.why_wrong}"]
            if self.rubric:
                lines += ["", "Rubric:"]
                lines += [f"  - {b}" for b in self.rubric]
            if self.bug_location:
                lines += ["", f"Bug location: {self.bug_location}"]
        return "\n".join(lines)


def explain(question: Question, grade: GradeResult, course: Course) -> Explanation:
    topic_pointer = _topic_pointer(course, question.topic_id)
    why_wrong: str | None = None
    reference_answer: str | None = None
    rubric = None
    bug_location = None

    if not grade.correct:
        reference_answer = question.reference_answer
        if question.section == "MCQ":
            why_wrong = grade.distractor_reason
            if why_wrong is None and grade.chosen_label is not None:
                why_wrong = (
                    f"You picked {grade.chosen_label!r}, which is not the "
                    f"correct option for this concept."
                )
        elif question.section == "SHORT":
            why_wrong = grade.feedback
            rubric = question.rubric
        elif question.section == "PROGRAMMING":
            why_wrong = grade.feedback
            bug_location = question.bug_location

    return Explanation(
        correct=grade.correct,
        score=grade.score,
        max_score=grade.max_score,
        explanation=question.explanation,
        topic_pointer=topic_pointer,
        why_wrong=why_wrong,
        reference_answer=reference_answer,
        rubric=rubric,
        bug_location=bug_location,
    )


def _topic_pointer(course: Course, topic_id: int) -> str:
    try:
        t = course.topic(topic_id)
    except KeyError:
        return f"Topic {topic_id} (unknown in course {course.config.course_name!r})"
    return f"See Topic {t.id} — {t.name} (priority: {t.priority.upper()})."
