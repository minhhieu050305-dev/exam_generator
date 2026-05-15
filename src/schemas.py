"""Pydantic v2 models for generated questions and full exam papers.

A `Question` is the unit the generator returns. `ExamPaper` bundles every
section's questions and validates against the course's `ExamConfig` —
counts and per-section marks must match what the config declares.
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, model_validator

from .config import ExamConfig

Section = Literal["MCQ", "SHORT", "PROGRAMMING"]


class MCQOption(BaseModel):
    model_config = ConfigDict(extra="forbid")

    label: str  # "A" | "B" | "C" | "D"
    text: str
    is_correct: bool
    distractor_reason: str | None = None  # required for distractors


class Question(BaseModel):
    """One exam question across any of the three sections."""

    model_config = ConfigDict(extra="forbid")

    id: str
    section: Section
    topic_id: int
    prompt: str
    reference_answer: str
    marks: int
    explanation: str
    source_seed_id: str | None = None
    generation_mode: str | None = None  # "replay" | "rephrase" | "synthesise" | "buggy_pytorch"

    # MCQ-specific
    options: list[MCQOption] | None = None

    # SHORT-specific
    rubric: list[str] | None = None

    # PROGRAMMING-specific
    code: str | None = None
    bug_location: str | None = None
    bug_category: str | None = None

    @model_validator(mode="after")
    def _validate_section_consistency(self) -> "Question":
        if self.section == "MCQ":
            if not self.options or len(self.options) != 4:
                got = 0 if not self.options else len(self.options)
                raise ValueError(f"MCQ must have exactly 4 options, got {got}")
            correct = sum(1 for o in self.options if o.is_correct)
            if correct != 1:
                raise ValueError(f"MCQ must have exactly 1 correct option, got {correct}")
            for o in self.options:
                if not o.is_correct and not o.distractor_reason:
                    raise ValueError(
                        f"Distractor option {o.label!r} must include distractor_reason"
                    )
            labels = {o.label for o in self.options}
            if labels != {"A", "B", "C", "D"}:
                raise ValueError(f"MCQ option labels must be A/B/C/D, got {sorted(labels)}")

        elif self.section == "PROGRAMMING":
            if not self.code:
                raise ValueError("Programming question must include `code`")
            if not self.bug_location:
                raise ValueError("Programming question must include `bug_location`")
            if not self.bug_category:
                raise ValueError("Programming question must include `bug_category`")

        return self


class ExamPaper(BaseModel):
    """A full paper bound to a course config.

    Section field names must match the lowercased section name in the
    config (e.g. SectionSpec.name="MCQ" -> ExamPaper.mcq). Sections the
    config does not declare may be present but must be empty.
    """

    model_config = ConfigDict(extra="forbid")

    config: ExamConfig
    mcq: list[Question] = []
    short: list[Question] = []
    programming: list[Question] = []
    seed: int | None = None

    @model_validator(mode="after")
    def _validate_against_config(self) -> "ExamPaper":
        configured_names = {s.name for s in self.config.sections}

        # Every populated section must be declared in config.
        for name in ("MCQ", "SHORT", "PROGRAMMING"):
            qs = getattr(self, name.lower())
            if qs and name not in configured_names:
                raise ValueError(
                    f"Paper has {len(qs)} {name} questions but config does not declare a {name} section"
                )

        # Every config section must be the right shape.
        for spec in self.config.sections:
            qs: list[Question] = getattr(self, spec.name.lower(), None)
            if qs is None:
                raise ValueError(
                    f"Config declares section {spec.name!r} but ExamPaper has no matching field"
                )
            if spec.count is not None and len(qs) != spec.count:
                raise ValueError(
                    f"Section {spec.name}: expected {spec.count} questions, got {len(qs)}"
                )
            section_marks = sum(q.marks for q in qs)
            if section_marks != spec.section_marks():
                raise ValueError(
                    f"Section {spec.name}: marks total {section_marks}, "
                    f"expected {spec.section_marks()}"
                )
            for q in qs:
                if q.section != spec.name:
                    raise ValueError(
                        f"Question {q.id} in {spec.name.lower()} list has section {q.section!r}"
                    )

        # Whole-paper total.
        total = sum(q.marks for q in self.mcq + self.short + self.programming)
        if total != self.config.total_marks:
            raise ValueError(
                f"Paper totals {total} marks, config.total_marks is {self.config.total_marks}"
            )
        return self
