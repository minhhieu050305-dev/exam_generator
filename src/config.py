"""Per-course configuration + a `Course` handle for accessing its data.

A "course" is a directory containing:
    exam_config.yaml      - shape of the paper (sections, topics, marks)
    question_bank.json    - seed questions
    rubrics.json          - cached SHORT rubrics (optional, built by scripts/)
    one_liners.json       - cheat-sheet concept→answer rows (optional)

The framework treats course directories as plug-in data sources, so the
public repo can ship `examples/demo/` while the user keeps their real
course material in `user_data/<name>/` (gitignored).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, ValidationError, model_validator

Priority = Literal["high", "med", "low"]
_PRIORITY_WEIGHTS: dict[Priority, int] = {"high": 3, "med": 2, "low": 1}


class TopicSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: int
    name: str
    priority: Priority

    @property
    def weight(self) -> int:
        return _PRIORITY_WEIGHTS[self.priority]


class SectionSpec(BaseModel):
    """One exam section.

    Specify either (count + marks_per_question) OR total_marks. If
    `marks_per_question` is a list, its length must equal `count` and the
    list gives the per-question marks distribution (e.g. [5,5,5,5,4,4]).
    """

    model_config = ConfigDict(extra="forbid")

    name: str  # "MCQ" | "SHORT" | "PROGRAMMING" — matches Question.section
    count: int | None = None
    total_marks: int | None = None
    marks_per_question: int | list[int] | None = None

    @model_validator(mode="after")
    def _validate(self) -> "SectionSpec":
        if self.marks_per_question is None and self.total_marks is None:
            raise ValueError(
                f"Section {self.name!r}: must set marks_per_question or total_marks"
            )
        if isinstance(self.marks_per_question, list):
            if self.count is None:
                raise ValueError(
                    f"Section {self.name!r}: marks_per_question list requires `count`"
                )
            if len(self.marks_per_question) != self.count:
                raise ValueError(
                    f"Section {self.name!r}: marks_per_question list has "
                    f"{len(self.marks_per_question)} entries but count is {self.count}"
                )
        return self

    def section_marks(self) -> int:
        if self.total_marks is not None:
            return self.total_marks
        if isinstance(self.marks_per_question, list):
            return sum(self.marks_per_question)
        if isinstance(self.marks_per_question, int) and self.count is not None:
            return self.count * self.marks_per_question
        raise ValueError(f"Section {self.name!r}: cannot compute total marks")

    def per_question_marks(self) -> list[int]:
        """Marks each question in this section is worth. Length == count."""
        if isinstance(self.marks_per_question, list):
            return list(self.marks_per_question)
        if isinstance(self.marks_per_question, int) and self.count is not None:
            return [self.marks_per_question] * self.count
        if self.total_marks is not None and self.count is not None:
            # Even split with remainder on the last question.
            base = self.total_marks // self.count
            out = [base] * self.count
            out[-1] += self.total_marks - sum(out)
            return out
        raise ValueError(f"Section {self.name!r}: cannot derive per-question marks")


class ExamConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    course_name: str
    total_marks: int
    duration_minutes: int
    sections: list[SectionSpec]
    topics: list[TopicSpec]

    @model_validator(mode="after")
    def _validate(self) -> "ExamConfig":
        section_total = sum(s.section_marks() for s in self.sections)
        if section_total != self.total_marks:
            raise ValueError(
                f"Section marks sum to {section_total} but total_marks is "
                f"{self.total_marks}. Adjust either side so they agree."
            )
        ids = [t.id for t in self.topics]
        if len(ids) != len(set(ids)):
            dupes = sorted({i for i in ids if ids.count(i) > 1})
            raise ValueError(f"Duplicate topic ids: {dupes}")
        names = [s.name for s in self.sections]
        if len(names) != len(set(names)):
            raise ValueError(f"Duplicate section names: {names}")
        return self

    def section(self, name: str) -> SectionSpec:
        for s in self.sections:
            if s.name == name:
                return s
        raise KeyError(
            f"Section {name!r} not in config. Sections: {[s.name for s in self.sections]}"
        )


# ---------------------------------------------------------------------------
# Bank-entry schema — every entry validated before reaching an LLM
# ---------------------------------------------------------------------------
class BankEntry(BaseModel):
    """One row of question_bank.json.

    Phase D requirement: every entry validated against this schema BEFORE
    any prompt construction so a malformed entry never reaches the LLM.
    `extra="forbid"` rejects anything not in this shape — including a
    bank entry that tries to smuggle a `system_prompt_override` field.

    Phase E4 added `latex` — when true, the web UI runs the prompt text
    through KaTeX so `$\\sigma(x)$` and `$$\\text{softmax}(x)=...$$`
    render as proper math instead of literal backslashes.
    """

    model_config = ConfigDict(extra="forbid")

    id: str
    topic_id: int
    topic_name: str
    priority: str           # "high" | "normal" — loosely typed for bank-loader output
    question: str
    canonical_answer: str | None = None
    tags: list[str] = []
    latex: bool = False

    @model_validator(mode="after")
    def _bound_lengths(self) -> "BankEntry":
        if len(self.question) > 10_000:
            raise ValueError(f"question too long ({len(self.question)} chars; max 10000)")
        if self.canonical_answer and len(self.canonical_answer) > 10_000:
            raise ValueError(
                f"canonical_answer too long ({len(self.canonical_answer)} chars; max 10000)"
            )
        if self.priority not in ("high", "normal"):
            raise ValueError(f"priority must be 'high' or 'normal', got {self.priority!r}")
        return self


def validate_bank(entries: list[dict], source: str = "<bank>") -> list[dict]:
    """Validate every entry against `BankEntry`. Reject the whole file on
    the first failure with a line-pointer error message.

    Returns the entries unchanged (still a `list[dict]` so existing
    consumers don't need to update). The validation pass is the defence
    — what comes out is the same shape we trust to feed into a prompt.
    """
    for i, entry in enumerate(entries):
        try:
            BankEntry(**entry)
        except ValidationError as e:
            qid = (entry or {}).get("id", "<unknown>") if isinstance(entry, dict) else "<not-a-dict>"
            # Surface the failing entry index + id + pydantic's full message.
            raise ValueError(
                f"Invalid bank entry at index {i} (id={qid!r}) in {source}:\n{e}"
            ) from None
    return entries


# ---------------------------------------------------------------------------
# Course handle
# ---------------------------------------------------------------------------
@dataclass
class Course:
    """Bundle of {path, parsed config, lazy data accessors} for one course.

    Construct via `Course.load(path)`. All data-loading helpers cache once,
    so repeated `course.bank()` / `course.rubrics()` calls are cheap.
    """

    path: Path
    config: ExamConfig
    _topics_by_id: dict[int, TopicSpec] = field(init=False, repr=False)
    _bank: list[dict] | None = field(init=False, default=None, repr=False)
    _rubrics: dict[str, list[str]] | None = field(init=False, default=None, repr=False)
    _one_liners: list[dict] | None = field(init=False, default=None, repr=False)

    def __post_init__(self) -> None:
        self._topics_by_id = {t.id: t for t in self.config.topics}

    # --- loading -------------------------------------------------------
    @classmethod
    def load(cls, path: Path | str) -> "Course":
        p = Path(path).expanduser().resolve()
        if not p.is_dir():
            raise FileNotFoundError(f"Course directory not found: {p}")
        cfg_path = p / "exam_config.yaml"
        if not cfg_path.is_file():
            raise FileNotFoundError(
                f"exam_config.yaml not found in {p}. "
                f"Create one or scaffold via `python -m cli.init_course --name <name>`."
            )
        with cfg_path.open(encoding="utf-8") as f:
            raw = yaml.safe_load(f)
        config = ExamConfig(**raw)
        return cls(path=p, config=config)

    # --- data accessors -----------------------------------------------
    def bank(self) -> list[dict]:
        if self._bank is None:
            bank_path = self.path / "question_bank.json"
            if not bank_path.is_file():
                raise FileNotFoundError(
                    f"question_bank.json missing in {self.path}. "
                    f"Run scripts/build_bank.py or populate manually."
                )
            with bank_path.open(encoding="utf-8") as f:
                raw = json.load(f)
            if not isinstance(raw, list):
                raise ValueError(
                    f"{bank_path}: top-level must be a JSON array of entries"
                )
            # Phase D: every entry validated before reaching an LLM call.
            self._bank = validate_bank(raw, source=str(bank_path))
        return self._bank

    def rubrics(self) -> dict[str, list[str]]:
        if self._rubrics is None:
            rpath = self.path / "rubrics.json"
            if rpath.is_file():
                with rpath.open(encoding="utf-8") as f:
                    self._rubrics = json.load(f)
            else:
                self._rubrics = {}
        return self._rubrics

    def one_liners(self) -> list[dict]:
        if self._one_liners is None:
            opath = self.path / "one_liners.json"
            if opath.is_file():
                with opath.open(encoding="utf-8") as f:
                    self._one_liners = json.load(f)
            else:
                self._one_liners = []
        return self._one_liners

    # --- topic ergonomics ---------------------------------------------
    def topic(self, topic_id: int) -> TopicSpec:
        """Return the TopicSpec for `topic_id`. Raises with a clean message
        if the id isn't in the config — every caller goes through this so
        we never silently fall back to a stale default."""
        try:
            return self._topics_by_id[topic_id]
        except KeyError:
            available = sorted(self._topics_by_id)
            raise KeyError(
                f"Topic id {topic_id} not in course {self.config.course_name!r}. "
                f"Available: {available}"
            ) from None

    @property
    def topics(self) -> list[TopicSpec]:
        return list(self.config.topics)
