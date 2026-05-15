"""Document-derived seed dispatch (Phase 3).

Verifies:
  * `_is_from_document` and `_document_source_label` helpers
  * generate() routes document-derived seeds through MCQ_FROM_CONTENT /
    SHORT_FROM_CONTENT instead of MCQ_REPHRASE / SHORT_REPHRASE
  * Generated explanations carry a `(Source: <filename>)` suffix
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from src.config import Course
from src.generator import (
    FakeLLM,
    _annotate_explanation_with_source,
    _document_source_label,
    _is_from_document,
    generate,
)
from src.schemas import Question

# Same MCQ_RESPONSE shape the existing tests use — the dispatch test only
# cares about WHICH user prompt is sent, not what the LLM returns.
MCQ_RESPONSE = {
    "prompt": "Which statement about the passage is correct?",
    "options": [
        {"label": "A", "text": "Correct option",   "is_correct": True,
         "distractor_reason": None},
        {"label": "B", "text": "Distractor one",    "is_correct": False,
         "distractor_reason": "Misreads paragraph one."},
        {"label": "C", "text": "Distractor two",    "is_correct": False,
         "distractor_reason": "Confuses two related ideas."},
        {"label": "D", "text": "Distractor three",  "is_correct": False,
         "distractor_reason": "Inverts the cause-and-effect."},
    ],
    "explanation": "Tests reading comprehension of the passage.",
}

SHORT_RESPONSE = {
    "prompt": "Explain the key idea in the passage.",
    "reference_answer": "Three-sentence model answer grounded in the passage. "
                        "Restating the main idea, naming the supporting detail, "
                        "and tying it back to the topic.",
    "rubric": ["names main idea", "cites supporting detail",
               "explains relationship", "uses passage vocabulary",
               "avoids invented facts"],
    "explanation": "Tests whether the student can extract the main concept.",
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
class TestIsFromDocument:
    def test_doc_prefix_detected(self):
        assert _is_from_document({"id": "DOC-T1-Q1-abc123"})

    def test_normal_seed_not_flagged(self):
        assert not _is_from_document({"id": "T1-Q1"})

    def test_missing_id_safe(self):
        assert not _is_from_document({})
        assert not _is_from_document({"id": None})


class TestDocumentSourceLabel:
    def test_first_tag_used(self):
        seed = {"id": "DOC-T1-Q1-abc", "tags": ["lecture", "from_doc"]}
        assert _document_source_label(seed) == "lecture"

    def test_no_tags_fallback(self):
        seed = {"id": "DOC-T1-Q1-abc"}
        assert _document_source_label(seed) == "uploaded document"

    def test_empty_tag_skipped(self):
        seed = {"id": "DOC-T1-Q1-abc", "tags": ["", "  ", "real_name"]}
        assert _document_source_label(seed) == "real_name"


class TestAnnotateExplanation:
    def _make_q(self, explanation: str = "Original explanation.") -> Question:
        return Question(
            id="Q1", section="MCQ", topic_id=1, prompt="P",
            reference_answer="A", marks=4, explanation=explanation,
            options=[
                {"label": "A", "text": "ok", "is_correct": True, "distractor_reason": None},
                {"label": "B", "text": "x",  "is_correct": False, "distractor_reason": "r1"},
                {"label": "C", "text": "y",  "is_correct": False, "distractor_reason": "r2"},
                {"label": "D", "text": "z",  "is_correct": False, "distractor_reason": "r3"},
            ],
        )

    def test_doc_seed_appends_source(self):
        q = self._make_q()
        out = _annotate_explanation_with_source(q, {"id": "DOC-T1-Q1-abc", "tags": ["paper"]})
        assert out.explanation.endswith("(Source: paper)")

    def test_normal_seed_unchanged(self):
        q = self._make_q()
        out = _annotate_explanation_with_source(q, {"id": "T1-Q1"})
        assert out.explanation == q.explanation

    def test_idempotent(self):
        q = self._make_q()
        once = _annotate_explanation_with_source(q, {"id": "DOC-T1-Q1-abc", "tags": ["paper"]})
        twice = _annotate_explanation_with_source(once, {"id": "DOC-T1-Q1-abc", "tags": ["paper"]})
        # Annotation appears exactly once.
        assert twice.explanation.count("(Source: paper)") == 1


# ---------------------------------------------------------------------------
# Integration: synthetic course with both a normal seed and a DOC seed
# ---------------------------------------------------------------------------
@pytest.fixture
def mixed_course(tmp_path: Path) -> Course:
    config = {
        "course_name": "Test Course",
        "total_marks": 8,
        "duration_minutes": 30,
        "sections": [
            {"name": "MCQ",   "count": 1, "marks_per_question": 4},
            {"name": "SHORT", "count": 1, "marks_per_question": 4},
        ],
        "topics": [{"id": 1, "name": "Topic A", "priority": "high"}],
    }
    bank = [
        # Curated seed — should go through MCQ_REPHRASE.
        {
            "id": "T1-Q1", "topic_id": 1, "topic_name": "Topic A",
            "priority": "high",
            "question": "What is concept X?",
            "canonical_answer": "Concept X is a foundational idea.",
            "tags": [],
        },
        # Document-derived seed — should go through MCQ_FROM_CONTENT.
        {
            "id": "DOC-T1-Q2-abc123", "topic_id": 1, "topic_name": "Topic A",
            "priority": "normal",
            "question": "Explain the key concept conveyed in this passage from lecture.pdf.",
            "canonical_answer": "Backpropagation propagates gradients backward through "
                                "the layers of a neural network using the chain rule.",
            "tags": ["lecture"],
        },
    ]
    (tmp_path / "exam_config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    (tmp_path / "question_bank.json").write_text(json.dumps(bank), encoding="utf-8")
    return Course.load(tmp_path)


def test_normal_seed_uses_rephrase_prompt(mixed_course: Course):
    fake = FakeLLM(MCQ_RESPONSE)
    generate(course=mixed_course, seed_id="T1-Q1", section="MCQ",
             mode="rephrase", marks=4, llm=fake, verify=False)
    assert fake.calls, "FakeLLM did not record a call"
    user = fake.calls[0]["user"]
    assert "seed_question:" in user
    assert "canonical_answer:" in user
    # The from-content marker should NOT appear:
    assert "passage:" not in user.lower() or "canonical_answer:" in user


def test_doc_seed_routes_to_from_content_mcq(mixed_course: Course):
    fake = FakeLLM(MCQ_RESPONSE)
    q = generate(course=mixed_course, seed_id="DOC-T1-Q2-abc123",
                 section="MCQ", mode="rephrase", marks=4,
                 llm=fake, verify=False)
    user = fake.calls[0]["user"]
    assert "source_file: lecture" in user
    assert "passage:" in user
    # The seed_question/canonical_answer framing of MCQ_REPHRASE must NOT
    # appear — we should be on the from-content path.
    assert "seed_question:" not in user
    assert "canonical_answer:" not in user
    assert q.explanation.endswith("(Source: lecture)")


def test_doc_seed_routes_to_from_content_short(mixed_course: Course):
    fake = FakeLLM(SHORT_RESPONSE)
    q = generate(course=mixed_course, seed_id="DOC-T1-Q2-abc123",
                 section="SHORT", mode="rephrase", marks=4,
                 llm=fake, verify=False)
    user = fake.calls[0]["user"]
    assert "source_file: lecture" in user
    assert "passage:" in user
    assert q.explanation.endswith("(Source: lecture)")


def test_doc_seed_synthesise_also_uses_from_content(mixed_course: Course):
    """Synthesise on a document seed has no meaningful 'different angle' —
    the passage IS the reference. Route through MCQ_FROM_CONTENT, not
    MCQ_SYNTHESISE."""
    fake = FakeLLM(MCQ_RESPONSE)
    generate(course=mixed_course, seed_id="DOC-T1-Q2-abc123",
             section="MCQ", mode="synthesise", marks=4,
             llm=fake, verify=False)
    user = fake.calls[0]["user"]
    assert "passage:" in user
    # MCQ_SYNTHESISE has "concept_summary" — ensure we did NOT take that path.
    assert "concept_summary:" not in user
