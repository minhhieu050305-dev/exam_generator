"""Discipline framing in prompt templates.

Replaces the previously-hardcoded 'a university Deep Learning course' with
a course-derived phrase. Default behaviour preserved for backward
compatibility with the demo bundles.
"""
from __future__ import annotations

from src import prompts


class TestFrameDiscipline:
    def test_default_returns_deep_learning(self):
        d, s = prompts.frame_discipline()
        assert "Deep Learning" in d
        assert "Deep Learning" in s

    def test_empty_string_returns_default(self):
        d, s = prompts.frame_discipline("")
        assert d == prompts.DEFAULT_DISCIPLINE
        assert s == prompts.DEFAULT_STUDENT

    def test_deep_learning_name_returns_default(self):
        d, s = prompts.frame_discipline("Deep Learning Foundations")
        assert d == prompts.DEFAULT_DISCIPLINE  # case-insensitive substring match

    def test_dsa_course_gets_dsa_framing(self):
        d, s = prompts.frame_discipline("Algorithms and Data Structures")
        assert "Algorithms and Data Structures" in d
        assert "Algorithms and Data Structures" in s
        assert "Deep Learning" not in d
        assert "Deep Learning" not in s

    def test_arbitrary_course_name(self):
        d, s = prompts.frame_discipline("Quantum Field Theory")
        assert "Quantum Field Theory" in d


class TestMcqSystem:
    def test_default_carries_deep_learning(self):
        text = prompts.mcq_system()
        assert "university Deep Learning course" in text

    def test_dsa_course_replaces_framing(self):
        text = prompts.mcq_system("Algorithms and Data Structures")
        assert "Deep Learning course" not in text
        assert "Algorithms and Data Structures" in text

    def test_module_constant_preserves_default(self):
        # MCQ_SYSTEM is a back-compat module-level constant — must always
        # carry the historical framing for any pre-Phase-2 code that
        # references it directly.
        assert "Deep Learning course" in prompts.MCQ_SYSTEM


class TestShortSystem:
    def test_default_carries_deep_learning(self):
        assert "Deep Learning course" in prompts.short_system()

    def test_dsa_course_replaces_framing(self):
        text = prompts.short_system("Algorithms and Data Structures")
        assert "Deep Learning" not in text
        assert "Algorithms and Data Structures" in text


class TestUserPromptFormatting:
    """MCQ_REPHRASE / MCQ_SYNTHESISE got new {student} / {discipline}
    placeholders. Make sure .format() still works with the full call shape."""

    def test_mcq_rephrase_format_with_student(self):
        out = prompts.MCQ_REPHRASE.format(
            topic_name="Trees",
            seed_question="<seed>Q</seed>",
            canonical_answer="<seed>A</seed>",
            student="a 2nd-year Algorithms student",
        )
        assert "a 2nd-year Algorithms student" in out
        assert "Trees" in out

    def test_mcq_synthesise_format_with_discipline(self):
        out = prompts.MCQ_SYNTHESISE.format(
            topic_name="Trees",
            seed_question="<seed>Q</seed>",
            one_liner="<seed>L</seed>",
            discipline="a university Algorithms course",
        )
        assert "a university Algorithms course" in out
        assert "Trees" in out
