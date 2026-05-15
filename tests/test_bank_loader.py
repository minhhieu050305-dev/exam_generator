"""Verify question_bank.json is well-formed for both demo and (when present)
the user's private imported course."""
from __future__ import annotations

from src.config import Course


def test_demo_bank_has_entries(demo_course: Course):
    bank = demo_course.bank()
    assert len(bank) >= 5


def test_demo_bank_covers_every_topic(demo_course: Course):
    bank = demo_course.bank()
    topic_ids = {e["topic_id"] for e in bank}
    expected = {t.id for t in demo_course.config.topics}
    missing = expected - topic_ids
    assert not missing, f"demo bank missing topics: {sorted(missing)}"


def test_demo_every_entry_has_canonical_answer(demo_course: Course):
    missing = [e["id"] for e in demo_course.bank() if not e["canonical_answer"]]
    assert not missing


def test_demo_bank_ids_unique(demo_course: Course):
    ids = [e["id"] for e in demo_course.bank()]
    assert len(ids) == len(set(ids))


# --- Imported-course properties (skipped when the private course is absent)

def test_imported_course_bank_has_at_least_100_questions(imported_course: Course):
    assert len(imported_course.bank()) >= 100


def test_imported_course_covers_all_25_topics(imported_course: Course):
    topic_ids = {e["topic_id"] for e in imported_course.bank()}
    assert topic_ids == set(range(1, 26))


def test_imported_course_priority_high_count_matches_bangs(imported_course: Course):
    high = [e for e in imported_course.bank() if e["priority"] == "high"]
    assert len(high) == 79


def test_imported_course_every_entry_has_canonical_answer(imported_course: Course):
    missing = [e["id"] for e in imported_course.bank() if not e["canonical_answer"]]
    assert not missing


def test_imported_course_one_liners_present(imported_course: Course):
    rows = imported_course.one_liners()
    assert len(rows) >= 20
    assert all("concept" in r and "answer" in r for r in rows)
