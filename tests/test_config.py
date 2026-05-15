"""Config-loading invariants. Run against the demo course so they always pass."""
from __future__ import annotations

import pytest
from pydantic import ValidationError

from src.config import Course, ExamConfig, SectionSpec, TopicSpec
from src.defaults import load_default_exam_config


def test_demo_config_loads(demo_course: Course):
    cfg = demo_course.config
    assert cfg.course_name
    assert cfg.total_marks > 0
    assert len(cfg.sections) >= 1
    assert len(cfg.topics) >= 1


def test_demo_section_marks_sum_to_total(demo_course: Course):
    cfg = demo_course.config
    section_total = sum(s.section_marks() for s in cfg.sections)
    assert section_total == cfg.total_marks


def test_demo_topic_ids_are_unique(demo_course: Course):
    ids = [t.id for t in demo_course.config.topics]
    assert len(ids) == len(set(ids))


def test_topic_lookup_returns_correct_spec(demo_course: Course):
    t = demo_course.topic(1)
    assert isinstance(t, TopicSpec)
    assert t.id == 1


def test_topic_lookup_unknown_id_raises_clean(demo_course: Course):
    with pytest.raises(KeyError, match="Topic id 999"):
        demo_course.topic(999)


def test_examconfig_section_marks_mismatch_rejected():
    """Section marks must sum to total_marks."""
    bad = {
        "course_name": "x", "total_marks": 100, "duration_minutes": 60,
        "sections": [{"name": "MCQ", "count": 5, "marks_per_question": 4}],  # sums to 20
        "topics": [{"id": 1, "name": "t", "priority": "low"}],
    }
    with pytest.raises(ValidationError, match="sum to 20"):
        ExamConfig(**bad)


def test_examconfig_duplicate_topic_id_rejected():
    bad = {
        "course_name": "x", "total_marks": 20, "duration_minutes": 60,
        "sections": [{"name": "MCQ", "count": 5, "marks_per_question": 4}],
        "topics": [
            {"id": 1, "name": "a", "priority": "high"},
            {"id": 1, "name": "b", "priority": "low"},
        ],
    }
    with pytest.raises(ValidationError, match="Duplicate topic ids"):
        ExamConfig(**bad)


def test_sectionspec_marks_list_length_must_match_count():
    with pytest.raises(ValidationError, match="entries but count is"):
        SectionSpec(name="SHORT", count=6, marks_per_question=[5, 5])


def test_sectionspec_per_question_marks_list():
    spec = SectionSpec(name="SHORT", count=6, marks_per_question=[5, 5, 5, 5, 4, 4])
    assert spec.per_question_marks() == [5, 5, 5, 5, 4, 4]
    assert spec.section_marks() == 28


def test_default_deep_learning_upload_config_matches_exam_format():
    cfg = ExamConfig(**load_default_exam_config("deep_learning"))
    assert cfg.total_marks == 120
    assert cfg.duration_minutes == 120
    assert [(s.name, s.count, s.section_marks()) for s in cfg.sections] == [
        ("MCQ", 18, 72),
        ("SHORT", 6, 28),
        ("PROGRAMMING", 1, 20),
    ]
    assert cfg.section("SHORT").per_question_marks() == [5, 5, 5, 5, 4, 4]
