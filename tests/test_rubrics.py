"""Catch the 'forgot to rerun build_rubrics' drift case."""
from __future__ import annotations

import json
from pathlib import Path

from scripts.build_rubrics import build_rubrics, is_short_eligible
from src.config import Course
from src.generator import FakeLLM

FAKE_RUBRIC = {
    "rubric": [
        "names the core concept",
        "explains the mechanism",
        "gives one example",
        "notes a common pitfall",
        "any tangentially relevant nuance",
    ]
}


def test_build_rubrics_covers_every_short_eligible_entry(demo_course: Course, tmp_path: Path):
    eligible = [e["id"] for e in demo_course.bank() if is_short_eligible(e)]
    assert eligible, "no SHORT-eligible entries in demo bank"

    out = tmp_path / "rubrics.json"
    build_rubrics(demo_course, FakeLLM(FAKE_RUBRIC), out_path=out, verbose=False)

    saved = json.loads(out.read_text(encoding="utf-8"))
    missing = [qid for qid in eligible if qid not in saved]
    assert not missing, f"build_rubrics missed: {missing[:5]}..."

    for qid, rubric in saved.items():
        assert isinstance(rubric, list) and rubric
        assert all(isinstance(b, str) for b in rubric)


def test_build_rubrics_skips_already_cached(demo_course: Course, tmp_path: Path):
    eligible = [e["id"] for e in demo_course.bank() if is_short_eligible(e)]
    pre_existing = {eligible[0]: ["already cached"]}

    fake = FakeLLM(FAKE_RUBRIC)
    out = tmp_path / "rubrics.json"
    build_rubrics(demo_course, fake, out_path=out, existing=pre_existing, verbose=False)

    assert len(fake.calls) == len(eligible) - 1
    saved = json.loads(out.read_text(encoding="utf-8"))
    assert saved[eligible[0]] == ["already cached"]
