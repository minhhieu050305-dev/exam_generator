"""Shared pytest fixtures.

`demo_course` is the public smoke-test dataset and should always exist.
`imported_course` is the user's private imported dataset; tests using it are
skipped in environments where `user_data/imported-course/` is absent (e.g.
fresh clones).
"""
from __future__ import annotations

from pathlib import Path

import pytest

from src.config import Course

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEMO_DIR = PROJECT_ROOT / "examples" / "demo"
IMPORTED_COURSE_DIR = PROJECT_ROOT / "user_data" / "imported-course"


@pytest.fixture(scope="session")
def demo_course() -> Course:
    return Course.load(DEMO_DIR)


@pytest.fixture(scope="session")
def imported_course() -> Course:
    if not (IMPORTED_COURSE_DIR / "exam_config.yaml").is_file():
        pytest.skip("imported course not available in this checkout")
    return Course.load(IMPORTED_COURSE_DIR)
