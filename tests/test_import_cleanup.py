from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from src.generator import FakeLLM
from src.materialise import (
    _scale_default_to_available,
    clear_imported_course_dirs,
    materialise,
)


def _bank_entry(idx: int = 1) -> dict:
    return {
        "id": f"Q{idx}",
        "topic_id": 1,
        "topic_name": "Cleanup Topic",
        "priority": "normal",
        "question": f"Question {idx}?",
        "canonical_answer": f"Canonical answer {idx}.",
        "tags": [],
    }


def test_clear_imported_course_dirs_only_removes_generated_uploads(tmp_path: Path):
    user_data = tmp_path / "user_data"
    user_data.mkdir()

    removable = [
        user_data / "imported-course",
        user_data / "imported-course-2",
        user_data / ".import-leftover",
    ]
    preserved = [
        user_data / "imported-course-old",
        user_data / "my-real-course",
    ]
    for path in removable + preserved:
        path.mkdir()
        (path / "marker.txt").write_text(path.name, encoding="utf-8")

    removed = clear_imported_course_dirs(tmp_path, include_temporary=True)

    assert {p.name for p in removed} == {
        "imported-course",
        "imported-course-2",
        ".import-leftover",
    }
    for path in removable:
        assert not path.exists()
    for path in preserved:
        assert (path / "marker.txt").is_file()


def test_materialise_replaces_previous_imported_course(tmp_path: Path):
    old = tmp_path / "user_data" / "imported-course"
    old.mkdir(parents=True)
    (old / "marker.txt").write_text("old upload", encoding="utf-8")

    result = materialise(
        project_root=tmp_path,
        uploaded_bank=[_bank_entry()],
        uploaded_bank_filename="question_bank.json",
    )

    assert result.relative_path == "user_data/imported-course"
    assert not (result.path / "marker.txt").exists()
    assert not (tmp_path / "user_data" / "imported-course-2").exists()
    assert (result.path / "exam_config.yaml").is_file()
    assert (result.path / "question_bank.json").is_file()


def test_server_lifespan_clears_imports_on_startup_and_shutdown(
    tmp_path: Path, monkeypatch,
):
    import web.server as server

    user_data = tmp_path / "user_data"
    startup_leftover = user_data / "imported-course"
    startup_leftover.mkdir(parents=True)

    monkeypatch.setattr(server, "PROJECT_ROOT", tmp_path)
    server.set_llm(FakeLLM({"ok": True}))

    with TestClient(server.app):
        assert not startup_leftover.exists()
        shutdown_leftover = user_data / "imported-course"
        shutdown_leftover.mkdir()
        assert shutdown_leftover.exists()

    assert not shutdown_leftover.exists()


def test_default_scaling_drops_small_sections_when_content_is_tiny():
    config = {
        "course_name": "Tiny",
        "total_marks": 120,
        "duration_minutes": 120,
        "sections": [
            {"name": "MCQ", "count": 18, "marks_per_question": 4},
            {"name": "SHORT", "count": 6, "marks_per_question": [5, 5, 5, 5, 4, 4]},
            {"name": "PROGRAMMING", "count": 1, "marks_per_question": 20},
        ],
        "topics": [{"id": 1, "name": "General", "priority": "high"}],
    }

    scaled, count = _scale_default_to_available(config, available=1)

    assert count == 1
    assert scaled["sections"] == [
        {"name": "MCQ", "count": 1, "marks_per_question": 4},
    ]
    assert scaled["total_marks"] == 4
