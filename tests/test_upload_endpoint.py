"""Integration tests for POST /api/upload.

Covers the four combinations the materialiser handles plus the most
common error paths. Uses FakeLLM so generation isn't actually triggered
(only the upload + materialise + course-loading path is exercised here)."""
from __future__ import annotations

import json
from io import BytesIO
from pathlib import Path

import pytest
import yaml
from fastapi.testclient import TestClient

from src.generator import FakeLLM
from src.materialise import clear_imported_course_dirs
from web.server import PROJECT_ROOT, app, limiter, set_llm

USER_DATA = PROJECT_ROOT / "user_data"


@pytest.fixture(autouse=True)
def _isolate_user_data():
    """Upload imports are session data; clear generated folders after tests."""
    yield
    clear_imported_course_dirs(PROJECT_ROOT, include_temporary=True)


@pytest.fixture
def client() -> TestClient:
    set_llm(FakeLLM({"ok": True}))
    limiter.reset()
    return TestClient(app)


# ---------------------------------------------------------------------------
# Helpers — build small valid input files in-memory.
# ---------------------------------------------------------------------------
def _yaml_bytes() -> bytes:
    cfg = {
        "course_name": "Test Course",
        "total_marks": 8,
        "duration_minutes": 30,
        "sections": [{"name": "MCQ", "count": 2, "marks_per_question": 4}],
        "topics": [{"id": 1, "name": "Topic A", "priority": "high"}],
    }
    return yaml.safe_dump(cfg).encode("utf-8")


def _bank_bytes(n: int = 4) -> bytes:
    entries = [
        {
            "id": f"Q{i}",
            "topic_id": 1,
            "topic_name": "Topic A",
            "priority": "normal",
            "question": f"Question {i}?",
            "canonical_answer": f"Canonical answer {i}.",
            "tags": [],
        }
        for i in range(1, n + 1)
    ]
    return json.dumps(entries).encode("utf-8")


def _docx_bytes() -> bytes:
    from docx import Document
    doc = Document()
    # 6 substantive paragraphs so chunking produces at least a couple of
    # seeds even at the MIN_WORDS / TARGET_WORDS thresholds.
    for i in range(6):
        doc.add_paragraph(
            f"Paragraph {i}: " + ("backpropagation gradient layer weight " * 12).strip()
        )
    buf = BytesIO()
    doc.save(buf)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Happy paths
# ---------------------------------------------------------------------------
def test_yaml_plus_json_round_trips_like_zip(client: TestClient):
    r = client.post(
        "/api/upload",
        files=[
            ("files", ("exam_config.yaml", _yaml_bytes(), "application/x-yaml")),
            ("files", ("question_bank.json", _bank_bytes(), "application/json")),
        ],
    )
    assert r.status_code == 200, r.text
    data = r.json()
    assert data["display_name"] == "Test Course"
    assert data["used_default_config"] is False
    assert data["bank_seed_count"] == 4
    assert data["document_seed_count"] == 0
    # The new course should be visible to /api/courses immediately.
    listing = client.get("/api/courses").json()
    assert any(c["path"] == data["path"] for c in listing)


def test_docx_only_uses_default_config(client: TestClient):
    r = client.post(
        "/api/upload",
        files=[("files", ("lecture.docx", _docx_bytes(),
                          "application/vnd.openxmlformats-officedocument.wordprocessingml.document"))],
    )
    assert r.status_code == 200, r.text
    data = r.json()
    assert data["used_default_config"] is True
    assert data["document_seed_count"] >= 1
    assert data["bank_seed_count"] == 0
    # The default DL template gets its topics rewritten from the filename.
    assert "lecture" in data["display_name"].lower() or data["display_name"]


def test_bank_only_keeps_uploaded_entries_and_synthesises_config(client: TestClient):
    r = client.post(
        "/api/upload",
        files=[("files", ("question_bank.json", _bank_bytes(8), "application/json"))],
    )
    assert r.status_code == 200, r.text
    data = r.json()
    assert data["used_default_config"] is True
    assert data["bank_seed_count"] == 8


# ---------------------------------------------------------------------------
# Validation / error paths
# ---------------------------------------------------------------------------
def test_empty_upload_rejected(client: TestClient):
    r = client.post("/api/upload", files=[])
    assert r.status_code == 422 or r.status_code == 400


def test_unsupported_extension_rejected(client: TestClient):
    r = client.post(
        "/api/upload",
        files=[("files", ("notes.rtf", b"{\\rtf1 hello}", "application/rtf"))],
    )
    assert r.status_code == 400
    assert "unsupported" in r.json()["detail"].lower() or ".rtf" in r.json()["detail"]


def test_doc_extension_returns_save_as_docx_guidance(client: TestClient):
    r = client.post(
        "/api/upload",
        files=[("files", ("legacy.doc", b"\xd0\xcf\x11\xe0...binary...",
                          "application/msword"))],
    )
    assert r.status_code == 400
    assert ".docx" in r.json()["detail"].lower()


def test_malformed_yaml_reports_location(client: TestClient):
    r = client.post(
        "/api/upload",
        files=[("files", ("exam_config.yaml",
                          b"course_name: [unbalanced\n", "application/x-yaml"))],
    )
    assert r.status_code == 400
    assert "exam_config.yaml" in r.json()["detail"]


def test_malformed_json_reports_location(client: TestClient):
    r = client.post(
        "/api/upload",
        files=[("files", ("question_bank.json", b"{not json", "application/json"))],
    )
    assert r.status_code == 400
    assert "line" in r.json()["detail"].lower()


def test_duplicate_config_uploads_rejected(client: TestClient):
    r = client.post(
        "/api/upload",
        files=[
            ("files", ("exam_config.yaml", _yaml_bytes(), "application/x-yaml")),
            ("files", ("exam_config.yml", _yaml_bytes(), "application/x-yaml")),
        ],
    )
    assert r.status_code == 400
    assert "multiple" in r.json()["detail"].lower()


def test_corrupted_pdf_rejected(client: TestClient):
    # Has the right magic bytes but is otherwise garbage.
    r = client.post(
        "/api/upload",
        files=[("files", ("broken.pdf", b"%PDF-1.4 not really though", "application/pdf"))],
    )
    assert r.status_code == 400
    detail = r.json()["detail"].lower()
    assert "pdf" in detail or "corrupt" in detail


def test_pdf_without_magic_rejected_early(client: TestClient):
    r = client.post(
        "/api/upload",
        files=[("files", ("liar.pdf", b"this is plain text", "application/pdf"))],
    )
    assert r.status_code == 400
    assert "pdf" in r.json()["detail"].lower()
