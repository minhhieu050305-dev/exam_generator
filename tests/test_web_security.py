"""Web-layer security: CSP, CORS, path traversal, rate limit, redact.

Uses fastapi.testclient.TestClient so the suite runs without binding a real
socket. The slowapi limiter is configured per-IP (`get_remote_address`);
TestClient ships every request from `testclient` so it shares a bucket.
"""
from __future__ import annotations

from io import BytesIO
import re
from pathlib import Path
import zipfile

import pytest
from fastapi.testclient import TestClient

from src.generator import FakeLLM
from web.server import app, limiter, set_llm

# A wide rate limit so the first batch of tests don't trip it; the
# rate-limit test resets and tightens to verify the 429.
limiter.reset()


@pytest.fixture
def client() -> TestClient:
    # Inject a FakeLLM so endpoints don't try to call out.
    set_llm(FakeLLM({"ok": True}))
    limiter.reset()
    return TestClient(app)


# ---------------------------------------------------------------------------
# Content Security Policy + sibling headers
# ---------------------------------------------------------------------------
def test_csp_header_on_static_root(client: TestClient):
    r = client.get("/")
    assert r.status_code == 200
    csp = r.headers.get("content-security-policy", "")
    assert csp, "no Content-Security-Policy header"
    assert "default-src 'self'" in csp
    assert "frame-ancestors 'none'" in csp
    assert "object-src 'none'" in csp


def test_csp_header_on_api_endpoint(client: TestClient):
    """Same policy must apply to API responses too — XHR receives it via fetch()."""
    r = client.get("/api/courses")
    assert r.status_code == 200
    assert "content-security-policy" in {h.lower() for h in r.headers}


def test_other_hardening_headers_present(client: TestClient):
    r = client.get("/")
    assert r.headers.get("x-content-type-options") == "nosniff"
    assert r.headers.get("x-frame-options") == "DENY"
    assert r.headers.get("referrer-policy") == "same-origin"


# ---------------------------------------------------------------------------
# Subresource Integrity on third-party CDN assets
# ---------------------------------------------------------------------------
# CSP allows cdn.jsdelivr.net for KaTeX/marked/DOMPurify/Chart.js/etc., so a
# jsdelivr compromise could otherwise swap our sanitizer out. Every tag that
# loads from that origin must pin an `integrity=` hash + `crossorigin=`.
_CDN_HOST = "cdn.jsdelivr.net"
_TAG_RE = re.compile(
    r"<(?:script|link)\b[^>]*\bhref=\"[^\"]*"
    + re.escape(_CDN_HOST)
    + r"[^\"]*\"[^>]*>"
    r"|<(?:script|link)\b[^>]*\bsrc=\"[^\"]*"
    + re.escape(_CDN_HOST)
    + r"[^\"]*\"[^>]*>",
    re.IGNORECASE,
)


def test_every_cdn_tag_has_sri():
    html = (Path(__file__).resolve().parent.parent
            / "web" / "static" / "index.html").read_text(encoding="utf-8")
    tags = _TAG_RE.findall(html)
    assert tags, "expected at least one jsdelivr tag in index.html"
    missing = [t for t in tags if 'integrity="sha' not in t or 'crossorigin=' not in t]
    assert not missing, (
        "CDN tags must carry integrity= + crossorigin= so a CDN compromise "
        f"cannot swap script content. Missing on: {missing}"
    )


def test_web_default_llm_uses_task_router():
    """The web path should use per-task provider routing by default.

    Tests still inject FakeLLM through set_llm(), but production web
    generation/grading should go through llm_profile.yaml so local and
    hosted providers both work with fallback.
    """
    import web.server as server
    from src.llm import LLMRouter

    previous = server._llm_singleton
    try:
        server._llm_singleton = None
        assert isinstance(server._llm(), LLMRouter)
    finally:
        server._llm_singleton = previous


# ---------------------------------------------------------------------------
# Path traversal in the `course` payload
# ---------------------------------------------------------------------------
TRAVERSAL_PAYLOADS = [
    "../../etc/passwd",
    "../../../../Windows/System32",
    "user_data/../../examples",          # resolves out of the allowed base
    "examples/demo/../../..",            # walks above project root
    "/etc/passwd",                       # absolute (posix)
    "C:\\Windows\\System32",             # absolute (windows)
    "..\\..\\..\\Windows\\System32",     # backslash variant
]


@pytest.mark.parametrize("payload", TRAVERSAL_PAYLOADS)
def test_path_traversal_in_course_param_rejected(client: TestClient, payload: str):
    r = client.post("/api/paper", json={
        "course": payload, "mode": "exam", "seed": 0,
    })
    # 400 is the rejection from our resolve_course guard.
    # 422 alone would mean FastAPI never parsed the body — fail.
    assert r.status_code == 400, (
        f"payload {payload!r} returned {r.status_code}, body={r.text[:200]}"
    )
    assert "escapes" in r.text or "absolute" in r.text


def test_empty_course_name_rejected(client: TestClient):
    r = client.post("/api/paper", json={"course": "", "mode": "exam"})
    assert r.status_code == 400


def test_legitimate_course_name_resolves(client: TestClient):
    """Demo course IS accepted — the traversal guard isn't blocking everything."""
    # We can't actually run /api/paper here without a real LLM, but we CAN
    # touch /api/courses to confirm the demo is reachable.
    r = client.get("/api/courses")
    names = [c["name"] for c in r.json()]
    assert "demo" in names


def test_paper_generation_failure_returns_safe_502(client: TestClient, monkeypatch):
    import web.server as server

    fake_key = "sk-ant-" + "AAAA1111BBBB2222CCCC3333DDDD4444EEEE5555"

    def boom(**_kwargs):
        raise RuntimeError(f"upstream failed with Bearer {fake_key}")

    monkeypatch.setattr(server, "build_paper", boom)
    r = client.post("/api/paper", json={
        "course": "examples/demo", "mode": "exam", "seed": 0,
    })
    assert r.status_code == 502
    assert "Paper generation failed" in r.text
    assert "sk-ant-" not in r.text


def _demo_course_zip() -> bytes:
    root = Path(__file__).resolve().parent.parent / "examples" / "demo"
    buf = BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for name in ("exam_config.yaml", "question_bank.json"):
            zf.writestr(f"some-folder/{name}", (root / name).read_text(encoding="utf-8"))
        one_liners = root / "one_liners.json"
        if one_liners.is_file():
            zf.writestr("some-folder/one_liners.json", one_liners.read_text(encoding="utf-8"))
    return buf.getvalue()


def test_public_course_name_removes_subject_codes(tmp_path: Path):
    import web.server as server
    from src.config import Course

    course_dir = tmp_path / "course"
    course_dir.mkdir()
    (course_dir / "exam_config.yaml").write_text(
        """
course_name: "ABC1234 / XYZ5AB Deep Learning"
total_marks: 4
duration_minutes: 30
sections:
  - name: MCQ
    count: 1
    marks_per_question: 4
topics:
  - {id: 1, name: "Topic", priority: high}
""",
        encoding="utf-8",
    )
    assert server._public_course_name(Course.load(course_dir)) == "Deep Learning"


def test_import_course_bundle_uses_neutral_local_folder(tmp_path: Path):
    import web.server as server

    result = server.import_course_bundle(_demo_course_zip(), project_root=tmp_path)
    assert result["path"] == "user_data/imported-course"
    assert result["display_name"] == "Demo Deep Learning Mini-Exam"
    assert (tmp_path / result["path"] / "exam_config.yaml").is_file()
    assert (tmp_path / result["path"] / "question_bank.json").is_file()


def test_upload_course_bundle_endpoint(client: TestClient, monkeypatch, tmp_path: Path):
    import web.server as server

    monkeypatch.setattr(server, "PROJECT_ROOT", tmp_path)
    server._course_cache.clear()
    r = client.post(
        "/api/courses/upload",
        content=_demo_course_zip(),
        headers={"content-type": "application/zip"},
    )
    assert r.status_code == 200
    payload = r.json()
    assert payload["path"] == "user_data/imported-course"
    assert payload["display_name"] == "Demo Deep Learning Mini-Exam"

    listed = client.get("/api/courses").json()
    assert listed == [payload]


def _partial_zip(*present: str) -> bytes:
    """Build a course-bundle zip containing only the listed basenames."""
    root = Path(__file__).resolve().parent.parent / "examples" / "demo"
    buf = BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for name in present:
            zf.writestr(name, (root / name).read_text(encoding="utf-8"))
    return buf.getvalue()


@pytest.mark.parametrize(
    "present, missing_name",
    [
        (("exam_config.yaml",),  "question_bank.json"),
        (("question_bank.json",), "exam_config.yaml"),
    ],
)
def test_upload_rejects_bundle_missing_required_file(
    client: TestClient, monkeypatch, tmp_path: Path, present, missing_name,
):
    """The user-visible error must name the missing file so a confused
    uploader knows what to add to their .zip — not a generic 'bad bundle'."""
    import web.server as server

    monkeypatch.setattr(server, "PROJECT_ROOT", tmp_path)
    server._course_cache.clear()
    r = client.post(
        "/api/courses/upload",
        content=_partial_zip(*present),
        headers={"content-type": "application/zip"},
    )
    assert r.status_code == 400
    assert missing_name in r.json()["detail"]


def test_upload_rejects_non_zip_payload(client: TestClient, monkeypatch, tmp_path: Path):
    import web.server as server

    monkeypatch.setattr(server, "PROJECT_ROOT", tmp_path)
    server._course_cache.clear()
    r = client.post(
        "/api/courses/upload",
        content=b"this is plainly not a zip",
        headers={"content-type": "application/zip"},
    )
    assert r.status_code == 400
    assert ".zip" in r.json()["detail"]


def test_algorithms_sample_bundle_loads():
    """The shipped algorithms-and-ds sample bundle must round-trip through
    Course.load. This pins the schema contract so future schema changes have
    to update the sample in lockstep."""
    from src.config import Course

    course = Course.load(
        Path(__file__).resolve().parent.parent / "examples" / "algorithms-and-ds"
    )
    assert course.config.course_name == "Algorithms and Data Structures"
    assert len(course.config.topics) == 10
    assert len(course.bank()) == 20


# ---------------------------------------------------------------------------
# CORS
# ---------------------------------------------------------------------------
def test_cors_allows_localhost_origin(client: TestClient):
    r = client.options(
        "/api/courses",
        headers={
            "Origin": "http://localhost:8000",
            "Access-Control-Request-Method": "GET",
        },
    )
    # CORS preflight accepted.
    assert r.status_code in (200, 204)
    assert r.headers.get("access-control-allow-origin") == "http://localhost:8000"


def test_cors_blocks_evil_origin(client: TestClient):
    r = client.options(
        "/api/courses",
        headers={
            "Origin": "https://evil.example.com",
            "Access-Control-Request-Method": "GET",
        },
    )
    # Either the preflight is rejected outright, or no allow-origin header is
    # echoed back (which is what makes the browser refuse the response).
    assert r.headers.get("access-control-allow-origin") != "https://evil.example.com"


# ---------------------------------------------------------------------------
# Rate limit
# ---------------------------------------------------------------------------
def test_rate_limit_returns_429_after_burst(client: TestClient):
    """The default per-IP limit is 120/minute. Send 130 requests to
    /api/courses (GET, no body validation) and expect a 429 before the
    end. Using GET avoids body-validation 422s racing the limiter."""
    limiter.reset()
    statuses: list[int] = []
    for _ in range(150):
        r = client.get("/api/courses")
        statuses.append(r.status_code)
        if r.status_code == 429:
            break
    assert 429 in statuses, f"never rate-limited; saw {sorted(set(statuses))}"
