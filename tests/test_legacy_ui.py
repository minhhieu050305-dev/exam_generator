"""Static contracts for the single legacy UI.

These tests cover the small pieces that used to live only in the retired
parallel design pages: backend profile switching and the neutral scorecard
empty-state guard.
"""
from __future__ import annotations

import re
from pathlib import Path

from fastapi.testclient import TestClient

from web.server import app

WEB = Path(__file__).resolve().parent.parent / "web" / "static"
HTML = (WEB / "index.html").read_text(encoding="utf-8")
CSS = (WEB / "styles.css").read_text(encoding="utf-8")
JS = (WEB / "app.js").read_text(encoding="utf-8")


def _slice(start_marker: str, end_marker: str) -> str:
    start = JS.find(start_marker)
    end = JS.find(end_marker, start + 1)
    assert start != -1 and end > start, (
        f"markers not found: {start_marker!r} / {end_marker!r}"
    )
    return JS[start:end]


def test_legacy_header_has_backend_dropdown():
    assert 'id="backend-select"' in HTML
    assert 'id="backend-status"' in HTML
    assert 'aria-describedby="backend-status"' in HTML
    assert 'id="env-reload-btn"' in HTML
    assert "local Ollama workspace" not in HTML
    assert "build locally with Ollama" not in HTML


def test_legacy_app_calls_profile_api_and_binds_dropdown():
    assert "async function loadProfiles" in JS
    assert "async function selectProfile" in JS
    assert "function selectedProfile" in JS
    assert "async function reloadEnv" in JS
    assert "function modelLabel" in JS
    assert "${profile.label} · ${models}" in JS
    assert 'fetch("/api/profile")' in JS
    assert 'fetch("/api/profile", {' in JS
    assert 'fetch("/api/env/reload"' in JS
    assert '$("backend-select").addEventListener("change"' in JS
    assert '$("env-reload-btn").addEventListener("click", reloadEnv)' in JS
    assert "loadProfiles();" in JS


def test_generation_requests_include_selected_profile():
    assert "profile: selectedProfile()" in JS
    assert 'fetch("/api/paper"' in JS
    assert 'fetch("/api/grade"' in JS
    assert 'fetch("/api/explain"' in JS


def test_build_progress_uses_selected_backend_copy():
    assert "function activeBackendProfile" in JS
    assert "function backendBuildLabel" in JS
    assert "function backendBuildHint" in JS
    assert "state.backendProfiles = profiles" in JS
    assert "state.activeProfile = active || null" in JS
    assert "backendBuildHint()" in JS
    assert "local Ollama can take" not in JS
    assert "${label} can take several minutes for large papers." in JS
    assert "`Using ${label}.`" in JS


def test_scorecard_buckets_track_answered_count():
    section_block = _slice("function sectionBuckets()", "function topicBuckets()")
    topic_block = _slice("function topicBuckets()", "// Called from autoEndExam")
    for block in (section_block, topic_block):
        assert re.search(r"answered:\s*0", block)
        assert re.search(r"if\s*\(\s*grade\s*\)[^;]*answered\s*\+=\s*1", block)


def test_scorecard_sanitizes_blank_or_bad_grade_values():
    assert "function finiteNumber" in JS
    assert "Number.isFinite(number)" in JS
    assert "function safeMark" in JS
    assert "function safeScore" in JS
    section_block = _slice("function sectionBuckets()", "function topicBuckets()")
    render_block = _slice("function renderScorecard()", "// Practice-wrong-topics")
    assert "safeScore(grade.score, max)" in section_block
    assert "Math.max(0, max - scoredBySection[i])" in render_block
    assert "beginAtZero: true" in render_block
    assert "min: 0" in render_block
    assert "suggestedMax: maxPossible" in render_block


def test_scorecard_chart_canvas_has_fixed_height():
    assert ".scorecard-chart-card" in CSS
    assert "overflow: hidden" in CSS
    assert "#scorecard-bar" in CSS
    assert "height: 220px !important" in CSS
    assert "max-height: 220px" in CSS


def test_scorecard_heatmap_unanswered_topics_stay_neutral():
    block = _slice("function renderScorecard()", "// Practice-wrong-topics")
    assert "answered === 0" in block
    assert 'cell.classList.add("unanswered")' in block
    assert "no graded answer" in block
    assert "#topic-heatmap .cell.unanswered" in CSS


def test_retired_parallel_routes_redirect_to_single_ui():
    client = TestClient(app)
    for path in (
        "/practice", "/practice.html",
        "/exam", "/exam.html",
        "/scorecard", "/scorecard.html",
    ):
        response = client.get(path, follow_redirects=False)
        assert response.status_code == 307
        assert response.headers["location"] == "/"


def test_styleguide_is_retired():
    client = TestClient(app)
    assert client.get("/styleguide").status_code == 404
    assert client.get("/styleguide.html").status_code == 404
