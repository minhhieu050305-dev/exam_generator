"""Regression tests for _sample_seeds and the /api/paper 400/502 split.

Triggered by a real bug where /practice + topic_filter on a small bank
returned a generic 502 ("local/hosted model failed") even though the
real cause was "pool too small for this topic".
"""
from __future__ import annotations

import random
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.config import Course
from src.exam_session import _sample_seeds


# ----------------------------------------------------------------------
# _sample_seeds: with-replacement when topic_filter shorts the pool
# ----------------------------------------------------------------------
@pytest.fixture
def demo_course() -> Course:
    root = Path(__file__).resolve().parent.parent / "examples" / "demo"
    return Course.load(root)


def test_sample_seeds_without_filter_still_requires_distinct(demo_course: Course):
    """Full-paper builds (no topic_filter) keep the strict "distinct seeds"
    contract — section.count is what the exam config promised."""
    with pytest.raises(ValueError, match="Cannot sample"):
        _sample_seeds(demo_course, n=99, rng=random.Random(0))


def test_sample_seeds_topic_filter_short_pool_allows_replacement(demo_course: Course):
    """When topic_filter is set and the pool is smaller than n, sampling
    falls back to with-replacement so practice on a sparse topic still
    builds a paper. The demo course has 2 entries per topic; ask for 5."""
    seeds = _sample_seeds(
        demo_course, n=5, rng=random.Random(0), topic_filter=1,
    )
    assert len(seeds) == 5
    # All sampled seeds must belong to topic 1 (the filter held).
    assert all(s["topic_id"] == 1 for s in seeds)
    # Pool was 2 → with replacement, the 5 picks reuse ids by construction.
    unique_ids = {s["id"] for s in seeds}
    assert len(unique_ids) <= 2


def test_sample_seeds_topic_filter_ignores_avoid_ids_to_stay_usable(demo_course: Course):
    """When topic_filter is set, avoid_ids is advisory — single-topic
    practice mode can reuse the same seed across sections because each
    generation mode produces a distinct question. The MCQ section
    consumes both topic-1 entries; SHORT must still build by sampling
    from the same pool with replacement."""
    all_topic_1_ids = {
        e["id"] for e in demo_course.bank() if e["topic_id"] == 1
    }
    # avoid_ids covers every topic-1 entry — but topic_filter overrides
    # the exclusion so the pool stays usable.
    seeds = _sample_seeds(
        demo_course, n=1, rng=random.Random(0),
        topic_filter=1, avoid_ids=all_topic_1_ids,
    )
    assert len(seeds) == 1
    assert seeds[0]["topic_id"] == 1


def test_sample_seeds_no_topic_filter_still_respects_avoid_ids(demo_course: Course):
    """Without topic_filter (full exam mode), avoid_ids stays strict so
    sections don't share seeds in a normal paper build."""
    all_ids = {e["id"] for e in demo_course.bank()}
    with pytest.raises(ValueError, match="No seed entries available"):
        _sample_seeds(
            demo_course, n=1, rng=random.Random(0), avoid_ids=all_ids,
        )


def test_sample_seeds_topic_filter_pool_meets_n_no_replacement(demo_course: Course):
    """When the topic_filter pool is exactly n or larger, sampling is
    without replacement (regression: don't accidentally repeat when not
    needed)."""
    # Topic 1 has 2 entries; ask for 2 → all distinct.
    seeds = _sample_seeds(
        demo_course, n=2, rng=random.Random(0), topic_filter=1,
    )
    unique_ids = {s["id"] for s in seeds}
    assert len(unique_ids) == 2


# ----------------------------------------------------------------------
# /api/paper: ValueError → 400 (operator-fixable), other → 502 (backend)
# ----------------------------------------------------------------------
@pytest.fixture
def client() -> TestClient:
    """Re-use the web_security test client wiring."""
    from src.generator import FakeLLM
    from web.server import app, limiter, set_llm
    set_llm(FakeLLM({"ok": True}))
    limiter.reset()
    return TestClient(app)


def test_api_paper_returns_400_on_sampling_error(client: TestClient, monkeypatch):
    """SeedSamplingError → 400 with the cause. The 400 message is the
    operator's signal to fix the config or add bank entries."""
    import web.server as server
    from src.exam_session import SeedSamplingError

    def short_pool(**_kwargs):
        raise SeedSamplingError(
            "Cannot sample 5 seeds — pool has 2 matching entries "
            "(topic_filter=1, only_topics=None). "
            "Reduce section.count or add more bank entries."
        )

    monkeypatch.setattr(server, "build_paper", short_pool)
    r = client.post("/api/paper", json={
        "course": "examples/demo", "mode": "practice", "topic": 1, "seed": 0,
    })
    assert r.status_code == 400
    body = r.json()["detail"]
    # The detail surfaces the real cause so the UI can show something useful.
    assert "pool has 2" in body
    assert "Reduce section.count" in body
    # Generic "model failed" message must NOT appear on the 400 path —
    # that message belongs only on real backend failures.
    assert "local/hosted model" not in body


def test_api_paper_400_path_still_redacts_secret_shapes(client: TestClient, monkeypatch):
    """SeedSamplingError messages shouldn't carry API keys today, but the
    redact() pass is belt-and-braces. If a future sampling-error message
    ever interpolated a bearer token, it would still be stripped before
    reaching the client."""
    import web.server as server
    from src.exam_session import SeedSamplingError

    fake_key = "sk-ant-" + "AAAA1111BBBB2222CCCC3333DDDD4444EEEE5555"

    def leaky_sampling_error(**_kwargs):
        raise SeedSamplingError(f"sampling failed with Bearer {fake_key}")

    monkeypatch.setattr(server, "build_paper", leaky_sampling_error)
    r = client.post("/api/paper", json={
        "course": "examples/demo", "mode": "practice", "seed": 0,
    })
    assert r.status_code == 400
    assert "sk-ant-" not in r.text
    assert "REDACTED" in r.text


def test_api_paper_real_backend_failure_still_returns_502(client: TestClient, monkeypatch):
    """Non-sampling exceptions (network errors, JSON parse errors from a
    misbehaving model, timeouts) stay on the 502 path with a generic
    message — that's the right channel for "the model is unhappy, try
    again or switch backend"."""
    import web.server as server

    def boom(**_kwargs):
        raise RuntimeError("upstream API: connection reset by peer")

    monkeypatch.setattr(server, "build_paper", boom)
    r = client.post("/api/paper", json={
        "course": "examples/demo", "mode": "exam", "seed": 0,
    })
    assert r.status_code == 502
    assert "local/hosted model" in r.text
    # No backend internals leak.
    assert "connection reset" not in r.text


def test_api_paper_plain_value_error_routes_to_502(client: TestClient, monkeypatch):
    """A bare ValueError (e.g. json.JSONDecodeError when the LLM returns
    malformed JSON) is NOT operator-fixable — it's a backend hiccup.
    Route it to 502 so the user is told to retry / switch backend rather
    than getting a misleading 400 about config."""
    import web.server as server
    import json

    def llm_bad_json(**_kwargs):
        # json.JSONDecodeError is a ValueError subclass; we want it on the
        # 502 path because the user can't "fix their config" to resolve it.
        raise json.JSONDecodeError("Invalid control character", "doc", 119)

    monkeypatch.setattr(server, "build_paper", llm_bad_json)
    r = client.post("/api/paper", json={
        "course": "examples/demo", "mode": "exam", "seed": 0,
    })
    assert r.status_code == 502
    assert "local/hosted model" in r.text


# ----------------------------------------------------------------------
# Full integration: build a real practice paper on the demo course
# with topic_filter pointing at a 2-entry topic. With FakeLLM the
# generate() calls return canned questions deterministically — proves
# the end-to-end flow no longer raises on small topic pools.
# ----------------------------------------------------------------------
def test_build_paper_topic_filter_small_topic_end_to_end():
    from src.exam_session import build_paper
    from src.generator import FakeLLM

    root = Path(__file__).resolve().parent.parent / "examples" / "demo"
    course = Course.load(root)

    # FakeLLM returns the same canned shape for every call — that's fine for
    # the structural assertion here; we only care that the paper builds.
    paper = build_paper(
        course=course,
        seed=42,
        # FakeLLM returns the same dict for every call. Include every
        # field the MCQ + SHORT generators read so neither path KeyErrors.
        llm=FakeLLM({
            "prompt": "stub",
            "explanation": "stub explanation",
            "reference_answer": "stub reference answer",
            "canonical_answer": "stub answer",
            "options": [
                {"text": "a", "is_correct": True,  "distractor_reason": ""},
                {"text": "b", "is_correct": False, "distractor_reason": "x"},
                {"text": "c", "is_correct": False, "distractor_reason": "x"},
                {"text": "d", "is_correct": False, "distractor_reason": "x"},
            ],
        }),
        topic_filter=1,
        use_cache=False,
    )
    # 5 MCQ + 1 SHORT per the demo exam_config.yaml.
    assert len(paper.mcq) == 5
    assert len(paper.short) == 1
    # All paper questions should resolve to topic 1 (the filter held).
    assert all(q.topic_id == 1 for q in paper.mcq + paper.short)
