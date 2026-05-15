"""GenerationCache: round-trip + integration with generate()."""
from __future__ import annotations

import json
from pathlib import Path

from src.cache import GenerationCache
from src.config import Course
from src.generator import FakeLLM, generate

MCQ_RESPONSE = {
    "prompt": "Demo Q?",
    "options": [
        {"label": "A", "text": "right", "is_correct": True, "distractor_reason": None},
        {"label": "B", "text": "b", "is_correct": False, "distractor_reason": "b is wrong"},
        {"label": "C", "text": "c", "is_correct": False, "distractor_reason": "c is wrong"},
        {"label": "D", "text": "d", "is_correct": False, "distractor_reason": "d is wrong"},
    ],
    "explanation": "Demo explanation.",
}


def test_cache_round_trips_through_jsonl(tmp_path: Path):
    path = tmp_path / "cache.jsonl"
    cache = GenerationCache.load(path)

    key = GenerationCache.build_key(seed_id="T1-Q1", mode="rephrase",
                                    model="qwen2.5:7b-instruct", temperature=0.5)
    assert cache.get(key) is None

    cache.put(key, {"hello": "world"})
    assert cache.get(key) == {"hello": "world"}

    # Reload from disk and the entry survives.
    reloaded = GenerationCache.load(path)
    assert reloaded.get(key) == {"hello": "world"}


def test_cache_key_changes_with_model_and_temperature():
    k1 = GenerationCache.build_key(seed_id="T1", mode="rephrase",
                                   model="qwen-7b", temperature=0.3)
    k2 = GenerationCache.build_key(seed_id="T1", mode="rephrase",
                                   model="qwen-7b", temperature=0.5)
    k3 = GenerationCache.build_key(seed_id="T1", mode="rephrase",
                                   model="qwen-14b", temperature=0.3)
    assert k1 != k2 and k1 != k3 and k2 != k3


def test_cache_key_rounds_temperature():
    """0.3 and 0.30000001 must hit the same cache row."""
    k1 = GenerationCache.build_key(seed_id="T1", mode="rephrase",
                                   model="m", temperature=0.3)
    k2 = GenerationCache.build_key(seed_id="T1", mode="rephrase",
                                   model="m", temperature=0.30000001)
    assert k1 == k2


def test_generate_hits_cache_on_second_call(demo_course: Course, tmp_path: Path):
    cache = GenerationCache.load(tmp_path / "c.jsonl")
    llm = FakeLLM(MCQ_RESPONSE)

    q1 = generate(course=demo_course, seed_id="T2-Q1", section="MCQ",
                  mode="rephrase", marks=4, llm=llm, cache=cache,
                  verify=False)
    assert len(llm.calls) == 1
    assert len(cache) == 1

    q2 = generate(course=demo_course, seed_id="T2-Q1", section="MCQ",
                  mode="rephrase", marks=4, llm=llm, cache=cache,
                  verify=False)
    # Second call must NOT hit the LLM.
    assert len(llm.calls) == 1
    # Same underlying response, but a fresh uuid suffix per call:
    assert q1.source_seed_id == q2.source_seed_id == "T2-Q1"
    assert q1.id != q2.id  # fresh id even on cache hit
    assert q1.prompt == q2.prompt == MCQ_RESPONSE["prompt"]


def test_use_cache_false_forces_regeneration(demo_course: Course, tmp_path: Path):
    cache = GenerationCache.load(tmp_path / "c.jsonl")
    llm = FakeLLM(MCQ_RESPONSE)

    generate(course=demo_course, seed_id="T2-Q1", section="MCQ",
             mode="rephrase", marks=4, llm=llm, cache=cache, verify=False)
    generate(course=demo_course, seed_id="T2-Q1", section="MCQ",
             mode="rephrase", marks=4, llm=llm, cache=cache,
             use_cache=False, verify=False)
    assert len(llm.calls) == 2  # cache bypassed
