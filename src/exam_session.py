"""Assemble a full exam paper from a Course config.

Sampling shape comes entirely from `course.config.sections`. Topic weights
come from `course.topic(id).weight` (HIGH=3 / MED=2 / LOW=1). Within a
topic, bank entries marked priority="high" get an extra 2x bias.
"""
from __future__ import annotations

import random
from collections import defaultdict

from .config import Course, SectionSpec
from .cache import GenerationCache
from .generator import (
    LLMClient,
    generate,
    make_llm,
    sample_mode,
)
from .schemas import ExamPaper, Question


class SeedSamplingError(ValueError):
    """Raised when the bank cannot satisfy the requested paper shape.

    Subclasses ValueError so existing `except ValueError` callers don't
    break, but the dedicated type lets web/server.py distinguish
    operator-fixable sampling problems (HTTP 400) from genuine backend
    failures (HTTP 502 — e.g. an LLM returning malformed JSON, which is
    also a ValueError but means "retry / switch backend", not "fix your
    config").
    """

# Programming questions are sampled from topics whose name signals they're
# code-flavoured. This is heuristic — a more rigorous approach is to add a
# `tag: programming` flag to SectionSpec in a future revision.
PROGRAMMING_TOPIC_KEYWORDS = ("programming", "pytorch", "code")

# Within-topic bias: extra weight for revision-list (!) high-priority entries.
HIGH_PRIORITY_BIAS = 2.0


# ---------------------------------------------------------------------------
# Seed sampling
# ---------------------------------------------------------------------------
def _sample_seeds(
    course: Course,
    n: int,
    rng: random.Random,
    *,
    topic_filter: int | None = None,
    only_topics: tuple[int, ...] | None = None,
    avoid_ids: set[str] | None = None,
) -> list[dict]:
    avoid_ids = avoid_ids or set()
    # When topic_filter is set the caller is doing practice on one topic
    # with a possibly tiny bank — distinct-seeds-across-sections becomes
    # impossible. Treat avoid_ids as advisory in that mode (the section
    # will sample with replacement anyway, see allow_replacement below).
    enforce_avoid = topic_filter is None
    pool: list[dict] = []
    weights: list[float] = []
    for entry in course.bank():
        if enforce_avoid and entry["id"] in avoid_ids:
            continue
        if topic_filter is not None and entry["topic_id"] != topic_filter:
            continue
        if only_topics is not None and entry["topic_id"] not in only_topics:
            continue
        topic = course.topic(entry["topic_id"])
        bias = HIGH_PRIORITY_BIAS if entry["priority"] == "high" else 1.0
        pool.append(entry)
        weights.append(topic.weight * bias)

    if not pool:
        raise SeedSamplingError(
            f"No seed entries available "
            f"(topic_filter={topic_filter}, only_topics={only_topics}). "
            "Check that question_bank.json covers the requested topic."
        )

    # When the caller has deliberately restricted the pool to one topic
    # (practice mode), a small bank should still be usable — repeated seeds
    # are fine because generate() rephrases / re-synthesises each call into
    # a distinct question. Without topic_filter (full exam), we still require
    # distinct seeds; the section.count is the user's contract.
    allow_replacement = topic_filter is not None and len(pool) < n
    if len(pool) < n and not allow_replacement:
        raise SeedSamplingError(
            f"Cannot sample {n} seeds — pool has {len(pool)} matching entries "
            f"(topic_filter={topic_filter}, only_topics={only_topics}). "
            "Reduce section.count in exam_config.yaml or add more bank entries."
        )

    sampled: list[dict] = []
    for _ in range(n):
        idx = rng.choices(range(len(pool)), weights=weights, k=1)[0]
        sampled.append(pool[idx])
        if not allow_replacement:
            pool.pop(idx)
            weights.pop(idx)
    return sampled


def _programming_topic_ids(course: Course) -> tuple[int, ...]:
    ids = tuple(
        t.id for t in course.topics
        if any(kw in t.name.lower() for kw in PROGRAMMING_TOPIC_KEYWORDS)
    )
    return ids or tuple(t.id for t in course.topics)  # fallback: any topic


# ---------------------------------------------------------------------------
# Section builders
# ---------------------------------------------------------------------------
def _build_section(
    course: Course,
    spec: SectionSpec,
    llm: LLMClient,
    rng: random.Random,
    topic_filter: int | None,
    used: set[str],
    cache: GenerationCache | None,
    use_cache: bool,
    strict: bool = False,
    verify_mcq: bool = True,
) -> list[Question]:
    per_q_marks = spec.per_question_marks()
    n = len(per_q_marks)
    assert n > 0

    only_topics = _programming_topic_ids(course) if spec.name == "PROGRAMMING" else None
    seeds = _sample_seeds(
        course, n, rng,
        topic_filter=topic_filter if spec.name != "PROGRAMMING" else None,
        only_topics=only_topics,
        avoid_ids=used,
    )
    used.update(s["id"] for s in seeds)

    questions: list[Question] = []
    for seed_entry, marks in zip(seeds, per_q_marks):
        mode = sample_mode(spec.name, rng=rng)
        if spec.name == "MCQ" and mode == "replay":
            mode = "rephrase"  # MCQ replay would have no distractors
        questions.append(
            generate(
                course=course,
                seed_id=seed_entry["id"],
                section=spec.name,  # type: ignore[arg-type]
                marks=marks,
                mode=mode,
                llm=llm,
                rng=rng,
                cache=cache,
                use_cache=use_cache,
                # Strict applies only to MCQ — the other sections already
                # have section-specific verification or are deterministic.
                strict=strict and spec.name == "MCQ",
                verify=verify_mcq,
            )
        )
    return questions


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------
def build_paper(
    course: Course,
    seed: int | None = None,
    llm: LLMClient | None = None,
    topic_filter: int | None = None,
    cache: GenerationCache | None = None,
    use_cache: bool = True,
    strict: bool = False,
    verify_mcq: bool = True,
) -> ExamPaper:
    """Build a paper validated against `course.config`.

    Args:
        course: loaded Course (config + bank).
        seed: deterministic seed for sampling.
        llm: any LLMClient. Defaults to `make_llm()` (reads LLM_BACKEND).
        topic_filter: restrict non-programming sections to this topic id.
        cache: GenerationCache to consult before each LLM call. Defaults to
            the course's `.cache/` directory. Pass `cache=False` (any falsy
            non-None) to disable disk persistence for this call.
        use_cache: when False, bypass cache hits (still writes on miss).
            Used by the `--rebuild-cache` flag in cli/run.py.
        verify_mcq: when False, skip the second-pass MCQ verifier. Hosted
            profiles should keep this enabled; local-only Ollama can disable
            it to reduce the number of fragile local JSON calls.
    """
    rng = random.Random(seed)
    if llm is None:
        llm = make_llm()
    if cache is None:
        cache = GenerationCache.for_course(course.path)

    used: set[str] = set()
    section_qs: dict[str, list[Question]] = {"MCQ": [], "SHORT": [], "PROGRAMMING": []}
    for spec in course.config.sections:
        section_qs[spec.name] = _build_section(
            course, spec, llm, rng, topic_filter, used, cache, use_cache, strict,
            verify_mcq,
        )

    return ExamPaper(
        config=course.config,
        mcq=section_qs["MCQ"],
        short=section_qs["SHORT"],
        programming=section_qs["PROGRAMMING"],
        seed=seed,
    )


def topic_coverage(paper: ExamPaper) -> dict[int, int]:
    counts: dict[int, int] = defaultdict(int)
    for q in (*paper.mcq, *paper.short, *paper.programming):
        counts[q.topic_id] += 1
    return dict(counts)
