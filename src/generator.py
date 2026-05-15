"""Hybrid question generator. Takes a `Course` for bank / topic lookup.

Three core modes for MCQ / SHORT:
  * replay     - emit the seed question verbatim from the bank (~30%).
  * rephrase   - ask the LLM to rewrite the prompt + (MCQ) build 4 options.
  * synthesise - ask the LLM to invent a new question on the same concept.

Plus a Programming mode:
  * buggy_pytorch - ask the LLM for a 10-20 line PyTorch snippet with
                    exactly one planted bug from a fixed category list.

Caching: rephrase / synthesise / buggy_pytorch outputs land in
`<course>/.cache/generated_cache.jsonl` keyed by
`(seed_id, mode, model, temperature)`. Pass `cache=None` to skip, or
`use_cache=False` to bypass and overwrite on the next put.
"""
from __future__ import annotations

import random
import uuid

from . import prompts
from .cache import CacheKey, GenerationCache
from .config import Course
from .llm import (
    AnthropicLLM,
    FakeLLM,
    LLMClient,
    MODEL_CODE,
    MODEL_VARIATION,
    OllamaLLM,
    make_llm,
)
from .llm.router import _redact, DEFAULT_AUDIT_PATH
from .llm.sanitise import wrap_as_seed
from .llm.verify import verify_mcq, VerifyResult
from .schemas import MCQOption, Question, Section

__all__ = [
    "AnthropicLLM", "FakeLLM", "LLMClient", "OllamaLLM", "make_llm",
    "MODEL_VARIATION", "MODEL_CODE",
    "find_seed", "generate", "sample_mode",
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def find_seed(course: Course, seed_id: str) -> dict:
    for entry in course.bank():
        if entry["id"] == seed_id:
            return entry
    raise KeyError(f"seed_id not in {course.path}/question_bank.json: {seed_id!r}")


def _gen_id(seed_id: str, mode: str) -> str:
    return f"{seed_id}-{mode}-{uuid.uuid4().hex[:6]}"


def _one_liner_for_topic(course: Course, seed_question: str) -> str:
    seed_l = seed_question.lower()
    for row in course.one_liners():
        concept = row["concept"].lower().split()
        if concept and concept[0] in seed_l:
            return row["answer"]
    return ""


# ---------------------------------------------------------------------------
# Document-derived seed detection (Phase 3)
# ---------------------------------------------------------------------------
# The materialiser (src/materialise.py) builds seeds from PDF/DOCX chunks
# with ids like "DOC-T1-Q3-<hex>" and tags carrying the source filename
# stem. These seeds aren't curated Q&A pairs — they're passages — so the
# rephrase prompt's "rephrase this Q&A" framing fits awkwardly. Detecting
# them by id prefix lets the generator dispatch to MCQ_FROM_CONTENT /
# SHORT_FROM_CONTENT instead, which treat the seed's canonical_answer as
# the source passage.
DOCUMENT_SEED_PREFIX = "DOC-"


def _is_from_document(seed: dict) -> bool:
    sid = seed.get("id")
    return isinstance(sid, str) and sid.startswith(DOCUMENT_SEED_PREFIX)


def _document_source_label(seed: dict) -> str:
    """User-facing source label for a document-derived seed.

    The materialiser stores the source filename stem as the first tag.
    Falls back to a generic label if tags are missing.
    """
    tags = seed.get("tags") or []
    for tag in tags:
        if isinstance(tag, str) and tag.strip():
            return tag.strip()
    return "uploaded document"


def _annotate_explanation_with_source(question: Question, seed: dict) -> Question:
    """Append '  (Source: <filename>)' to the explanation for document-derived
    questions so the student can see where the material came from."""
    if not _is_from_document(seed):
        return question
    source = _document_source_label(seed)
    suffix = f"  (Source: {source})"
    if suffix.strip() in (question.explanation or ""):
        return question
    return question.model_copy(update={
        "explanation": (question.explanation or "").rstrip() + suffix
    })


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def sample_mode(
    section: Section,
    weights: tuple[float, float, float] = (0.3, 0.45, 0.25),
    rng: random.Random | None = None,
) -> str:
    if section == "PROGRAMMING":
        return "buggy_pytorch"
    r = rng or random
    return r.choices(["replay", "rephrase", "synthesise"], weights=weights, k=1)[0]


MCQ_VERIFY_MAX_ATTEMPTS = 3
STRICT_CANDIDATE_COUNT = 3

MCQ_RESPONSE_SCHEMA: dict = {
    "type": "object",
    "additionalProperties": False,
    "required": ["prompt", "options", "explanation"],
    "properties": {
        "prompt": {"type": "string"},
        "options": {
            "type": "array",
            "minItems": 4,
            "maxItems": 4,
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["label", "text", "is_correct", "distractor_reason"],
                "properties": {
                    "label": {"type": "string", "enum": ["A", "B", "C", "D"]},
                    "text": {"type": "string"},
                    "is_correct": {"type": "boolean"},
                    "distractor_reason": {
                        "anyOf": [
                            {"type": "string", "minLength": 1},
                            {"type": "null"},
                        ],
                    },
                },
            },
        },
        "explanation": {"type": "string"},
    },
}

SHORT_RESPONSE_SCHEMA: dict = {
    "type": "object",
    "additionalProperties": False,
    "required": ["prompt", "reference_answer", "rubric", "explanation"],
    "properties": {
        "prompt": {"type": "string"},
        "reference_answer": {"type": "string"},
        "rubric": {
            "type": "array",
            "minItems": 5,
            "maxItems": 5,
            "items": {"type": "string"},
        },
        "explanation": {"type": "string"},
    },
}

PROGRAMMING_RESPONSE_SCHEMA: dict = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "prompt", "code", "bug_location", "bug_category",
        "reference_answer", "explanation",
    ],
    "properties": {
        "prompt": {"type": "string"},
        "code": {"type": "string"},
        "bug_location": {"type": "string"},
        "bug_category": {"type": "string"},
        "reference_answer": {"type": "string"},
        "explanation": {"type": "string"},
    },
}


def generate(
    course: Course,
    seed_id: str,
    section: Section,
    marks: int,
    mode: str | None = None,
    llm: LLMClient | None = None,
    rng: random.Random | None = None,
    cache: GenerationCache | None = None,
    use_cache: bool = True,
    strict: bool = False,
    verify: bool = True,
) -> Question:
    """Generate ONE Question from a bank seed.

    Cache: if `cache` is supplied and `use_cache=True`, a hit short-circuits
    the LLM. On miss, the LLM is called and the result is put into the cache
    for next time. Pass `use_cache=False` to force regeneration (e.g. for
    `--rebuild-cache`).

    Strict (Phase C step C4): when True, generated MCQs are produced 3x at
    high temperature and the highest-confidence verified variant wins.
    Triples the API spend; reserve for `--mode exam --strict`.
    """
    seed = find_seed(course, seed_id)
    if mode is None:
        mode = sample_mode(section, rng=rng)

    if mode == "replay":
        return _replay(seed, section, marks)
    if mode == "rephrase":
        if section == "MCQ" and verify:
            return _mcq_with_verify(
                course, seed, "rephrase", _require_llm(llm), marks,
                cache, use_cache, strict,
            )
        return _rephrase(course, seed, section, _require_llm(llm), marks, cache, use_cache)
    if mode == "synthesise":
        if section == "MCQ" and verify:
            return _mcq_with_verify(
                course, seed, "synthesise", _require_llm(llm), marks,
                cache, use_cache, strict,
            )
        return _synthesise(course, seed, section, _require_llm(llm), marks, cache, use_cache)
    if mode == "buggy_pytorch":
        return _buggy_pytorch(seed, _require_llm(llm), rng, marks, cache, use_cache)
    raise ValueError(f"unknown mode: {mode!r}")


def _require_llm(llm: LLMClient | None) -> LLMClient:
    if llm is None:
        raise ValueError(
            "An LLMClient is required for rephrase / synthesise / buggy_pytorch. "
            "Pass `llm=make_llm()` for production or `llm=FakeLLM({...})` for tests."
        )
    return llm


# ---------------------------------------------------------------------------
# Verify-and-retry wrapper for MCQ (Phase C step C3 + C4)
# ---------------------------------------------------------------------------
def _audit_verify(seed_id: str, mode: str, attempt: int, result: VerifyResult) -> None:
    """One line per verification call into data/llm_audit.log."""
    import datetime as _dt
    DEFAULT_AUDIT_PATH.parent.mkdir(parents=True, exist_ok=True)
    ts = _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    reason = _redact(result.reason).replace("\n", " ")[:120]
    line = (
        f"{ts}  task=mcq_{mode}  seed={seed_id}  attempt={attempt}  "
        f"{result.audit_summary()}  reason={reason!r}\n"
    )
    with DEFAULT_AUDIT_PATH.open("a", encoding="utf-8") as f:
        f.write(line)


def _generate_one_mcq(
    course: Course, seed: dict, mode: str, llm: LLMClient, marks: int,
    cache: GenerationCache | None, use_cache: bool,
) -> Question:
    """Single MCQ generation pass — same as _rephrase / _synthesise but
    pulled out as a helper so the verify+retry loop can call it cleanly."""
    if mode == "rephrase":
        return _rephrase(course, seed, "MCQ", llm, marks, cache, use_cache)
    if mode == "synthesise":
        return _synthesise(course, seed, "MCQ", llm, marks, cache, use_cache)
    raise ValueError(f"_generate_one_mcq: unknown mode {mode!r}")


def _mcq_with_verify(
    course: Course, seed: dict, mode: str, llm: LLMClient, marks: int,
    cache: GenerationCache | None, use_cache: bool, strict: bool,
) -> Question:
    """Generate + verify. On verification failure, regenerate up to N times.

    `strict` mode produces 3 candidates and returns the verified one with
    highest confidence — same retry budget, but used to pick a winner
    instead of bailing on the first success.
    """
    if strict:
        return _mcq_strict(course, seed, mode, llm, marks, cache, use_cache)

    last_attempt: Question | None = None
    last_verify: VerifyResult | None = None
    for attempt in range(1, MCQ_VERIFY_MAX_ATTEMPTS + 1):
        # Regens after a verify failure must NOT serve a stale cached entry.
        attempt_use_cache = use_cache and attempt == 1
        q = _generate_one_mcq(course, seed, mode, llm, marks, cache, attempt_use_cache)
        result = verify_mcq(q, llm)
        _audit_verify(seed["id"], mode, attempt, result)
        if result.consistent:
            return q
        last_attempt = q
        last_verify = result

    # Out of attempts — flag the question so the UI / CLI can warn the
    # student. We don't crash the paper: a flagged MCQ is better than a
    # missing one.
    assert last_attempt is not None
    return last_attempt.model_copy(update={
        "generation_mode": f"{mode}_unverified",
        "explanation": (
            last_attempt.explanation
            + f"  [Verification flag — picked {last_verify.picked_label}, "
            f"marked {last_verify.expected_label}, confidence "
            f"{last_verify.confidence:.2f}.]"
        ),
    })


def _mcq_strict(
    course: Course, seed: dict, mode: str, llm: LLMClient, marks: int,
    cache: GenerationCache | None, use_cache: bool,
) -> Question:
    """Self-consistency: generate N candidates, return the verified one with
    highest confidence. Cache is bypassed for the per-candidate generations
    so we genuinely get different variants."""
    candidates: list[tuple[Question, VerifyResult]] = []
    for attempt in range(1, STRICT_CANDIDATE_COUNT + 1):
        q = _generate_one_mcq(
            course, seed, mode, llm, marks,
            cache=cache, use_cache=False,   # always fresh candidates
        )
        result = verify_mcq(q, llm)
        _audit_verify(seed["id"], f"{mode}_strict", attempt, result)
        candidates.append((q, result))

    # Prefer verified candidates; among them, highest confidence wins.
    verified = [(q, r) for q, r in candidates if r.consistent]
    pool = verified or candidates
    pool.sort(key=lambda t: -t[1].confidence)
    winner, winner_result = pool[0]
    if not winner_result.consistent:
        # No candidate verified — flag the winner.
        return winner.model_copy(update={
            "generation_mode": f"{mode}_strict_unverified",
        })
    return winner.model_copy(update={
        "generation_mode": f"{mode}_strict",
    })


# ---------------------------------------------------------------------------
# Cache plumbing
# ---------------------------------------------------------------------------
def _task_for(section: Section, mode: str) -> str:
    """Map (section, mode) onto the task name used in llm_profile.yaml."""
    if mode == "buggy_pytorch":
        return "programming_bug"
    return f"{section.lower()}_{mode}"


def _llm_then_cache(
    llm: LLMClient,
    *, seed_id: str, mode: str, task: str,
    system: str, user: str,
    cache: GenerationCache | None, use_cache: bool,
    response_schema: dict | None = None,
) -> dict:
    """Look up the cache, fall back to LLM, write back on miss.

    Returns the raw LLM JSON dict (not a Question — caller still builds
    the Question to preserve fresh ids / metadata even on cache hits).
    """
    model, temperature = llm.resolve(task) if hasattr(llm, "resolve") else (MODEL_VARIATION, 0.0)
    key: CacheKey = GenerationCache.build_key(
        seed_id=seed_id, mode=mode, model=model, temperature=temperature,
    )
    if cache is not None and use_cache:
        hit = cache.get(key)
        if hit is not None:
            return hit
    resp = llm.complete_json(
        system=system, user=user, model=model, task=task,
        response_schema=response_schema,
    )
    if cache is not None:
        cache.put(key, resp)
    return resp


# ---------------------------------------------------------------------------
# Mode implementations
# ---------------------------------------------------------------------------
def _replay(seed: dict, section: Section, marks: int) -> Question:
    if section == "MCQ":
        raise ValueError(
            "replay mode cannot build an MCQ without distractors — "
            "use rephrase for MCQ sections."
        )
    return Question(
        id=_gen_id(seed["id"], "replay"),
        section=section,
        topic_id=seed["topic_id"],
        prompt=seed["question"],
        reference_answer=seed["canonical_answer"] or "",
        marks=marks,
        explanation=(
            f"Verbatim revision question from Topic {seed['topic_id']} "
            f"({seed['topic_name']})."
        ),
        source_seed_id=seed["id"],
        generation_mode="replay",
    )


def _rephrase(
    course: Course, seed: dict, section: Section, llm: LLMClient, marks: int,
    cache: GenerationCache | None, use_cache: bool,
) -> Question:
    # `topic_name` comes from exam_config.yaml (curated by the course owner)
    # so it's trusted. Everything from the bank entry is wrapped in <seed>
    # tags + sanitised so bank content can't break out of the data span.
    topic_name = course.topic(seed["topic_id"]).name
    canonical = seed["canonical_answer"] or ""
    discipline, student = prompts.frame_discipline(course.config.course_name)
    from_doc = _is_from_document(seed)

    if section == "MCQ":
        if from_doc:
            user = prompts.MCQ_FROM_CONTENT.format(
                topic_name=topic_name,
                source_file=_document_source_label(seed),
                passage=wrap_as_seed(canonical),
                student=student,
            )
        else:
            user = prompts.MCQ_REPHRASE.format(
                topic_name=topic_name,
                seed_question=wrap_as_seed(seed["question"]),
                canonical_answer=wrap_as_seed(canonical),
                student=student,
            )
        resp = _llm_then_cache(
            llm,
            seed_id=seed["id"], mode="rephrase", task="mcq_rephrase",
            system=prompts.mcq_system(course.config.course_name), user=user,
            cache=cache, use_cache=use_cache,
            response_schema=MCQ_RESPONSE_SCHEMA,
        )
        question = _question_from_mcq_response(resp, seed, mode="rephrase", marks=marks)
        return _annotate_explanation_with_source(question, seed)

    if section == "SHORT":
        if from_doc:
            user = prompts.SHORT_FROM_CONTENT.format(
                topic_name=topic_name,
                source_file=_document_source_label(seed),
                passage=wrap_as_seed(canonical),
            )
        else:
            user = prompts.SHORT_REPHRASE.format(
                topic_name=topic_name,
                seed_question=wrap_as_seed(seed["question"]),
                canonical_answer=wrap_as_seed(canonical),
            )
        resp = _llm_then_cache(
            llm,
            seed_id=seed["id"], mode="rephrase", task="short_rephrase",
            system=prompts.short_system(course.config.course_name), user=user,
            cache=cache, use_cache=use_cache,
            response_schema=SHORT_RESPONSE_SCHEMA,
        )
        question = _question_from_short_response(resp, seed, mode="rephrase", marks=marks)
        return _annotate_explanation_with_source(question, seed)

    raise ValueError(f"rephrase mode unsupported for section {section!r}")


def _synthesise(
    course: Course, seed: dict, section: Section, llm: LLMClient, marks: int,
    cache: GenerationCache | None, use_cache: bool,
) -> Question:
    topic_name = course.topic(seed["topic_id"]).name
    one_liner = _one_liner_for_topic(course, seed["question"])
    discipline, student = prompts.frame_discipline(course.config.course_name)
    from_doc = _is_from_document(seed)

    if section == "MCQ":
        if from_doc:
            # For document-derived seeds the passage IS the reference —
            # there is no separate "different angle" prompt. Use the same
            # MCQ_FROM_CONTENT but mark mode="synthesise" so the cache key
            # stays distinct from the rephrase branch.
            user = prompts.MCQ_FROM_CONTENT.format(
                topic_name=topic_name,
                source_file=_document_source_label(seed),
                passage=wrap_as_seed(seed["canonical_answer"] or ""),
                student=student,
            )
        else:
            user = prompts.MCQ_SYNTHESISE.format(
                topic_name=topic_name,
                seed_question=wrap_as_seed(seed["question"]),
                one_liner=wrap_as_seed(one_liner or seed["canonical_answer"] or ""),
                discipline=discipline,
            )
        resp = _llm_then_cache(
            llm,
            seed_id=seed["id"], mode="synthesise", task="mcq_synthesise",
            system=prompts.mcq_system(course.config.course_name), user=user,
            cache=cache, use_cache=use_cache,
            response_schema=MCQ_RESPONSE_SCHEMA,
        )
        question = _question_from_mcq_response(resp, seed, mode="synthesise", marks=marks)
        return _annotate_explanation_with_source(question, seed)

    if section == "SHORT":
        if from_doc:
            user = prompts.SHORT_FROM_CONTENT.format(
                topic_name=topic_name,
                source_file=_document_source_label(seed),
                passage=wrap_as_seed(seed["canonical_answer"] or ""),
            )
        else:
            user = prompts.SHORT_REPHRASE.format(
                topic_name=topic_name,
                seed_question="(synthesise a new question for this topic)",
                canonical_answer=wrap_as_seed(one_liner or seed["canonical_answer"] or ""),
            )
        resp = _llm_then_cache(
            llm,
            seed_id=seed["id"], mode="synthesise", task="short_synthesise",
            system=prompts.short_system(course.config.course_name), user=user,
            cache=cache, use_cache=use_cache,
            response_schema=SHORT_RESPONSE_SCHEMA,
        )
        question = _question_from_short_response(resp, seed, mode="synthesise", marks=marks)
        return _annotate_explanation_with_source(question, seed)

    raise ValueError(f"synthesise mode unsupported for section {section!r}")


def _buggy_pytorch(
    seed: dict, llm: LLMClient, rng: random.Random | None, marks: int,
    cache: GenerationCache | None, use_cache: bool,
) -> Question:
    r = rng or random
    category = r.choice(prompts.BUG_CATEGORIES)
    user = prompts.PROGRAMMING_BUGGY.format(bug_category=category)
    resp = _llm_then_cache(
        llm,
        seed_id=seed["id"], mode="buggy_pytorch", task="programming_bug",
        system=prompts.PROGRAMMING_SYSTEM, user=user,
        cache=cache, use_cache=use_cache,
        response_schema=PROGRAMMING_RESPONSE_SCHEMA,
    )
    return Question(
        id=_gen_id(seed["id"], "buggy"),
        section="PROGRAMMING",
        topic_id=seed["topic_id"],
        prompt=resp["prompt"],
        reference_answer=resp["reference_answer"],
        marks=marks,
        explanation=resp["explanation"],
        source_seed_id=seed["id"],
        generation_mode="buggy_pytorch",
        code=resp["code"],
        bug_location=resp["bug_location"],
        bug_category=resp.get("bug_category", category),
    )


# ---------------------------------------------------------------------------
# Response -> Question construction
# ---------------------------------------------------------------------------
def _normalise_mcq_response(resp: dict) -> dict:
    """Patch minor MCQ response omissions from small local models.

    Hosted models usually follow the prompt exactly. Small local models can
    produce valid JSON while leaving a wrong-option distractor reason empty.
    Keep the paper build alive, but make the fallback reason obvious enough
    that a teacher reviewing the output can spot it.
    """
    options = resp.get("options")
    if not isinstance(options, list):
        return resp
    labels = ["A", "B", "C", "D"]
    for idx, option in enumerate(options):
        if not isinstance(option, dict):
            continue
        option.setdefault("label", labels[idx] if idx < len(labels) else str(idx + 1))
        if option.get("is_correct") is True:
            option["distractor_reason"] = None
            continue
        reason = option.get("distractor_reason")
        if not isinstance(reason, str) or not reason.strip():
            option["distractor_reason"] = (
                "Review this distractor: the model omitted a specific reason."
            )
        else:
            option["distractor_reason"] = reason.strip()
    return resp


def _question_from_mcq_response(resp: dict, seed: dict, mode: str, marks: int) -> Question:
    resp = _normalise_mcq_response(resp)
    options = [MCQOption(**o) for o in resp["options"]]
    correct = next(o for o in options if o.is_correct)
    return Question(
        id=_gen_id(seed["id"], mode),
        section="MCQ",
        topic_id=seed["topic_id"],
        prompt=resp["prompt"],
        reference_answer=correct.text,
        marks=marks,
        explanation=resp["explanation"],
        source_seed_id=seed["id"],
        generation_mode=mode,
        options=options,
    )


def _question_from_short_response(resp: dict, seed: dict, mode: str, marks: int) -> Question:
    return Question(
        id=_gen_id(seed["id"], mode),
        section="SHORT",
        topic_id=seed["topic_id"],
        prompt=resp["prompt"],
        reference_answer=resp["reference_answer"],
        marks=marks,
        explanation=resp["explanation"],
        source_seed_id=seed["id"],
        generation_mode=mode,
        rubric=resp.get("rubric"),
    )
