"""Pre-generate a 5-bullet grading rubric for every SHORT-eligible bank entry.

    python -m scripts.build_rubrics --course user_data/cse3001
    python -m scripts.build_rubrics --course examples/demo --limit 5
    python -m scripts.build_rubrics --course user_data/cse3001 --parallel 4

Writes `<course>/rubrics.json` keyed by bank entry id (e.g. "T4-Q3").

When `--parallel N` (or `OLLAMA_PARALLEL=N`) is given AND the LLM
exposes `complete_json_async`, requests are fanned out under a
semaphore. Drops the cse3001 build from ~10 minutes on a local 7B to
~2 minutes at parallel=4.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
from typing import Any

from src import prompts
from src.config import Course
from src.generator import LLMClient, make_llm, MODEL_VARIATION


def is_short_eligible(entry: dict) -> bool:
    if not entry.get("canonical_answer"):
        return False
    if "mcq_only" in entry.get("tags", []):
        return False
    return True


def _user_for(course: Course, entry: dict) -> str:
    topic_name = course.topic(entry["topic_id"]).name
    return prompts.RUBRIC_USER.format(
        topic_name=topic_name,
        question=entry["question"],
        canonical_answer=entry["canonical_answer"],
    )


def _coerce_rubric(resp: dict, entry_id: str) -> list[str]:
    rubric = resp.get("rubric")
    if not isinstance(rubric, list) or not rubric:
        raise ValueError(f"Rubric response for {entry_id} missing/empty: {resp!r}")
    return [str(b) for b in rubric]


def _save(out_path: Path, rubrics: dict[str, list[str]]) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(rubrics, f, indent=2, ensure_ascii=False)


# ---------------------------------------------------------------------------
# Sync path — preserved for FakeLLM tests + AnthropicLLM (no async client).
# ---------------------------------------------------------------------------
def build_rubrics(
    course: Course,
    llm: LLMClient,
    out_path: Path | None = None,
    existing: dict[str, list[str]] | None = None,
    verbose: bool = True,
    limit: int | None = None,
) -> dict[str, list[str]]:
    out_path = out_path or (course.path / "rubrics.json")
    rubrics: dict[str, list[str]] = dict(existing or {})
    eligible = [e for e in course.bank() if is_short_eligible(e)]
    todo = [e for e in eligible if e["id"] not in rubrics][: limit or None]

    if verbose:
        print(
            f"Course: {course.config.course_name}\n"
            f"Bank: {len(course.bank())} entries, {len(eligible)} SHORT-eligible, "
            f"{len(todo)} to generate (sync)"
        )

    for i, entry in enumerate(todo, start=1):
        resp = llm.complete_json(
            system=prompts.RUBRIC_SYSTEM,
            user=_user_for(course, entry),
            model=MODEL_VARIATION,
            task="rubric_build",
        )
        rubrics[entry["id"]] = _coerce_rubric(resp, entry["id"])
        if verbose and i % 10 == 0:
            print(f"  generated {i}/{len(todo)}")

    _save(out_path, rubrics)
    if verbose:
        print(f"Wrote {out_path}  ({len(rubrics)} rubrics)")
    return rubrics


# ---------------------------------------------------------------------------
# Async path — fans out concurrent Ollama calls under a semaphore.
# ---------------------------------------------------------------------------
async def _build_one_async(entry: dict, course: Course, llm: Any, sem: asyncio.Semaphore) -> tuple[str, list[str]]:
    async with sem:
        resp = await llm.complete_json_async(
            system=prompts.RUBRIC_SYSTEM,
            user=_user_for(course, entry),
            model=MODEL_VARIATION,
            task="rubric_build",
        )
    return entry["id"], _coerce_rubric(resp, entry["id"])


async def build_rubrics_async(
    course: Course,
    llm: Any,
    out_path: Path | None = None,
    existing: dict[str, list[str]] | None = None,
    verbose: bool = True,
    limit: int | None = None,
    parallel: int = 4,
) -> dict[str, list[str]]:
    out_path = out_path or (course.path / "rubrics.json")
    rubrics: dict[str, list[str]] = dict(existing or {})
    eligible = [e for e in course.bank() if is_short_eligible(e)]
    todo = [e for e in eligible if e["id"] not in rubrics][: limit or None]

    if verbose:
        print(
            f"Course: {course.config.course_name}\n"
            f"Bank: {len(course.bank())} entries, {len(eligible)} SHORT-eligible, "
            f"{len(todo)} to generate (parallel={parallel})"
        )

    sem = asyncio.Semaphore(parallel)
    coros = [_build_one_async(e, course, llm, sem) for e in todo]
    done = 0
    for fut in asyncio.as_completed(coros):
        entry_id, rubric = await fut
        rubrics[entry_id] = rubric
        done += 1
        if verbose and done % 10 == 0:
            print(f"  generated {done}/{len(todo)}")

    _save(out_path, rubrics)
    if verbose:
        print(f"Wrote {out_path}  ({len(rubrics)} rubrics)")
    return rubrics


# ---------------------------------------------------------------------------
# Entry point — pick sync vs async based on llm capabilities + --parallel.
# ---------------------------------------------------------------------------
def _load_existing(path: Path) -> dict[str, list[str]]:
    if not path.exists():
        return {}
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def main() -> None:
    parser = argparse.ArgumentParser(description="Pre-generate SHORT rubrics.")
    parser.add_argument("--course", required=True, type=Path,
                        help="Path to course directory")
    parser.add_argument("--force", action="store_true",
                        help="Regenerate every rubric, even cached ones.")
    parser.add_argument("--limit", type=int, default=None,
                        help="Process at most N entries (useful for smoke tests).")
    parser.add_argument(
        "--parallel", type=int,
        default=int(os.getenv("OLLAMA_PARALLEL", "1")),
        help="Concurrent in-flight requests (Ollama). 1 = sync. Default 1.",
    )
    args = parser.parse_args()

    course = Course.load(args.course)
    out_path = course.path / "rubrics.json"
    existing = {} if args.force else _load_existing(out_path)
    llm = make_llm()

    if args.parallel > 1 and hasattr(llm, "complete_json_async"):
        asyncio.run(build_rubrics_async(
            course, llm, out_path=out_path, existing=existing,
            limit=args.limit, parallel=args.parallel,
        ))
    else:
        if args.parallel > 1:
            print(f"[warn] backend has no async path; running sync at parallel=1")
        build_rubrics(
            course, llm, out_path=out_path, existing=existing, limit=args.limit,
        )


if __name__ == "__main__":
    main()
