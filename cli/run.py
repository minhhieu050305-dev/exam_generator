"""CLI runner — practice and exam modes with rich-rendered output.

  python -m cli.run --course examples/demo  --mode practice
  python -m cli.run --course user_data/imported-course  --mode exam --seed 42

The hard work lives in src/. This module is pure orchestration: it
renders questions, takes input, and prints graded explanations. All I/O is
parameterised on `answer_fn` so tests / demos can drive it without
keyboard input.
"""
from __future__ import annotations

import argparse
import random
import time
from pathlib import Path
from typing import Callable

from rich.console import Console
from rich.live import Live
from rich.panel import Panel
from rich.prompt import Prompt
from rich.rule import Rule
from rich.table import Table

from src.cache import GenerationCache
from src.config import Course
from src.exam_session import build_paper, topic_coverage
from src.explain import Explanation, explain
from src.generator import (
    LLMClient,
    generate,
    make_llm,
    sample_mode,
)
from src.llm import warm_up
from src.grader import GradeResult, grade_mcq, grade_programming, grade_short
from src.schemas import ExamPaper, Question

console = Console()

# Sentinel returned by an answer_fn to break a practice loop early.
QUIT = "__quit__"


# ---------------------------------------------------------------------------
# Streaming preview — show JSON arriving from a slow local model so the
# terminal isn't blank for 20 seconds. Drops to a no-op if the LLM doesn't
# expose `complete_json_stream`.
# ---------------------------------------------------------------------------
def stream_preview(
    llm: LLMClient,
    *,
    system: str,
    user: str,
    title: str = "Generating...",
    task: str | None = None,
) -> str:
    """Render streamed chunks into a Live panel; return the accumulated text."""
    if not hasattr(llm, "complete_json_stream"):
        return ""
    buf: list[str] = []
    with Live(
        Panel("", title=title, border_style="yellow"),
        console=console, refresh_per_second=8,
    ) as live:
        for chunk in llm.complete_json_stream(system=system, user=user, task=task):
            buf.append(chunk)
            # Trim to last ~700 chars so the panel doesn't overflow.
            shown = "".join(buf)[-700:]
            live.update(Panel(shown, title=title, border_style="yellow"))
    return "".join(buf)


# ---------------------------------------------------------------------------
# Rendering helpers
# ---------------------------------------------------------------------------
def render_question(question: Question, topic_name: str = "") -> None:
    title = f"{question.section}  ({question.marks} marks)"
    if topic_name:
        title += f"   Topic: {topic_name}"
    console.print(Panel(question.prompt, title=title, border_style="cyan"))

    if question.section == "MCQ":
        assert question.options is not None
        for opt in question.options:
            console.print(f"  [bold]{opt.label}.[/bold] {opt.text}")
    elif question.section == "PROGRAMMING":
        assert question.code is not None
        console.print(Panel(question.code, title="Code", border_style="yellow"))


def render_result(grade: GradeResult, exp: Explanation) -> None:
    border = "green" if grade.correct else "red"
    head = "✓ Correct" if grade.correct else "✗ Incorrect"
    title = f"{head}   {grade.score}/{grade.max_score}"
    console.print(Panel(exp.to_text(), title=title, border_style=border))


# ---------------------------------------------------------------------------
# Practice mode — endless single-question loop on one topic
# ---------------------------------------------------------------------------
def practice_one(
    course: Course,
    topic: int | None,
    llm: LLMClient,
    rng: random.Random,
    answer_fn: Callable[[Question], str],
    cache: GenerationCache | None = None,
    use_cache: bool = True,
) -> tuple[Question, GradeResult]:
    """Generate one MCQ practice question, take an answer, grade + explain."""
    pool = [e for e in course.bank() if topic is None or e["topic_id"] == topic]
    if not pool:
        raise ValueError(f"No bank entries for topic {topic}")
    seed_entry = rng.choice(pool)

    mode = sample_mode("MCQ", rng=rng)
    if mode == "replay":
        mode = "rephrase"  # MCQ replay would have no distractors

    mcq_spec = course.config.section("MCQ")
    marks = mcq_spec.per_question_marks()[0]
    question = generate(
        course=course,
        seed_id=seed_entry["id"],
        section="MCQ",
        marks=marks,
        mode=mode,
        llm=llm,
        rng=rng,
        cache=cache,
        use_cache=use_cache,
    )
    render_question(question, topic_name=course.topic(seed_entry["topic_id"]).name)
    student_label = answer_fn(question)
    grade = grade_mcq(question, student_label)
    exp = explain(question, grade, course)
    render_result(grade, exp)
    return question, grade


def practice_loop(
    course: Course,
    topic: int | None,
    llm: LLMClient,
    seed: int | None = None,
    max_questions: int | None = None,
    answer_fn: Callable[[Question], str] | None = None,
    use_cache: bool = True,
) -> None:
    rng = random.Random(seed)
    answer_fn = answer_fn or _default_mcq_input
    cache = GenerationCache.for_course(course.path)

    count = 0
    correct = 0
    while max_questions is None or count < max_questions:
        _, grade = practice_one(course, topic, llm, rng, answer_fn, cache, use_cache)
        count += 1
        if grade.correct:
            correct += 1
        if max_questions is None:
            cont = Prompt.ask("\n[dim]Another? (Y/n)[/dim]", default="Y").strip().lower()
            if cont in ("n", "no", "q", "quit"):
                break
        console.print(Rule(style="dim"))

    console.print(f"\nPractice score: [bold]{correct}/{count}[/bold]")


def _default_mcq_input(_: Question) -> str:
    return Prompt.ask("Your answer", choices=["A", "B", "C", "D"]).upper()


# ---------------------------------------------------------------------------
# Exam mode — full 120-mark paper
# ---------------------------------------------------------------------------
def exam_loop(
    course: Course,
    seed: int | None,
    llm: LLMClient,
    answer_fns: dict[str, Callable[[Question], str | tuple[str, str]]] | None = None,
    use_cache: bool = True,
    strict: bool = False,
) -> None:
    """Build a paper, walk every question, render the final scorecard."""
    answer_fns = answer_fns or _default_answer_fns()
    label = " [strict]" if strict else ""
    console.print(f"[bold]Building exam paper for {course.config.course_name}{label}...[/bold]")
    start = time.time()
    paper = build_paper(course=course, seed=seed, llm=llm,
                        use_cache=use_cache, strict=strict)

    section_str = " + ".join(
        f"{len(getattr(paper, s.name.lower()))} {s.name}" for s in course.config.sections
    )
    console.print(
        f"Paper built  |  {section_str}  |  "
        f"{sum(q.marks for q in paper.mcq + paper.short + paper.programming)} marks  |  "
        f"covers {len(topic_coverage(paper))} topics"
    )
    console.print(Rule("Section A — Multiple Choice", style="cyan"))

    grades: list[GradeResult] = []
    if paper.mcq:
        console.print(Rule("Section A — Multiple Choice", style="cyan"))
    for i, q in enumerate(paper.mcq, start=1):
        console.print(f"\n[dim]Q{i}/{len(paper.mcq)}[/dim]")
        render_question(q)
        student = answer_fns["MCQ"](q)
        grade = grade_mcq(q, student)
        grades.append(grade)
        render_result(grade, explain(q, grade, course))

    if paper.short:
        console.print(Rule("Section B — Short Answer", style="cyan"))
    for i, q in enumerate(paper.short, start=1):
        console.print(f"\n[dim]Short {i}/{len(paper.short)}[/dim]")
        render_question(q)
        student = answer_fns["SHORT"](q)
        grade = grade_short(q, student, llm, course)
        grades.append(grade)
        render_result(grade, explain(q, grade, course))

    if paper.programming:
        console.print(Rule("Section C — Programming", style="cyan"))
    for q in paper.programming:
        render_question(q)
        bug, fix = answer_fns["PROGRAMMING"](q)
        grade = grade_programming(q, bug, fix, llm)
        grades.append(grade)
        render_result(grade, explain(q, grade, course))

    _render_scorecard(paper, grades, elapsed_seconds=time.time() - start)


def _render_scorecard(
    paper: ExamPaper, grades: list[GradeResult], elapsed_seconds: float
) -> None:
    by_section = {"MCQ": [], "SHORT": [], "PROGRAMMING": []}
    for g in grades:
        by_section[g.section].append(g)

    table = Table(title="Scorecard")
    table.add_column("Section")
    table.add_column("Score", justify="right")
    table.add_column("Possible", justify="right")
    table.add_column("Correct", justify="right")
    total_score = 0.0
    total_possible = 0
    for sec, gs in by_section.items():
        score = sum(g.score for g in gs)
        possible = sum(g.max_score for g in gs)
        n_correct = sum(1 for g in gs if g.correct)
        total_score += score
        total_possible += possible
        table.add_row(sec, f"{score:g}", f"{possible}", f"{n_correct}/{len(gs)}")
    table.add_row("[bold]TOTAL[/bold]", f"[bold]{total_score:g}[/bold]", f"[bold]{total_possible}[/bold]", "")
    console.print(table)
    minutes = int(elapsed_seconds // 60)
    seconds = int(elapsed_seconds % 60)
    console.print(f"\nElapsed: {minutes}m {seconds}s  (target was 120m)")


def _default_answer_fns() -> dict:
    def mcq_in(_q: Question) -> str:
        return Prompt.ask("Your answer", choices=["A", "B", "C", "D"]).upper()

    def short_in(_q: Question) -> str:
        console.print("[dim]Type your answer (single line, Enter to submit):[/dim]")
        return Prompt.ask("")

    def prog_in(_q: Question) -> tuple[str, str]:
        console.print("[dim]Bug location:[/dim]")
        bug = Prompt.ask("")
        console.print("[dim]Your fix:[/dim]")
        fix = Prompt.ask("")
        return bug, fix

    return {"MCQ": mcq_in, "SHORT": short_in, "PROGRAMMING": prog_in}


# ---------------------------------------------------------------------------
# CLI entry
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Exam question generator")
    parser.add_argument("--course", required=True, type=Path,
                        help="Path to course directory (must contain exam_config.yaml)")
    parser.add_argument("--mode", choices=["practice", "exam"], required=True)
    parser.add_argument("--topic", type=int, default=None,
                        help="Restrict sampling to this topic id (practice or exam)")
    parser.add_argument("--seed", type=int, default=None, help="Deterministic seed")
    parser.add_argument("--max-questions", type=int, default=None,
                        help="Limit practice loop length")
    parser.add_argument("--rebuild-cache", action="store_true",
                        help="Ignore cached generations; force a fresh LLM call.")
    parser.add_argument("--strict", action="store_true",
                        help=("Exam mode: generate each MCQ 3x and pick the "
                              "highest-confidence verified variant. 3x API cost."))
    args = parser.parse_args()

    course = Course.load(args.course)
    llm = make_llm()
    # Pre-load the model so the first practice question doesn't pay cold-start
    # latency. Failure is silent — Ollama may not even be running yet.
    if warm_up(llm):
        console.print("[dim]model warm[/dim]")
    use_cache = not args.rebuild_cache
    if args.strict and args.mode != "exam":
        console.print("[yellow]warn: --strict is exam-only; ignored in practice mode[/yellow]")
    if args.mode == "practice":
        practice_loop(course, args.topic, llm,
                      seed=args.seed, max_questions=args.max_questions,
                      use_cache=use_cache)
    else:
        exam_loop(course, args.seed, llm, use_cache=use_cache, strict=args.strict)


if __name__ == "__main__":
    main()
