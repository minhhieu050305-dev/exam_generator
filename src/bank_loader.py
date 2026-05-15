"""Parse a pair of revision .docx files into a structured `question_bank.json`
for one course.

Usage:
    python -m src.bank_loader \
        --course user_data/imported-course \
        --revision "/path/to/Extended Exam Revision Question List.docx" \
        --guide    "/path/to/Final_Exam_Study_Guide.docx"

Writes into the course directory:
    question_bank.json       one entry per revision question, with canonical answer
    question_bank.raw.json   pre-post-pass snapshot for diffing
    one_liners.json          concept -> one-line answer cheat-sheet rows

Topic priorities live in `exam_config.yaml`, not in a separate `topics.json`.
The bank's `priority` field is the per-question (!) marker from the .docx,
which is independent of the per-topic HIGH/MED/LOW priority in the config.

Strategy:
  1. Walk the revision list paragraphs in order. Each "Topic N. <name>"
     starts a new topic; every following paragraph is a question.
  2. Walk the study guide. Inside section 5 the paragraphs alternate
     question / "Hint: <answer>" — match by similarity, fall back ordinally.
  3. For each revision question, attach the matched canonical_answer.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from dataclasses import dataclass, field, asdict
from pathlib import Path

from docx import Document

# ----------------------------------------------------------------------
# Regex
# ----------------------------------------------------------------------
# Topic header in the revision list: "Topic 4. Convolutional neural networks (CNNs)"
RE_TOPIC_REV = re.compile(r"^\s*Topic\s+(\d{1,2})\.\s*(.+?)\s*$")
# Topic header in the study guide: "Topic 4 -- Convolutional Neural Networks ..." or
# "Topic 4 - Convolutional Neural Networks" or with em-dash.
RE_TOPIC_GUIDE = re.compile(r"^\s*Topic\s+(\d{1,2})\s*[-–—]+\s*(.+?)\s*$")
# Priority markers at the start of a question line.
RE_HIGH_PREFIX = re.compile(r"^\s*\(\s*!\s*\)\s*")
RE_INFO_PREFIX = re.compile(r"^\s*\(\s*i\s*\)\s*")
# Star prefix in the study guide question lines.
RE_STAR_PREFIX = re.compile(r"^\s*[★☆○●▪]\s*")
RE_HINT = re.compile(r"^\s*Hint:\s*(.+?)\s*$", re.IGNORECASE)


# ----------------------------------------------------------------------
# Dataclasses
# ----------------------------------------------------------------------
@dataclass
class BankEntry:
    id: str
    topic_id: int
    topic_name: str
    priority: str  # "high" | "normal"
    question: str
    canonical_answer: str | None
    tags: list[str] = field(default_factory=list)


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------
def _read_paragraphs(path: Path) -> list[str]:
    """Return non-empty stripped paragraph text from a .docx."""
    doc = Document(path)
    return [p.text.strip() for p in doc.paragraphs if p.text and p.text.strip()]


def _strip_priority(line: str) -> tuple[str, str]:
    """Return (priority, clean_text) for a revision-list question line."""
    if RE_HIGH_PREFIX.match(line):
        return "high", RE_HIGH_PREFIX.sub("", line).strip()
    if RE_INFO_PREFIX.match(line):
        return "normal", RE_INFO_PREFIX.sub("", line).strip()
    return "normal", line.strip()


def _strip_star(line: str) -> str:
    return RE_STAR_PREFIX.sub("", line).strip()


def _slug_tag(topic_name: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", topic_name.lower()).strip("-")
    return s[:40]


# ----------------------------------------------------------------------
# Revision-list parse
# ----------------------------------------------------------------------
@dataclass
class TopicBlock:
    topic_id: int
    name: str
    questions: list[tuple[str, str]]  # (priority, question_text)


def parse_revision_list(path: Path) -> list[TopicBlock]:
    paragraphs = _read_paragraphs(path)
    blocks: list[TopicBlock] = []
    current: TopicBlock | None = None
    for line in paragraphs:
        m = RE_TOPIC_REV.match(line)
        if m:
            if current is not None:
                blocks.append(current)
            current = TopicBlock(
                topic_id=int(m.group(1)),
                name=m.group(2).strip(),
                questions=[],
            )
            continue
        # Skip the legend / title paragraphs that appear before topic 1.
        if current is None:
            continue
        # Skip any stray heading-like lines that aren't questions.
        if line.lower().startswith("topic "):
            continue
        priority, text = _strip_priority(line)
        if not text:
            continue
        current.questions.append((priority, text))
    if current is not None:
        blocks.append(current)
    return blocks


# ----------------------------------------------------------------------
# Study-guide parse: build {topic_id: [hint, hint, ...]} in order
# ----------------------------------------------------------------------
def parse_guide_hints(path: Path) -> dict[int, list[tuple[str, str]]]:
    """Return {topic_id: [(question_paraphrase, hint), ...]} in document order."""
    paragraphs = _read_paragraphs(path)
    out: dict[int, list[tuple[str, str]]] = {}
    current_topic: int | None = None
    pending_question: str | None = None
    for line in paragraphs:
        m = RE_TOPIC_GUIDE.match(line)
        if m:
            current_topic = int(m.group(1))
            out.setdefault(current_topic, [])
            pending_question = None
            continue
        if current_topic is None:
            continue
        h = RE_HINT.match(line)
        if h:
            hint_text = h.group(1).strip()
            q = pending_question or ""
            out[current_topic].append((q, hint_text))
            pending_question = None
            continue
        # Otherwise treat as a candidate question line (the one ABOVE the
        # next Hint). Strip a leading star/circle marker if present.
        cleaned = _strip_star(line)
        if cleaned:
            pending_question = cleaned
    return out


# ----------------------------------------------------------------------
# Study-guide tables: topics priority + one-liners
# ----------------------------------------------------------------------
def parse_guide_tables(
    path: Path,
) -> tuple[list[dict], list[dict]]:
    """Return (priority_rows, one_liner_rows)."""
    doc = Document(path)
    priority_rows: list[dict] = []
    one_liner_rows: list[dict] = []
    for table in doc.tables:
        if not table.rows:
            continue
        header = [c.text.strip().lower() for c in table.rows[0].cells]
        # Priority topic map table: columns Priority/Topic/Starred Qs/Why ...
        if "priority" in header and any("topic" in h for h in header):
            for row in table.rows[1:]:
                cells = [c.text.strip() for c in row.cells]
                if len(cells) < 4 or not cells[0]:
                    continue
                priority_rows.append(
                    {
                        "priority": cells[0],
                        "topic": cells[1],
                        "starred_count": cells[2],
                        "why": cells[3],
                    }
                )
        # One-liner cheat sheet: Concept / One-line answer
        elif "concept" in header:
            for row in table.rows[1:]:
                cells = [c.text.strip() for c in row.cells]
                if len(cells) < 2 or not cells[0]:
                    continue
                one_liner_rows.append(
                    {"concept": cells[0], "answer": cells[1]}
                )
    return priority_rows, one_liner_rows


# ----------------------------------------------------------------------
# Merge: revision questions + study-guide hints
# ----------------------------------------------------------------------
_STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
    "to", "of", "in", "on", "for", "with", "and", "or", "but", "if", "then",
    "do", "does", "did", "how", "what", "why", "when", "where", "which", "who",
    "we", "our", "your", "you", "i", "it", "its", "this", "that", "these", "those",
    "as", "at", "by", "from", "into", "than", "so", "not", "no", "can", "should",
    "would", "could", "will", "have", "has", "had", "use", "using", "used",
    "some", "any", "more", "most", "all",
}


def _tokens(text: str) -> set[str]:
    """Content tokens for similarity comparison."""
    words = re.findall(r"[a-z0-9]+", text.lower())
    return {w for w in words if w not in _STOPWORDS and len(w) > 1}


def _similarity(a: str, b: str) -> float:
    """Jaccard similarity of content tokens. 0.0 when either side is empty."""
    ta, tb = _tokens(a), _tokens(b)
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


@dataclass
class HintAssignment:
    canonical_answer: str | None
    score: float  # Jaccard score (0.0 if ordinal-fallback or unmatched)
    source: str  # "similarity" | "ordinal_fallback" | "unmatched"


def _align_hints(
    questions: list[str], hints: list[tuple[str, str]]
) -> list[HintAssignment]:
    """Greedy similarity match of revision questions to guide hint pairs.

    The guide sometimes merges or splits revision questions, so pure ordinal
    matching mis-pairs the tail of a topic. Greedy matching by Jaccard
    similarity on (rev_question vs guide_paraphrase) recovers those cases.
    Returns a list parallel to `questions` with assignment + score + source.
    """
    available = list(range(len(hints)))
    # Score each (rev_q, hint_pair) pair. Primary signal is similarity to
    # the guide's question paraphrase (sometimes a verbatim copy). Fall
    # back to the hint text when the paraphrase carries no content tokens.
    scores: list[list[float]] = []
    for q in questions:
        row: list[float] = []
        for hq, ht in hints:
            primary = _similarity(q, hq)
            row.append(primary if primary > 0 else _similarity(q, ht) * 0.5)
        scores.append(row)

    # Pass 1: greedy similarity matching above a threshold.
    sim_assign: dict[int, tuple[int, float]] = {}  # qi -> (hi, score)
    pairs: list[tuple[float, int, int]] = []
    for qi, row in enumerate(scores):
        for hi, s in enumerate(row):
            pairs.append((s, qi, hi))
    pairs.sort(reverse=True)
    used_q: set[int] = set()
    used_h: set[int] = set()
    MIN_SIM = 0.15
    for s, qi, hi in pairs:
        if s < MIN_SIM:
            break
        if qi in used_q or hi in used_h:
            continue
        sim_assign[qi] = (hi, s)
        used_q.add(qi)
        used_h.add(hi)

    # Pass 2: ordinal fill for leftovers (e.g. "graph neural networks" vs
    # "GNNs" share no content tokens but are obviously the same question).
    ordinal_assign: dict[int, int] = {}
    leftover_q = [qi for qi in range(len(questions)) if qi not in used_q]
    leftover_h = [hi for hi in range(len(hints)) if hi not in used_h]
    for qi, hi in zip(leftover_q, leftover_h):
        ordinal_assign[qi] = hi

    results: list[HintAssignment] = []
    for qi in range(len(questions)):
        if qi in sim_assign:
            hi, score = sim_assign[qi]
            results.append(HintAssignment(hints[hi][1], score, "similarity"))
        elif qi in ordinal_assign:
            hi = ordinal_assign[qi]
            results.append(HintAssignment(hints[hi][1], 0.0, "ordinal_fallback"))
        else:
            results.append(HintAssignment(None, 0.0, "unmatched"))
    return results


@dataclass
class AuditRow:
    entry_id: str
    topic_name: str
    question: str
    canonical_answer: str | None
    score: float
    source: str


def build_bank(
    revision_blocks: list[TopicBlock],
    guide_hints: dict[int, list[tuple[str, str]]],
) -> tuple[list[BankEntry], list[AuditRow]]:
    """Return (raw entries, full audit log).

    Audit log has one row per question, so callers can filter for suspicious
    matches without recomputing alignment.
    """
    entries: list[BankEntry] = []
    audit: list[AuditRow] = []
    for block in revision_blocks:
        hints = guide_hints.get(block.topic_id, [])
        tag = _slug_tag(block.name)
        question_texts = [q for _, q in block.questions]
        aligned = _align_hints(question_texts, hints)
        for idx, ((priority, qtext), assignment) in enumerate(
            zip(block.questions, aligned), start=1
        ):
            entry_id = f"T{block.topic_id}-Q{idx}"
            entries.append(
                BankEntry(
                    id=entry_id,
                    topic_id=block.topic_id,
                    topic_name=block.name,
                    priority=priority,
                    question=qtext,
                    canonical_answer=assignment.canonical_answer,
                    tags=[tag],
                )
            )
            audit.append(
                AuditRow(
                    entry_id=entry_id,
                    topic_name=block.name,
                    question=qtext,
                    canonical_answer=assignment.canonical_answer,
                    score=assignment.score,
                    source=assignment.source,
                )
            )
    return entries, audit


def fill_orphans(entries: list[BankEntry]) -> int:
    """Copy the canonical_answer from the nearest in-topic sibling for any
    entry that still has none. Mutates `entries` in place. Returns the
    number of entries filled.

    The guide sometimes merges two revision questions into one hint (e.g.
    "image / text tasks DL handles" covers both T1-Q3 and T1-Q4). The
    merged hint is correct for both, so inheriting it is not fabrication.
    Tagged with "inherited_from_sibling" so it is auditable downstream.
    """
    by_topic: dict[int, list[BankEntry]] = defaultdict(list)
    for e in entries:
        by_topic[e.topic_id].append(e)

    filled = 0
    for topic_entries in by_topic.values():
        n = len(topic_entries)
        for i, e in enumerate(topic_entries):
            if e.canonical_answer is not None:
                continue
            # Walk outward: 1+, 1-, 2+, 2-, ... preferring forward neighbour.
            picked: BankEntry | None = None
            for offset in range(1, n):
                for direction in (1, -1):
                    j = i + offset * direction
                    if 0 <= j < n and topic_entries[j].canonical_answer is not None:
                        picked = topic_entries[j]
                        break
                if picked is not None:
                    break
            if picked is not None:
                e.canonical_answer = picked.canonical_answer
                if "inherited_from_sibling" not in e.tags:
                    e.tags.append("inherited_from_sibling")
                filled += 1
    return filled


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------
SUSPICIOUS_THRESHOLD = 0.4


def _log_suspicious(audit: list[AuditRow]) -> None:
    rows = [
        a for a in audit
        if a.source != "similarity" or a.score < SUSPICIOUS_THRESHOLD
    ]
    if not rows:
        print("\nNo suspicious matches (all hints matched with similarity >= 0.4).")
        return
    print(f"\nSuspicious matches ({len(rows)} rows, similarity < {SUSPICIOUS_THRESHOLD} or fallback) — review:")
    print(f"  {'ENTRY':<8} {'SRC':<18} {'SCORE':>5}  QUESTION / ANSWER")
    print(f"  {'-'*8} {'-'*18} {'-'*5}  {'-'*60}")
    for a in rows:
        ans = (a.canonical_answer or "<none>")
        ans_short = ans[:70] + ("..." if len(ans) > 70 else "")
        q_short = a.question[:70] + ("..." if len(a.question) > 70 else "")
        print(f"  {a.entry_id:<8} {a.source:<18} {a.score:>5.2f}  Q: {q_short}")
        print(f"  {'':<8} {'':<18} {'':<5}  A: {ans_short}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--course", required=True, type=Path,
                        help="Course directory to write JSON outputs into")
    parser.add_argument("--revision", required=True, type=Path,
                        help="Path to the revision-list .docx")
    parser.add_argument("--guide", required=True, type=Path,
                        help="Path to the study-guide .docx")
    args = parser.parse_args()

    course_dir: Path = args.course.expanduser().resolve()
    course_dir.mkdir(parents=True, exist_ok=True)

    print(f"Parsing {args.revision.name} ...")
    revision_blocks = parse_revision_list(args.revision)
    print(
        f"  -> {len(revision_blocks)} topics, "
        f"{sum(len(b.questions) for b in revision_blocks)} questions"
    )

    print(f"Parsing {args.guide.name} ...")
    guide_hints = parse_guide_hints(args.guide)
    priority_rows, one_liner_rows = parse_guide_tables(args.guide)
    print(
        f"  -> hints for {len(guide_hints)} topics, "
        f"{len(priority_rows)} priority rows, "
        f"{len(one_liner_rows)} one-liners"
    )

    entries, audit = build_bank(revision_blocks, guide_hints)

    bank_path = course_dir / "question_bank.json"
    raw_path = course_dir / "question_bank.raw.json"
    one_liners_path = course_dir / "one_liners.json"

    # 1. Snapshot the pre-post-pass bank so we can diff later.
    with raw_path.open("w", encoding="utf-8") as f:
        json.dump([asdict(e) for e in entries], f, indent=2, ensure_ascii=False)

    # 2. Post-pass: copy merged hints from in-topic sibling.
    filled = fill_orphans(entries)

    with bank_path.open("w", encoding="utf-8") as f:
        json.dump([asdict(e) for e in entries], f, indent=2, ensure_ascii=False)
    with one_liners_path.open("w", encoding="utf-8") as f:
        json.dump(one_liner_rows, f, indent=2, ensure_ascii=False)

    with_answer = sum(1 for e in entries if e.canonical_answer)
    high = sum(1 for e in entries if e.priority == "high")
    inherited = sum(1 for e in entries if "inherited_from_sibling" in e.tags)
    print()
    print(f"Wrote {raw_path}  (pre-post-pass snapshot)")
    print(f"Wrote {bank_path}")
    print(f"  {len(entries)} entries  |  {with_answer} with canonical_answer  |  {high} high-priority  |  {inherited} inherited-from-sibling")
    print(f"  Orphans filled by post-pass: {filled}")
    print(f"Wrote {one_liners_path}  ({len(one_liner_rows)} one-liners)")
    print()
    print("NOTE: per-topic HIGH/MED/LOW priority lives in exam_config.yaml,")
    print(f"      not in a separate topics.json. Add topics to {course_dir / 'exam_config.yaml'}.")
    if priority_rows:
        print(f"      Detected {len(priority_rows)} priority hints from the guide tables.")

    _log_suspicious(audit)


if __name__ == "__main__":
    main()
