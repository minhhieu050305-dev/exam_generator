"""Scaffold a new course directory under `user_data/<name>/`.

    python -m cli.init_course --name my_course

Drops three files:
    exam_config.yaml   — annotated template (copy of examples/demo)
    question_bank.json — empty array, ready to populate
    README.md          — how to fill the bank in

Refuses to overwrite an existing directory unless --force is given.
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEMO_DIR = PROJECT_ROOT / "examples" / "demo"
USER_DATA = PROJECT_ROOT / "user_data"

EXAM_CONFIG_TEMPLATE = """\
# Course config template. Every field below is required.
# Edit the placeholders and validate by running:
#   python -m cli.run --course user_data/{name} --mode practice
# (will fail until question_bank.json is populated).

course_name: "{name}"                  # human-readable; shown in CLI / web
total_marks: 100                       # must equal sum of section marks below
duration_minutes: 120                  # informational only

sections:
  # `name` must be MCQ, SHORT, or PROGRAMMING.
  # Set `count` + `marks_per_question` (int OR list of ints, length=count).
  - name: MCQ
    count: 10
    marks_per_question: 4              # uniform marks; 10 x 4 = 40
  - name: SHORT
    count: 4
    marks_per_question: [10, 10, 10, 10]  # explicit per-question marks; sums to 40
  - name: PROGRAMMING
    count: 1
    marks_per_question: 20

# Topics: HIGH/MED/LOW set the cross-topic sampling weight (3/2/1).
topics:
  - {{id: 1, name: "Topic one",   priority: high}}  # high|med|low
  - {{id: 2, name: "Topic two",   priority: med}}
  - {{id: 3, name: "Topic three", priority: low}}
"""

README_TEMPLATE = """\
# {name}

Course config + question bank live here. This directory is gitignored.

## Filling in the bank

`question_bank.json` is a JSON array. Each entry:

```json
{{
  "id": "T1-Q1",              // unique within this bank
  "topic_id": 1,              // must match an id in exam_config.yaml topics
  "topic_name": "Topic one",
  "priority": "high",         // "high" or "normal" — biases sampling within the topic
  "question": "...",
  "canonical_answer": "...",
  "tags": []
}}
```

Either hand-write entries (start with 10-20 from your highest-priority topic)
or run `python -m src.bank_loader --course user_data/{name} --revision ... --guide ...`
to parse a `.docx` revision list into this structure.

## After populating

```bash
# (optional) Cache short-answer rubrics so replay-mode grading is rich:
python -m scripts.build_rubrics --course user_data/{name}

# Practice on a single topic:
python -m cli.run --course user_data/{name} --mode practice --topic 1

# Full paper:
python -m cli.run --course user_data/{name} --mode exam --seed 42
```
"""


def init_course(name: str, force: bool = False) -> Path:
    course_dir = USER_DATA / name
    if course_dir.exists() and not force:
        raise FileExistsError(
            f"{course_dir} already exists. Use --force to overwrite."
        )
    course_dir.mkdir(parents=True, exist_ok=True)

    (course_dir / "exam_config.yaml").write_text(
        EXAM_CONFIG_TEMPLATE.format(name=name), encoding="utf-8"
    )
    (course_dir / "question_bank.json").write_text("[]\n", encoding="utf-8")
    (course_dir / "README.md").write_text(
        README_TEMPLATE.format(name=name), encoding="utf-8"
    )
    return course_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Scaffold a new course directory")
    parser.add_argument("--name", required=True,
                        help="Directory name under user_data/ (e.g. imported-course)")
    parser.add_argument("--force", action="store_true",
                        help="Overwrite if the directory already exists")
    args = parser.parse_args()

    path = init_course(args.name, force=args.force)
    print(f"Scaffolded {path.relative_to(PROJECT_ROOT)}/")
    print("Next:")
    print(f"  1. Edit {path}/exam_config.yaml")
    print(f"  2. Populate {path}/question_bank.json")
    print(f"  3. Run: python -m cli.run --course user_data/{args.name} --mode practice")


if __name__ == "__main__":
    main()
