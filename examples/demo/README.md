# Demo course

A 25-mark mini Deep Learning exam used as the public smoke test. Run it
to verify the pipeline works end-to-end before pointing the tool at your
own course material.

    python -m cli.run --course examples/demo --mode exam --seed 0

Edit `exam_config.yaml` and `question_bank.json` here to extend the demo,
or scaffold a fresh course with `python -m cli.init_course --name <name>`.
