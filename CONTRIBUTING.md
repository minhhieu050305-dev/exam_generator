# Contributing

## Adding a new course

```bash
python -m cli.init_course --name my_course
```

Edit `user_data/my_course/exam_config.yaml` and `question_bank.json`.
The directory is gitignored — your private material never leaves your
machine. To share a course publicly, copy it into `examples/<name>/`
(reviewed by maintainers).

## Adding a new LLM backend

Implement the `LLMClient` protocol in `src/generator.py`:

```python
class MyLLM:
    def complete_json(self, *, system: str, user: str, model: str) -> dict:
        ...
```

Add it to `src/llm/factory.py` (introduced in Phase B) so users can pick
it via the `LLM_BACKEND` env var. Open a PR with at least one entry in
the backend-comparison table in the README.

## Running tests

```bash
pip install -r requirements.txt
pytest -q                  # default suite (no API / Ollama needed)
pytest -q -m slow          # additionally run quality smoke tests against
                           # a local Ollama (see tests/test_llm_quality.py)
```

The default suite uses `examples/demo/` so it passes on a fresh clone
without `user_data/` present.

## Pre-commit safety net

```bash
pip install pre-commit
pre-commit install
```

The repo includes a hook that runs `python -m scripts.check_pre_push`
before every commit. It refuses any commit that adds a `.docx`, `.pptx`,
`.pdf`, anything inside `user_data/`, a `data/question_bank.json`, or a
`.env` file. If a hook fails, fix the cause — never use `--no-verify` to
bypass it.

---

## Maintainer notes

### History scrub (one-time, before the first public push)

If any forbidden file was committed earlier in the history (even if
later deleted), `git log` will still leak it. Use `git filter-repo` to
rewrite history:

```bash
# 1. Install filter-repo:
pip install git-filter-repo

# 2. Make a fresh clone — filter-repo refuses to run on the working repo
#    you care about, so this is intentional:
git clone --mirror git@github.com:<you>/exam_generator.git scrub.git
cd scrub.git

# 3. Strip every forbidden path from every commit:
git filter-repo \
  --invert-paths \
  --path-glob '*.docx'  \
  --path-glob '*.pptx'  \
  --path-glob '*.ppt'   \
  --path-glob '*.pdf'   \
  --path-glob 'data/question_bank*.json' \
  --path-glob 'data/rubrics.json'        \
  --path-glob 'data/topics.json'         \
  --path-glob 'data/one_liners.json'     \
  --path-glob 'user_data/**'             \
  --path-glob '.env'

# 4. Force-push the rewritten history. Coordinate with collaborators —
#    everyone needs to re-clone after this.
git push --force --all
git push --force --tags
```

`scripts/history_scrub.sh` is the same commands packaged as a script.
Read it before running.

### Releasing

1. Bump the version in `pyproject.toml`.
2. Tag: `git tag -a vX.Y.Z -m "..."`
3. `git push origin --tags`
