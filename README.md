# exam_generator

Upload course material — `exam_config.yaml`, `question_bank.json`, PDF
lecture notes, or Word documents — and the app produces an exam-shaped
question paper with explanations, in your browser. Backed by your choice
of AI provider (OpenAI, Anthropic, Google Gemini, Groq, Ollama, etc.).

## Quickstart

```bash
# 1. Clone and install deps
git clone https://github.com/minhhieu050305-dev/exam_generator.git
cd exam_generator
pip install -r requirements.txt

# 2. Configure ONE provider in .env (pick any one):
cp .env.example .env       # if you have one, else create .env
# then edit .env, e.g.:
#   OPENAI_API_KEY=<your-openai-api-key>
#   LLM_PROFILE_PATH=llm_profile_openai.yaml

# 3. Run the server
python -m uvicorn web.server:app --reload

# 4. Open the app
#    http://localhost:8000
```

That's it. The browser UI is the primary interface.

## Recommended course files

For the most reliable exam generation, especially with local Ollama models,
use a structured private course folder instead of relying only on raw
PDF/DOCX extraction:

```text
user_data/my-course/
  exam_config.yaml
  question_bank.json
  one_liners.json      # optional
```

`exam_config.yaml` should define the paper shape: course name, total marks,
duration, sections, and topics. `question_bank.json` should contain seed
questions with canonical answers. This gives the model clear topics, mark
allocation, and answer targets, so it follows the intended format more
consistently than document-only upload.

`user_data/` is intentionally gitignored. Keep your real course material,
generated private course folders, PDFs, Word documents, and `.env` files
local. If you want fork users to receive a course, put a sanitised example in
`examples/<course-name>/` instead.

## Supported file uploads

The **Upload material** panel accepts one or more of these file types:

| File                   | Purpose                                                        |
|------------------------|----------------------------------------------------------------|
| `exam_config.yaml`/`.yml` | Exam structure: sections, question counts, marks, topics    |
| `question_bank.json`   | Existing seed Q&A entries — style + schema reference            |
| `*.pdf`                | Lecture notes / textbook chapters — text is extracted          |
| `*.docx`               | Word documents — paragraphs and tables are extracted           |
| `*.zip`                | Legacy bundle: `exam_config.yaml` + `question_bank.json`       |
| `*.doc`                | **Refused.** Open in Word, choose Save As… `.docx`, re-upload. |

### How the upload pipeline decides what to do

The materialiser combines whatever you upload into a single course folder
under `user_data/imported-course-N/`:

| You uploaded                              | What happens                                                                  |
|-------------------------------------------|-------------------------------------------------------------------------------|
| `exam_config.yaml` + `question_bank.json` | Used directly. Same shape as the legacy `.zip` bundle.                        |
| `exam_config.yaml` only                   | Rejected — also need a `question_bank.json` or a PDF/Word document.           |
| `question_bank.json` only                 | Default Deep Learning exam config wrapped around your bank's topics.          |
| PDF / DOCX only                           | Default DL config + extracted text chunked into seed entries.                 |
| PDF / DOCX + `exam_config.yaml`           | Your config drives the exam; document chunks fill the question bank.          |
| PDF / DOCX + `question_bank.json`         | Your bank seeds the style; document chunks added as extra seeds.              |
| All three                                 | Your config + your bank + document-derived seeds, all merged.                 |
| Multiple PDFs / DOCX                      | Text from each becomes its own topic (named after the filename).              |

The default Deep Learning exam config lives at
[`src/defaults/exam_config_deep_learning.yaml`](src/defaults/exam_config_deep_learning.yaml) —
edit that file to change the fallback, no code changes needed.

### Errors you will see clearly

- Unsupported file type / extension
- File too large (per-file 30 MB, request total 50 MB)
- Empty file
- Malformed YAML (with line number)
- Malformed JSON (with line number)
- PDF: scan-only, password-protected, corrupted
- DOCX: corrupted, empty body
- Schema validation errors from `exam_config.yaml` / `question_bank.json`
- Bank too small to satisfy the configured paper shape

## Switching AI providers

The provider abstraction lives in [`src/llm/providers.yaml`](src/llm/providers.yaml).
Each "routing profile" YAML at the repo root (`llm_profile_*.yaml`) maps
each generation/grading task to a provider + model.

### Built-in profiles

| Profile file                  | Provider          | Env var needed                    |
|-------------------------------|-------------------|-----------------------------------|
| `llm_profile_openai.yaml`     | OpenAI            | `OPENAI_API_KEY`                  |
| `llm_profile_anthropic.yaml`  | Anthropic Claude  | `ANTHROPIC_API_KEY`               |
| `llm_profile_gemini.yaml`     | Google Gemini     | `GEMINI_API_KEY`                  |
| `llm_profile_ollama.yaml`     | Local Ollama      | none (local server)               |
| `llm_profile.yaml`            | Mixed (groq+ollama+anthropic+deepseek) | each provider's env var          |

### How to switch

**From the UI:** pick a backend from the **Backend** dropdown in the header.
The dropdown only enables profiles whose required env var is set.

**From `.env` using a YAML profile** (full per-task control): set `LLM_PROFILE_PATH`
to one of the profile filenames above, then restart `uvicorn` (or click
**Reload .env** in the UI).

**From `.env` using the AI_PROVIDER shorthand** (one-liner, no YAML needed):
set `AI_PROVIDER` + `AI_MODEL` and the matching API key. Every generation
and grading task routes through that single provider/model.

```dotenv
# Example .env — choose ONE provider block

# --- OpenAI (YAML profile) ---
OPENAI_API_KEY=<your-openai-api-key>
LLM_PROFILE_PATH=llm_profile_openai.yaml

# --- Anthropic (YAML profile) ---
# ANTHROPIC_API_KEY=<your-anthropic-api-key>
# LLM_PROFILE_PATH=llm_profile_anthropic.yaml

# --- Google Gemini (YAML profile) ---
# GEMINI_API_KEY=<your-gemini-api-key>
# LLM_PROFILE_PATH=llm_profile_gemini.yaml

# --- Local Ollama (no API key) ---
# LLM_PROFILE_PATH=llm_profile_ollama.yaml
# OLLAMA_MODEL=qwen2.5:7b-instruct

# --- One-liner shorthand (any provider) ---
# Pick a provider, a model that provider exposes, and add its API key.
# AI_PROVIDER=gemini
# AI_MODEL=gemini-1.5-flash
# AI_TEMPERATURE=0.3            # optional, default 0.3
# GEMINI_API_KEY=<your-gemini-api-key>
```

**Precedence** (highest first): explicit `/api/profile` POST → `LLM_PROFILE_PATH`
in env → `AI_PROVIDER` + `AI_MODEL` shorthand → default `llm_profile.yaml`.
The UI's Backend dropdown shows an "Environment (provider)" entry whenever
the shorthand is the active source.

### Adding a new provider

1. Add an entry to [`src/llm/providers.yaml`](src/llm/providers.yaml)
   with `base_url`, `auth_env`, and `json_mode` (most modern providers
   are `native`).
2. Copy `llm_profile_gemini.yaml` to `llm_profile_<provider>.yaml`,
   change the `provider:` and `model:` fields to your new entries.
3. Optionally add a friendly label in `PROFILE_LABELS` in
   [`web/server.py`](web/server.py).

No Python code changes are required for any of this.

## Running locally

```bash
# Development (auto-reload)
python -m uvicorn web.server:app --reload

# Production-style (no reload, multiple workers)
python -m uvicorn web.server:app --host 0.0.0.0 --port 8000 --workers 2
```

### Local Ollama recommendation

For a fully local setup, install Ollama and pull the two recommended models:

```bash
ollama pull qwen2.5:7b-instruct
ollama pull qwen2.5-coder:7b
```

Then use `llm_profile_ollama.yaml` in `.env`. Local models are private and
cheap to run, but they are less reliable than hosted models for a full
120-mark paper. Structured `exam_config.yaml` + `question_bank.json` files
help them stay on format.

| URL                                | What it serves                                  |
|------------------------------------|-------------------------------------------------|
| `http://localhost:8000/`           | Single-page UI                                  |
| `POST /api/upload`                 | Direct multi-file upload (this README's flow)   |
| `POST /api/courses/upload`         | Legacy zip-bundle upload                        |
| `GET  /api/courses`                | List discoverable courses                       |
| `POST /api/paper`                  | Build an exam paper                             |
| `POST /api/grade` / `/api/explain` | Grade + reveal-explanation endpoints            |
| `GET  /api/profile`                | List discovered LLM profiles + readiness        |
| `POST /api/profile`                | Switch the active profile at runtime            |
| `POST /api/env/reload`             | Re-read `.env` server-side                      |

## Required environment variables

Only one provider's key is needed.

| Variable                  | When you need it                                  |
|---------------------------|---------------------------------------------------|
| `OPENAI_API_KEY`          | When using `llm_profile_openai.yaml` or `AI_PROVIDER=openai` |
| `ANTHROPIC_API_KEY`       | When using `llm_profile_anthropic.yaml` or `AI_PROVIDER=anthropic` |
| `GEMINI_API_KEY`          | When using `llm_profile_gemini.yaml` or `AI_PROVIDER=gemini` |
| `GROQ_API_KEY`            | When the mixed profile / shorthand routes to Groq |
| `DEEPSEEK_API_KEY`        | When the mixed profile / shorthand routes to DeepSeek |
| `LLM_PROFILE_PATH`        | Optional — overrides the default YAML profile     |
| `AI_PROVIDER`, `AI_MODEL` | Optional — one-liner shorthand (see Switching AI providers) |
| `AI_TEMPERATURE`          | Optional — temperature for the AI_PROVIDER shorthand (default 0.3) |
| `OLLAMA_MODEL`            | Optional — when running against local Ollama      |
| `EXAM_ALLOWED_ORIGINS`    | Optional — comma-separated CORS allowlist         |
| `EXAM_ALLOWED_HOSTS`      | Optional — comma-separated TrustedHost allowlist  |

`.env` is gitignored. Never commit it.

## Privacy before pushing

The repository is configured so fork users get the app, examples, tests, and
provider profiles without your private course data:

- `.env` and `.env.*` are ignored, except `.env.example`
- `user_data/` is ignored
- source documents such as `*.docx`, `*.pdf`, and slide decks are ignored
- generation caches and LLM audit logs are ignored
- local handoff notes (`HANDOFF*.md`) are ignored

Before pushing a new change, run:

```bash
python scripts/check_pre_push.py --all
python -m pytest -q
```

## Tests

```bash
python -m pytest -q
```

Focused slices:

```bash
# Upload + ingest + materialiser
python -m pytest tests/test_ingest.py tests/test_upload_endpoint.py -q

# Web layer (security, profile API, legacy UI)
python -m pytest tests/test_web_security.py tests/test_profile_api.py tests/test_legacy_ui.py -q
```

## Troubleshooting

| Symptom                                                | Likely cause / fix                                                            |
|--------------------------------------------------------|-------------------------------------------------------------------------------|
| Upload returns `500` with no message                   | `python-multipart` not installed → `pip install -r requirements.txt`          |
| PDF accepted but produces no questions                 | Scan-only PDF — extract text first (e.g. run OCR) and upload the result      |
| Backend dropdown shows "needs OPENAI_API_KEY in .env"  | Add the key to `.env`, click **Reload .env**                                  |
| Paper generation fails with "pool has N entries"       | Uploaded too little content for the configured section count — upload more   |
| `LLM error: 401` / unauthorized                        | The API key for the active profile is wrong or expired                       |
| `mermaid` diagrams render as code blocks               | Mermaid CDN didn't load — check browser console for CSP / network errors      |

## Project layout

```
exam_generator/
├── src/
│   ├── ingest/          # NEW: PDF / DOCX / YAML / JSON parsers + chunker
│   ├── defaults/        # NEW: default exam config templates (YAML)
│   ├── llm/             # Provider abstraction (registry + router + clients)
│   ├── materialise.py   # NEW: turns uploaded files into a course folder
│   ├── config.py        # Course / ExamConfig / BankEntry pydantic models
│   ├── generator.py     # rephrase / synthesise / buggy_pytorch
│   ├── exam_session.py  # build_paper end-to-end
│   ├── grader.py / explain.py / schemas.py
│   └── prompts.py
├── web/                 # FastAPI + single-page UI
├── llm_profile_*.yaml   # Per-provider routing profiles
├── examples/            # Public smoke-test bundles
├── user_data/           # Gitignored — your imported courses land here
└── tests/
```

## License

MIT. See [LICENSE](LICENSE).
