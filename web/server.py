"""FastAPI server — three endpoints + static UI.

Stateless: the client (static/app.js) holds the generated paper in memory
and sends back the full Question payload when asking for a grade /
explanation.

Security hardening (Phase D step D6):

  * CORS: only same-origin (localhost:8000 / 127.0.0.1:8000) by default.
  * TrustedHost: requests with unexpected Host headers (e.g. DNS rebinding
    against the dev server) are rejected.
  * Rate limit: 60/minute per IP on grade/explain — generation is naturally
    rate-limited by the LLM itself.
  * Content Security Policy: locked-down `default-src 'self'` with a single
    allowlist for jsdelivr (KaTeX assets in Phase E4).
  * Path-traversal: course names go through src.security.resolve_course
    which refuses anything that escapes user_data/ or examples/.

Run:
    uvicorn web.server:app --reload
"""
# NOTE: this module deliberately omits `from __future__ import annotations`.
# FastAPI + slowapi's @limiter.limit decorator needs the Pydantic body model
# (PaperRequest etc.) to be a real class object at decoration time, not a
# string ForwardRef.

import logging
import os
import re
import shutil
import tempfile
import zipfile
from contextlib import asynccontextmanager
from io import BytesIO
from pathlib import Path

from fastapi import Body, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import FileResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from slowapi import Limiter
from slowapi.errors import RateLimitExceeded
from slowapi.middleware import SlowAPIMiddleware
from slowapi.util import get_remote_address
from starlette.middleware.base import BaseHTTPMiddleware

import yaml

from src.config import Course
from src.exam_session import SeedSamplingError, build_paper
from src.explain import Explanation, explain
from src.generator import LLMClient
from src.grader import (
    GradeResult,
    grade_mcq,
    grade_programming,
    grade_short,
)
from src.ingest import (
    UploadKind,
    classify_upload,
    extract_docx_text,
    extract_pdf_text,
    parse_exam_config,
    parse_question_bank,
)
from src.ingest.errors import IngestError
from src.llm import (
    ENV_PROFILE_SENTINEL,
    env_shorthand_active,
    env_shorthand_spec,
    make_router,
    reload_project_env,
    warm_up,
)
from src.materialise import clear_imported_course_dirs, materialise
from src.schemas import ExamPaper, Question
from src.security import redact, resolve_course

STATIC_DIR = Path(__file__).resolve().parent / "static"
PROJECT_ROOT = Path(__file__).resolve().parent.parent
LOGGER = logging.getLogger(__name__)
MAX_UPLOAD_BYTES = 25 * 1024 * 1024
MAX_COURSE_FILE_BYTES = 10 * 1024 * 1024
COURSE_BUNDLE_FILES = {
    "exam_config.yaml",
    "question_bank.json",
    "one_liners.json",
}

# Direct-file upload (POST /api/upload) limits. The zip-bundle path above
# is unchanged for back-compat. PDFs are bigger than YAML/JSON, so this
# cap is per-request rather than per-file.
MAX_DIRECT_UPLOAD_BYTES = 50 * 1024 * 1024
MAX_DIRECT_FILE_BYTES = 30 * 1024 * 1024
MAX_DIRECT_FILE_COUNT = 12
COURSE_CODE_RE = re.compile(r"\b[A-Z]{2,}[A-Z0-9]*\d[A-Z0-9]*\b")

# Allowed origins + hosts. Override via env for prod deployments.
_ALLOWED_ORIGINS = os.getenv(
    "EXAM_ALLOWED_ORIGINS",
    "http://localhost:8000,http://127.0.0.1:8000",
).split(",")
_ALLOWED_HOSTS = os.getenv(
    "EXAM_ALLOWED_HOSTS",
    "localhost,127.0.0.1,testserver",   # `testserver` is the default in TestClient
).split(",")


# ---------------------------------------------------------------------------
# Content Security Policy
# ---------------------------------------------------------------------------
# Locked down to same-origin for everything except a single allowlisted CDN
# for Phase E4 (KaTeX). 'unsafe-inline' kept on style+script because the
# tiny SPA uses a couple of inline handlers — removed in a future hardening
# pass once we ship a real bundler.
CSP_HEADER = (
    "default-src 'self'; "
    "script-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net; "
    "style-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net; "
    "img-src 'self' data:; "
    "connect-src 'self'; "
    "frame-ancestors 'none'; "
    "object-src 'none'; "
    "base-uri 'self'; "
    "form-action 'self'"
)


class SecurityHeadersMiddleware(BaseHTTPMiddleware):
    """Add CSP + a couple of always-on browser hardening headers."""

    async def dispatch(self, request, call_next):
        response: Response = await call_next(request)
        response.headers["Content-Security-Policy"] = CSP_HEADER
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "same-origin"
        return response


# ---------------------------------------------------------------------------
# Lifespan + LLM singleton
# ---------------------------------------------------------------------------
@asynccontextmanager
async def _lifespan(app: FastAPI):
    removed = clear_imported_course_dirs(PROJECT_ROOT, include_temporary=True)
    if removed:
        LOGGER.info("cleared %d stale imported course folder(s) on startup", len(removed))
    try:
        warm_up(_llm())
    except Exception:
        pass
    try:
        yield
    finally:
        removed = clear_imported_course_dirs(PROJECT_ROOT, include_temporary=True)
        _course_cache.clear()
        if removed:
            LOGGER.info("cleared %d imported course folder(s) on shutdown", len(removed))


_llm_singleton: LLMClient | None = None
# Active profile filename relative to PROJECT_ROOT. None means "use LLM_PROFILE_PATH
# from the environment", which is the legacy behaviour. The /api/profile endpoint
# overrides this so users can switch backends from the UI without editing .env.
_active_profile: str | None = None


def _llm() -> LLMClient:
    global _llm_singleton
    if _llm_singleton is None:
        path = (PROJECT_ROOT / _active_profile) if _active_profile else None
        _llm_singleton = make_router(profile_path=path)
    return _llm_singleton


def set_llm(client: LLMClient) -> None:
    """Test seam — swap in a FakeLLM during tests / demos."""
    global _llm_singleton
    _llm_singleton = client


def _reset_llm() -> None:
    """Drop the singleton so the next _llm() call rebuilds it. Called after
    /api/profile swaps the active profile."""
    global _llm_singleton
    _llm_singleton = None


def _is_ollama_only_llm(client: LLMClient) -> bool:
    """True when every route is local Ollama with no hosted provider leg."""
    profiles = getattr(client, "profiles", None)
    if profiles is None:
        return False
    routes = [profiles.default, *profiles.profiles.values()]
    if not routes:
        return False
    for route in routes:
        legs = [route.primary]
        if route.fallback is not None:
            legs.append(route.fallback)
        if any(getattr(leg, "provider", None) != "ollama" for leg in legs):
            return False
    return True


# ---------------------------------------------------------------------------
# Course cache + safe resolver
# ---------------------------------------------------------------------------
_course_cache: dict[str, Course] = {}


def _resolve_course(course_name: str) -> Course:
    """Resolve a user-supplied course name through the path-traversal guard."""
    if course_name in _course_cache:
        return _course_cache[course_name]
    try:
        path = resolve_course(course_name, project_root=PROJECT_ROOT)
    except (ValueError, FileNotFoundError) as e:
        raise HTTPException(status_code=400, detail=str(e)) from None
    course = Course.load(path)
    _course_cache[course_name] = course
    return course


def _public_course_name(course: Course, *, fallback: str = "Imported course") -> str:
    """Return a UI label that avoids raw local folder names and subject codes."""
    raw = course.config.course_name or fallback
    cleaned = COURSE_CODE_RE.sub("", raw)
    cleaned = re.sub(r"[/|]+", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" -_:/")
    return cleaned or fallback


def _course_payload(path: Path, parent: str, root: Path) -> dict:
    course = Course.load(path)
    rel = path.relative_to(root).as_posix()
    fallback = "Demo course" if parent == "examples" else "Imported course"
    return {
        "path": rel,
        "name": path.name,
        "display_name": _public_course_name(course, fallback=fallback),
    }


def _next_import_dir(user_data: Path) -> Path:
    base = "imported-course"
    candidate = user_data / base
    if not candidate.exists():
        return candidate
    idx = 2
    while True:
        candidate = user_data / f"{base}-{idx}"
        if not candidate.exists():
            return candidate
        idx += 1


def _find_bundle_member(zf: zipfile.ZipFile, basename: str) -> zipfile.ZipInfo | None:
    matches = [
        info for info in zf.infolist()
        if not info.is_dir() and Path(info.filename).name == basename
    ]
    if not matches:
        return None
    return sorted(matches, key=lambda info: len(Path(info.filename).parts))[0]


def import_course_bundle(raw: bytes, *, project_root: Path | None = None) -> dict:
    """Import a zip containing exam_config.yaml + question_bank.json.

    We do not extract arbitrary paths from the archive. Instead, we copy only
    the expected course files by basename into a neutral local folder under
    user_data/.
    """
    if not raw:
        raise ValueError("upload is empty")
    if len(raw) > MAX_UPLOAD_BYTES:
        raise ValueError("course bundle is too large")

    root = (project_root or PROJECT_ROOT).resolve()
    user_data = root / "user_data"
    user_data.mkdir(parents=True, exist_ok=True)

    try:
        zf = zipfile.ZipFile(BytesIO(raw))
    except zipfile.BadZipFile as exc:
        raise ValueError("upload must be a .zip course bundle") from exc

    with zf:
        members = {
            name: _find_bundle_member(zf, name)
            for name in COURSE_BUNDLE_FILES
        }
        missing = [name for name in ("exam_config.yaml", "question_bank.json") if members[name] is None]
        if missing:
            raise ValueError(
                "course bundle must include " + " and ".join(missing)
            )

        tmp_parent = Path(tempfile.mkdtemp(prefix=".import-", dir=user_data))
        try:
            for name, info in members.items():
                if info is None:
                    continue
                if info.file_size > MAX_COURSE_FILE_BYTES:
                    raise ValueError(f"{name} is too large")
                data = zf.read(info)
                (tmp_parent / name).write_bytes(data)

            course = Course.load(tmp_parent)
            course.bank()
            course.one_liners()

            clear_imported_course_dirs(root, exclude={tmp_parent})
            final_dir = _next_import_dir(user_data)
            tmp_parent.rename(final_dir)
            rel = final_dir.relative_to(root).as_posix()
            _course_cache.clear()
            return {
                "path": rel,
                "name": final_dir.name,
                "display_name": _public_course_name(course),
            }
        except Exception:
            shutil.rmtree(tmp_parent, ignore_errors=True)
            raise


# ---------------------------------------------------------------------------
# LLM profile discovery (powers /api/profile)
# ---------------------------------------------------------------------------
# Friendly labels keyed on the YAML filename. Anything not listed here gets
# its label derived from the filename (strip "llm_profile_" prefix + ".yaml").
PROFILE_LABELS: dict[str, str] = {
    "llm_profile.yaml":           "Mixed",
    "llm_profile_ollama.yaml":    "Local Ollama",
    "llm_profile_openai.yaml":    "OpenAI",
    "llm_profile_anthropic.yaml": "Anthropic",
    "llm_profile_gemini.yaml":    "Google Gemini",
    "llm_profile_groq.yaml":      "Groq",
}


def _profile_label(filename: str) -> str:
    if filename in PROFILE_LABELS:
        return PROFILE_LABELS[filename]
    stem = Path(filename).stem
    if stem.startswith("llm_profile_"):
        stem = stem[len("llm_profile_"):]
    elif stem == "llm_profile":
        stem = "default"
    return stem.replace("_", " ").strip().title() or filename


def _read_yaml(path: Path) -> dict:
    try:
        with path.open(encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    except (OSError, yaml.YAMLError):
        return {}


def _providers_in_profile(profile_yaml: dict) -> list[str]:
    """Collect every distinct provider name referenced by a profile YAML."""
    found: set[str] = set()
    for section in ("defaults", "profiles"):
        block = profile_yaml.get(section) or {}
        if section == "defaults":
            block = {"_default": block}
        for spec in block.values():
            if not isinstance(spec, dict):
                continue
            for leg in ("primary", "fallback"):
                leg_spec = spec.get(leg)
                if isinstance(leg_spec, dict) and "provider" in leg_spec:
                    found.add(leg_spec["provider"])
    return sorted(found)


def _models_in_profile(profile_yaml: dict) -> list[str]:
    """Collect every distinct model name referenced by a profile YAML."""
    found: list[str] = []
    for section in ("defaults", "profiles"):
        block = profile_yaml.get(section) or {}
        if section == "defaults":
            block = {"_default": block}
        for spec in block.values():
            if not isinstance(spec, dict):
                continue
            for leg in ("primary", "fallback"):
                leg_spec = spec.get(leg)
                if not isinstance(leg_spec, dict):
                    continue
                model = leg_spec.get("model")
                if model and model not in found:
                    found.append(model)
    return found


def _provider_registry_lazy() -> dict[str, dict]:
    """Load providers.yaml once per process and return {name: spec_dict}."""
    if not hasattr(_provider_registry_lazy, "_cache"):
        spec_path = PROJECT_ROOT / "src" / "llm" / "providers.yaml"
        raw = _read_yaml(spec_path)
        _provider_registry_lazy._cache = raw.get("providers") or {}
    return _provider_registry_lazy._cache


def _profile_metadata(filename: str) -> dict:
    """Read one llm_profile_*.yaml and return its UI metadata.

    Output shape:
        {
            "filename": "llm_profile_openai.yaml",
            "label":    "OpenAI",
            "providers": ["openai"],
            "env_required": ["OPENAI_API_KEY"],
            "env_missing":  []          # empty list → backend is ready
        }
    """
    path = PROJECT_ROOT / filename
    profile_yaml = _read_yaml(path)
    providers = _providers_in_profile(profile_yaml)
    models = _models_in_profile(profile_yaml)
    registry = _provider_registry_lazy()
    env_required: list[str] = []
    for name in providers:
        spec = registry.get(name) or {}
        auth_env = spec.get("auth_env")
        if auth_env and auth_env not in env_required:
            env_required.append(auth_env)
    env_missing = [name for name in env_required if not os.getenv(name)]
    return {
        "filename":     filename,
        "label":        _profile_label(filename),
        "providers":    providers,
        "models":       models,
        "env_required": env_required,
        "env_missing":  env_missing,
    }


def _env_shorthand_profile_metadata() -> dict | None:
    """Synthetic profile entry surfaced when AI_PROVIDER + AI_MODEL are set.

    The frontend's backend dropdown shows this just like any file-backed
    profile, but it is read-only — selecting a file-backed profile via
    POST /api/profile clears the env override for the rest of the process.
    """
    spec = env_shorthand_spec()
    if spec is None:
        return None
    registry = _provider_registry_lazy()
    auth_env = (registry.get(spec["provider"]) or {}).get("auth_env")
    env_required = [auth_env] if auth_env else []
    env_missing = [name for name in env_required if not os.getenv(name)]
    return {
        "filename":     ENV_PROFILE_SENTINEL,
        "label":        f"Environment ({spec['provider']})",
        "providers":    [spec["provider"]],
        "models":       [spec["model"]],
        "env_required": env_required,
        "env_missing":  env_missing,
    }


def _discover_profiles() -> list[dict]:
    """Scan PROJECT_ROOT for llm_profile*.yaml. Stable alphabetical order.

    If AI_PROVIDER + AI_MODEL are set and no LLM_PROFILE_PATH is selected,
    prepend a synthetic 'Environment (provider)' entry so the UI knows
    which backend is actually active.
    """
    files = sorted(p.name for p in PROJECT_ROOT.glob("llm_profile*.yaml"))
    out: list[dict] = []
    env_meta = _env_shorthand_profile_metadata()
    if env_meta is not None:
        out.append(env_meta)
    out.extend(_profile_metadata(name) for name in files)
    return out


def _active_profile_filename() -> str:
    """The filename the router currently uses. Falls back to env, then to
    the project-default llm_profile.yaml. Returns the ENV_PROFILE_SENTINEL
    when the env shorthand (AI_PROVIDER + AI_MODEL) is the active source.
    """
    if _active_profile:
        return _active_profile
    env_value = os.getenv("LLM_PROFILE_PATH")
    if env_value:
        return Path(env_value).name
    if env_shorthand_active():
        return ENV_PROFILE_SENTINEL
    return "llm_profile.yaml"


def _activate_profile(filename: str) -> dict:
    """Validate and activate one discovered profile, returning its metadata."""
    global _active_profile
    discovered = {p["filename"]: p for p in _discover_profiles()}
    chosen = discovered.get(filename)
    if chosen is None:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown profile {filename!r}. Available: {sorted(discovered)}",
        )
    if chosen["env_missing"]:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Profile {chosen['filename']!r} needs "
                f"{chosen['env_missing']} in the server environment "
                "(set in .env and reload it, or pick a profile whose env is ready)."
            ),
        )

    # Picking the env-shorthand entry just means "fall back to env vars" —
    # we clear the active file override so make_router() uses AI_PROVIDER /
    # AI_MODEL on the next call.
    if filename == ENV_PROFILE_SENTINEL:
        if _active_profile is not None:
            _active_profile = None
            _reset_llm()
            LOGGER.info("active LLM profile cleared — using AI_PROVIDER env shorthand")
        return chosen

    if _active_profile != chosen["filename"]:
        _active_profile = chosen["filename"]
        _reset_llm()
        LOGGER.info("active LLM profile switched to %s", _active_profile)
    return chosen


# ---------------------------------------------------------------------------
# Rate limiter (slowapi)
# ---------------------------------------------------------------------------
limiter = Limiter(key_func=get_remote_address, default_limits=["120/minute"])


# ---------------------------------------------------------------------------
# App + middleware order
# ---------------------------------------------------------------------------
app = FastAPI(title="Exam Question Generator", lifespan=_lifespan)
app.state.limiter = limiter

# Order matters: TrustedHost first (drops obviously bad requests cheaply),
# then CORS, then our security-headers wrapper, then the slowapi limiter.
app.add_middleware(TrustedHostMiddleware, allowed_hosts=_ALLOWED_HOSTS)
app.add_middleware(
    CORSMiddleware,
    allow_origins=_ALLOWED_ORIGINS,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)
app.add_middleware(SecurityHeadersMiddleware)
app.add_middleware(SlowAPIMiddleware)


@app.exception_handler(RateLimitExceeded)
async def _rate_limit_exceeded_handler(request: Request, exc: RateLimitExceeded):
    return Response(
        content=f"Rate limit exceeded: {exc.detail}",
        status_code=429,
        media_type="text/plain",
    )


# ---------------------------------------------------------------------------
# Request / response models
# ---------------------------------------------------------------------------
class PaperRequest(BaseModel):
    course: str
    mode: str = "exam"           # "practice" | "exam"
    topic: int | None = None
    seed: int | None = None
    profile: str | None = None


class GradeRequest(BaseModel):
    course: str
    question: Question
    student_answer: str = ""
    student_fix: str = ""
    profile: str | None = None


class ExplainRequest(BaseModel):
    course: str
    question: Question
    grade: GradeResult
    profile: str | None = None


class ProfileSelectRequest(BaseModel):
    filename: str       # MUST match one of the discovered llm_profile*.yaml files


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------
@app.get("/api/courses")
def api_courses() -> list[dict]:
    """List bundled `examples/*` courses + any opted-in `user_data/*`."""
    out: list[dict] = []
    for parent in ("examples", "user_data"):
        root = PROJECT_ROOT / parent
        if not root.exists():
            continue
        for sub in sorted(root.iterdir()):
            if (sub / "exam_config.yaml").is_file():
                out.append(_course_payload(sub, parent, PROJECT_ROOT))
    return out


@app.post("/api/courses/upload")
@limiter.limit("10/minute")
async def api_upload_course(request: Request) -> dict:
    if request.headers.get("content-type", "").split(";")[0] not in {
        "application/zip",
        "application/x-zip-compressed",
        "application/octet-stream",
    }:
        raise HTTPException(status_code=415, detail="Upload a .zip course bundle.")
    try:
        return import_course_bundle(await request.body(), project_root=PROJECT_ROOT)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None
    except Exception as exc:
        LOGGER.error("course upload failed: %s", redact(exc))
        raise HTTPException(status_code=400, detail="Could not import course bundle.") from None


@app.post("/api/upload")
@limiter.limit("10/minute")
async def api_upload_files(
    request: Request,
    files: list[UploadFile] = File(...),
) -> dict:
    """Direct multi-file upload.

    Accepts any combination of:
        exam_config.yaml / .yml   ->  exam structure (rules, sections, marks)
        question_bank.json        ->  seed Q&A entries (style + schema reference)
        PDF                       ->  text-extracted, chunked into seeds
        DOCX                      ->  text-extracted, chunked into seeds
        DOC                       ->  refused with 'save as .docx' guidance

    File type is detected per-file by extension + magic bytes. The full
    set is then handed to src.materialise which writes a new course folder
    under user_data/imported-course-N/ and returns its metadata. The new
    course shows up in /api/courses immediately.
    """
    if not files:
        raise HTTPException(status_code=400, detail="Upload at least one file.")
    if len(files) > MAX_DIRECT_FILE_COUNT:
        raise HTTPException(
            status_code=400,
            detail=f"Too many files (max {MAX_DIRECT_FILE_COUNT}).",
        )

    uploaded_config: dict | None = None
    uploaded_config_filename: str | None = None
    uploaded_bank: list[dict] | None = None
    uploaded_bank_filename: str | None = None
    documents = []
    file_summaries: list[dict] = []
    total_bytes = 0

    for upload in files:
        if not upload.filename:
            raise HTTPException(status_code=400, detail="File with empty name received.")
        raw = await upload.read()
        if not raw:
            raise HTTPException(
                status_code=400,
                detail=f"{upload.filename}: file is empty.",
            )
        if len(raw) > MAX_DIRECT_FILE_BYTES:
            raise HTTPException(
                status_code=413,
                detail=f"{upload.filename}: file exceeds the {MAX_DIRECT_FILE_BYTES // (1024*1024)} MB per-file limit.",
            )
        total_bytes += len(raw)
        if total_bytes > MAX_DIRECT_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413,
                detail=f"Combined upload exceeds the {MAX_DIRECT_UPLOAD_BYTES // (1024*1024)} MB request limit.",
            )

        try:
            kind = classify_upload(upload.filename, raw[:16])
        except IngestError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from None

        if kind == UploadKind.DOC:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"{upload.filename}: legacy .doc files cannot be parsed directly. "
                    "Open it in Word, choose 'Save As… Word Document (.docx)', "
                    "and re-upload the .docx."
                ),
            )

        try:
            if kind == UploadKind.EXAM_CONFIG:
                if uploaded_config is not None:
                    raise HTTPException(
                        status_code=400,
                        detail="Multiple exam_config files uploaded — only one is allowed.",
                    )
                uploaded_config = parse_exam_config(raw, filename=upload.filename)
                uploaded_config_filename = upload.filename
                file_summaries.append({"filename": upload.filename, "kind": "exam_config", "ok": True})

            elif kind == UploadKind.QUESTION_BANK:
                if uploaded_bank is not None:
                    raise HTTPException(
                        status_code=400,
                        detail="Multiple question_bank files uploaded — only one is allowed.",
                    )
                uploaded_bank = parse_question_bank(raw, filename=upload.filename)
                uploaded_bank_filename = upload.filename
                file_summaries.append({
                    "filename": upload.filename, "kind": "question_bank",
                    "ok": True, "entries": len(uploaded_bank),
                })

            elif kind == UploadKind.PDF:
                doc = extract_pdf_text(raw, filename=upload.filename)
                documents.append(doc)
                file_summaries.append({
                    "filename": upload.filename, "kind": "pdf", "ok": True,
                    "pages": doc.page_count, "words": doc.word_count,
                    "sparse": doc.is_sparse,
                })

            elif kind == UploadKind.DOCX:
                doc = extract_docx_text(raw, filename=upload.filename)
                documents.append(doc)
                file_summaries.append({
                    "filename": upload.filename, "kind": "docx", "ok": True,
                    "words": doc.word_count, "sparse": doc.is_sparse,
                })
        except HTTPException:
            raise
        except IngestError as exc:
            # User-facing message preserved verbatim.
            raise HTTPException(status_code=400, detail=str(exc)) from None
        except Exception as exc:
            LOGGER.error("ingest failed for %s: %s", upload.filename, redact(exc))
            raise HTTPException(
                status_code=400,
                detail=f"{upload.filename}: could not process file.",
            ) from None

    if uploaded_config is None and uploaded_bank is None and not documents:
        raise HTTPException(
            status_code=400,
            detail="No usable content in the upload. Provide exam_config.yaml, "
                   "question_bank.json, or a PDF/.docx.",
        )

    try:
        result = materialise(
            project_root=PROJECT_ROOT,
            uploaded_config=uploaded_config,
            uploaded_config_filename=uploaded_config_filename,
            uploaded_bank=uploaded_bank,
            uploaded_bank_filename=uploaded_bank_filename,
            documents=documents,
        )
    except IngestError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None
    except ValueError as exc:
        # ExamConfig / BankEntry validation errors bubble up as ValueError
        # with pydantic's full message. Surface it.
        raise HTTPException(status_code=400, detail=str(exc)) from None
    except Exception as exc:
        LOGGER.error("materialise failed: %s", redact(exc))
        raise HTTPException(
            status_code=400,
            detail="Could not assemble a course from the uploaded files.",
        ) from None

    _course_cache.clear()
    return {
        "path": result.relative_path,
        "name": result.path.name,
        "display_name": result.display_name,
        "used_default_config": result.used_default_config,
        "seed_count": result.seed_count,
        "bank_seed_count": result.bank_seed_count,
        "document_seed_count": result.document_seed_count,
        "extracted_files": result.extracted_files,
        "files": file_summaries,
        "warnings": result.warnings,
    }


@app.post("/api/paper", response_model=ExamPaper)
@limiter.limit("20/minute")    # generation is expensive — tighter cap
def api_paper(request: Request, req: PaperRequest = Body(...)) -> ExamPaper:
    if req.profile:
        _activate_profile(req.profile)
    course = _resolve_course(req.course)
    try:
        llm = _llm()
        paper = build_paper(
            course=course,
            seed=req.seed,
            llm=llm,
            topic_filter=req.topic,
            verify_mcq=not _is_ollama_only_llm(llm),
        )
        paper.config.course_name = _public_course_name(course)
        return paper
    except SeedSamplingError as exc:
        # Sampling / config / bank-shape errors are operator-fixable. Surface
        # the cause (redacted) so the UI can show "you asked for 5 questions
        # but topic X has only 2 entries" instead of pretending the model
        # broke. Sampling-error messages don't carry key shapes, but redact()
        # is belt-and-braces against future code changes.
        # NOTE: plain ValueError falls through to the 502 path — bare
        # ValueErrors typically mean the LLM returned malformed JSON, which
        # is a backend issue (retry / switch backend), not a config issue.
        LOGGER.info("paper request rejected: %s", redact(exc))
        raise HTTPException(status_code=400, detail=redact(str(exc))) from None
    except Exception as exc:
        LOGGER.error("paper generation failed: %s", redact(exc))
        raise HTTPException(
            status_code=502,
            detail=(
                "Paper generation failed in the local/hosted model. "
                "Try a smaller practice paper, clear the course cache, or use a stronger model."
            ),
        ) from exc


@app.get("/api/profile")
def api_profile_list() -> dict:
    """List discovered llm_profile*.yaml files + which one is active.

    No API keys are ever returned — only the *names* of the env vars each
    profile needs, and whether they happen to be set in the process env.
    """
    return {
        "active":   _active_profile_filename(),
        "profiles": _discover_profiles(),
    }


@app.post("/api/profile")
@limiter.limit("30/minute")
def api_profile_select(request: Request, req: ProfileSelectRequest = Body(...)) -> dict:
    """Swap the active LLM profile at runtime.

    Validation: the filename must be one of the discovered profiles (whitelist).
    This blocks path-traversal — a request body like
    `{"filename": "../../etc/passwd"}` is rejected because it isn't in the
    discovered list.
    """
    _activate_profile(req.filename)
    return {
        "active":   _active_profile_filename(),
        "profiles": _discover_profiles(),
    }


@app.post("/api/env/reload")
@limiter.limit("10/minute")
def api_env_reload(request: Request) -> dict:
    """Reload local .env values and refresh backend readiness.

    This endpoint is intentionally one-way: it reads server-side `.env`, resets
    the LLM singleton, and returns only env var names/profile readiness. Secret
    values never leave the process.
    """
    try:
        result = reload_project_env(PROJECT_ROOT / ".env", override=True)
    except Exception as exc:
        LOGGER.error("env reload failed: %s", redact(exc))
        raise HTTPException(status_code=500, detail="Could not reload .env.") from None
    _reset_llm()
    LOGGER.info("reloaded %s with keys: %s", result["path"], result["keys"])
    return {
        "active": _active_profile_filename(),
        "profiles": _discover_profiles(),
        "env_file": result["path"],
        "loaded": result["loaded"],
        "env_keys": result["keys"],
    }


@app.post("/api/grade", response_model=GradeResult)
@limiter.limit("60/minute")
def api_grade(request: Request, req: GradeRequest = Body(...)) -> GradeResult:
    if req.profile:
        _activate_profile(req.profile)
    course = _resolve_course(req.course)
    q = req.question
    if q.section == "MCQ":
        return grade_mcq(q, req.student_answer)
    if q.section == "SHORT":
        return grade_short(q, req.student_answer, _llm(), course)
    return grade_programming(q, req.student_answer, req.student_fix, _llm())


@app.post("/api/explain")
@limiter.limit("60/minute")
def api_explain(request: Request, req: ExplainRequest = Body(...)) -> dict:
    if req.profile:
        _activate_profile(req.profile)
    course = _resolve_course(req.course)
    exp: Explanation = explain(req.question, req.grade, course)
    return {
        "correct": exp.correct,
        "score": exp.score,
        "max_score": exp.max_score,
        "explanation": exp.explanation,
        "topic_pointer": exp.topic_pointer,
        "why_wrong": exp.why_wrong,
        "reference_answer": exp.reference_answer,
        "rubric": exp.rubric,
        "bug_location": exp.bug_location,
    }


@app.get("/practice", include_in_schema=False)
@app.get("/practice.html", include_in_schema=False)
def practice_page() -> RedirectResponse:
    return RedirectResponse("/", status_code=307)


@app.get("/exam", include_in_schema=False)
@app.get("/exam.html", include_in_schema=False)
def exam_page() -> RedirectResponse:
    return RedirectResponse("/", status_code=307)


@app.get("/scorecard", include_in_schema=False)
@app.get("/scorecard.html", include_in_schema=False)
def scorecard_page() -> RedirectResponse:
    return RedirectResponse("/", status_code=307)


# Serve the single-page UI at "/"
app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")
