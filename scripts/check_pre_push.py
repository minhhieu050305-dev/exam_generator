"""Refuse to let private / forbidden files OR leaked secrets reach git.

Two checks per staged file:

  1. Path-shape rules — block entire categories of file (`.docx`,
     `user_data/**`, `.env`, etc.) regardless of content. Cheap, runs
     against argv.
  2. Content-scan rules — read each staged file (size-capped) and grep
     for API-key shapes. Catches the case where someone pasted a key
     into a `.py` or `.md` file.

This is the local fast-feedback layer. Belt-and-braces with gitleaks +
detect-secrets via .pre-commit-config.yaml; CI runs the same checks via
.github/workflows/secrets.yml.
"""
from __future__ import annotations

import argparse
import fnmatch
import re
import subprocess
import sys
from pathlib import Path

# Globs use fnmatch syntax. `**` is not magic — handle directory prefixes
# explicitly. Patterns match the FULL path relative to repo root.
FORBIDDEN_GLOBS: list[str] = [
    "*.docx",
    "*.pptx",
    "*.ppt",
    "*.pdf",
    ".env",
    ".env.*",
    "user_data/*",
    "user_data/*/*",
    "user_data/*/*/*",
    "data/question_bank.json",
    "data/question_bank.raw.json",
    "data/rubrics.json",
    "data/topics.json",
    "data/one_liners.json",
    "data/llm_audit.log",
    "data/*.log",
    "HANDOFF*.md",
    "*/.cache/*",
    "*/*/.cache/*",
]

# Files explicitly allowed even if they would otherwise match the rules
# (kept so the `.env.example` template can ship while `.env.*` is blocked).
ALLOWED_OVERRIDES: list[str] = [
    ".env.example",
]

# Content scan — API-key shapes seen in real leaks. Each pattern matches a
# realistic minimum length so common shorter strings (e.g. test fixtures)
# don't false-positive.
SECRET_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("Anthropic API key",  re.compile(r"sk-ant-[A-Za-z0-9_\-]{30,}")),
    ("OpenAI API key",     re.compile(r"sk-(?:proj-|svcacct-)?[A-Za-z0-9_\-]{40,}")),
    ("Groq API key",       re.compile(r"gsk_[A-Za-z0-9]{30,}")),
    ("OpenRouter API key", re.compile(r"sk-or-(?:v1-)?[A-Za-z0-9]{30,}")),
    ("AWS access key",     re.compile(r"AKIA[0-9A-Z]{16}")),
    ("GitHub PAT",         re.compile(r"gh[ps]_[A-Za-z0-9]{36,}")),
    ("Slack token",        re.compile(r"xox[baprs]-[A-Za-z0-9-]{10,}")),
    ("Generic Bearer token (long)", re.compile(r"\bBearer\s+[A-Za-z0-9._\-]{40,}")),
]

# Skip non-text content + huge files. 200 KB is plenty for code + docs.
_CONTENT_SCAN_PATH_SKIP = re.compile(
    r"\.(png|jpe?g|gif|ico|pdf|docx|pptx|xlsx|ppt|zip|tar|gz|whl|so|dll|exe|bin)$",
    re.IGNORECASE,
)
_CONTENT_SCAN_MAX_BYTES = 200 * 1024
# Files allowed to contain key-shaped strings (templates, docs, baselines).
_CONTENT_SCAN_PATH_ALLOW = {
    ".env.example",
    ".gitleaks.toml",
    ".secrets.baseline",
    "scripts/check_pre_push.py",   # this file (regex patterns above)
    "src/llm/router.py",            # has _redact patterns
    "src/security/redact.py",       # Phase D slice 2 (forward-compat)
    "README.md",                    # may show example sk-ant-... placeholders
    "CONTRIBUTING.md",
}


def is_forbidden(path: str) -> bool:
    p = path.replace("\\", "/")
    if p in ALLOWED_OVERRIDES:
        return False
    for pattern in FORBIDDEN_GLOBS:
        if fnmatch.fnmatch(p, pattern):
            return True
    return False


def scan_for_secrets(path: str) -> list[tuple[str, str, int]]:
    """Open the file at `path` and grep each line for API-key shapes.

    Returns a list of (path, pattern_name, line_no). Empty list = clean.
    Files larger than _CONTENT_SCAN_MAX_BYTES or binary-looking by suffix
    are skipped — those are picked up by gitleaks/detect-secrets in CI.
    """
    norm = path.replace("\\", "/")
    if norm in _CONTENT_SCAN_PATH_ALLOW:
        return []
    if _CONTENT_SCAN_PATH_SKIP.search(norm):
        return []
    p = Path(path)
    if not p.is_file():
        return []
    try:
        size = p.stat().st_size
    except OSError:
        return []
    if size > _CONTENT_SCAN_MAX_BYTES:
        return []
    try:
        text = p.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return []
    findings: list[tuple[str, str, int]] = []
    for line_no, line in enumerate(text.splitlines(), 1):
        for name, pat in SECRET_PATTERNS:
            if pat.search(line):
                findings.append((norm, name, line_no))
                break  # one finding per line is enough
    return findings


def staged_files() -> list[str]:
    """Files in the current commit's staged index."""
    result = subprocess.run(
        ["git", "diff", "--cached", "--name-only", "--diff-filter=ACMR"],
        capture_output=True, text=True, check=True,
    )
    return [line for line in result.stdout.splitlines() if line]


def tracked_files() -> list[str]:
    result = subprocess.run(
        ["git", "ls-files"], capture_output=True, text=True, check=True
    )
    return [line for line in result.stdout.splitlines() if line]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--all", action="store_true",
        help="Audit every tracked file rather than just the staged ones.",
    )
    parser.add_argument(
        "files", nargs="*",
        help="When invoked by pre-commit, the list of staged files is "
             "passed positionally. Falls back to `git diff --cached` if empty.",
    )
    args = parser.parse_args()

    if args.all:
        candidates = tracked_files()
    elif args.files:
        candidates = args.files
    else:
        candidates = staged_files()

    # ----- Layer 1: path-shape rejection ---------------------------------
    bad_paths = [f for f in candidates if is_forbidden(f)]
    # ----- Layer 2: content scan -----------------------------------------
    secret_findings: list[tuple[str, str, int]] = []
    for f in candidates:
        if is_forbidden(f):
            continue                     # already going to fail on path
        secret_findings.extend(scan_for_secrets(f))

    if not bad_paths and not secret_findings:
        return 0

    if bad_paths:
        print("ERROR: refusing to commit forbidden files:", file=sys.stderr)
        for f in bad_paths:
            print(f"  - {f}", file=sys.stderr)
        print(
            "\nThese paths are blocked because they typically contain "
            "private course material or secrets. Move them under user_data/ "
            "(gitignored), or update FORBIDDEN_GLOBS in "
            "scripts/check_pre_push.py if the rule is wrong.",
            file=sys.stderr,
        )

    if secret_findings:
        if bad_paths:
            print(file=sys.stderr)
        print(
            "ERROR: refusing to commit — API-key shapes detected:",
            file=sys.stderr,
        )
        for path, name, line in secret_findings:
            print(f"  - {path}:{line}  matches '{name}'", file=sys.stderr)
        print(
            "\nDo NOT push secrets to git history — even if the key is "
            "later rotated, every clone keeps the leaked version. Move "
            "the value into .env (gitignored), or if this is a false "
            "positive, add the path to _CONTENT_SCAN_PATH_ALLOW in "
            "scripts/check_pre_push.py with a comment.",
            file=sys.stderr,
        )
    return 1


if __name__ == "__main__":
    sys.exit(main())
