"""Security utilities shared across the codebase.

  * `redact(text)` strips API-key shapes / bearer tokens before logging.
  * `resolve_course(name)` blocks path-traversal attempts via `..`.

Phase D adds these incrementally; Phase E will move web-specific
hygiene helpers in here too.
"""
from .redact import redact, SECRET_PATTERNS
from .paths import resolve_course

__all__ = ["redact", "SECRET_PATTERNS", "resolve_course"]
