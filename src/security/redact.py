"""Strip API-key shapes before they reach logs / error reports.

Every `logger.exception` / `logger.error` callsite that touches LLM
response data goes through `redact()` first. The patterns match the
public formats published by each provider — minimum length picked so
short test strings (e.g. `"sk-"` alone) don't false-positive into
unreadable output.
"""
from __future__ import annotations

import re
from typing import Final

REDACTION_PLACEHOLDER: Final[str] = "***REDACTED***"

# Key formats per provider. Lengths picked from real key shapes.
SECRET_PATTERNS: Final[list[re.Pattern[str]]] = [
    re.compile(r"sk-ant-[A-Za-z0-9_\-]{20,}"),                  # Anthropic
    re.compile(r"sk-(?:proj-|svcacct-)?[A-Za-z0-9_\-]{30,}"),   # OpenAI (incl. project/service)
    re.compile(r"gsk_[A-Za-z0-9]{20,}"),                        # Groq
    re.compile(r"sk-or-(?:v1-)?[A-Za-z0-9]{20,}"),              # OpenRouter
    re.compile(r"AKIA[0-9A-Z]{16}"),                            # AWS access key
    re.compile(r"gh[ps]_[A-Za-z0-9]{30,}"),                     # GitHub PAT
    re.compile(r"xox[baprs]-[A-Za-z0-9-]{10,}"),                # Slack
    re.compile(r"\bBearer\s+[A-Za-z0-9._\-]{20,}"),             # Generic Bearer
]


def redact(text: str | bytes) -> str:
    """Replace any matched secret shape with REDACTION_PLACEHOLDER.

    Non-str inputs are coerced (we redact strings of error reports that
    might be bytes from a network library).
    """
    if isinstance(text, bytes):
        text = text.decode("utf-8", errors="replace")
    elif not isinstance(text, str):
        text = str(text)
    for pat in SECRET_PATTERNS:
        text = pat.sub(REDACTION_PLACEHOLDER, text)
    return text
