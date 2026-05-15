"""Parse an uploaded question_bank.json into the list[dict] shape the
materialiser hands to validate_bank()."""
from __future__ import annotations

import json

from .errors import MalformedBank


def parse_question_bank(raw: bytes, *, filename: str = "question_bank.json") -> list[dict]:
    """Decode + json-parse. Schema validation happens later in validate_bank()
    so the upload endpoint can keep the same error path for both."""
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise MalformedBank(
            f"{filename}: not a UTF-8 text file ({exc.reason})."
        ) from None

    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise MalformedBank(
            f"{filename}: invalid JSON at line {exc.lineno}, column {exc.colno}: {exc.msg}."
        ) from None

    if not isinstance(data, list):
        raise MalformedBank(
            f"{filename}: top-level must be a JSON array of bank entries, "
            f"got {type(data).__name__}."
        )
    return data
