"""Parse an uploaded exam_config.yaml into a dict the rest of the system
already knows how to validate (config.ExamConfig)."""
from __future__ import annotations

import yaml

from .errors import MalformedConfig


def parse_exam_config(raw: bytes, *, filename: str = "exam_config.yaml") -> dict:
    """Decode + yaml-parse the upload. Schema validation happens later when
    ExamConfig(**data) is constructed by the materialiser; here we only
    surface decoding and YAML errors with user-facing messages.
    """
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise MalformedConfig(
            f"{filename}: not a UTF-8 text file ({exc.reason})."
        ) from None

    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        # yaml.YAMLError stringifies as "while scanning at line X, column Y".
        # That's already user-friendly — keep it.
        raise MalformedConfig(f"{filename}: {exc}") from None

    if data is None:
        raise MalformedConfig(f"{filename}: file is empty.")
    if not isinstance(data, dict):
        raise MalformedConfig(
            f"{filename}: top-level must be a YAML mapping, got {type(data).__name__}."
        )
    return data
