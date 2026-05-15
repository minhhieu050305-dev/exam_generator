"""File-type detection for uploads.

We classify by extension first, then sanity-check with magic bytes where
practical. The point isn't to defeat a determined attacker (the server
already has size limits, CSP, and rate limiting) — it's to give the user
a clear error before we try to parse a .pdf that's actually a .docx, or
refuse a .doc binary file early with a helpful message.
"""
from __future__ import annotations

from enum import Enum
from pathlib import Path

from .errors import UnsupportedFormat


class UploadKind(str, Enum):
    EXAM_CONFIG = "exam_config"     # exam_config.yaml / .yml
    QUESTION_BANK = "question_bank"  # question_bank.json
    PDF = "pdf"
    DOCX = "docx"
    DOC = "doc"                      # legacy binary Word — we refuse


# Magic-byte prefixes. None of these are forgery-proof; they're a sanity
# check that flags obvious mismatches (a .pdf that doesn't start with %PDF).
_PDF_MAGIC = b"%PDF-"
_DOCX_MAGIC = b"PK\x03\x04"   # zip — .docx is a zip container
_DOC_MAGIC = b"\xd0\xcf\x11\xe0"  # OLE compound file (legacy .doc)


def classify_upload(filename: str, head: bytes) -> UploadKind:
    """Decide which kind of upload `filename` is.

    Args:
        filename: original client-supplied name. Used for extension match
            and to recognise the conventional `exam_config.yaml` /
            `question_bank.json` names.
        head: first ~16 bytes of the file body, for magic-byte checks.

    Raises:
        UnsupportedFormat: extension not in the allowed set, or magic
            bytes contradict the extension.
    """
    name = Path(filename).name.lower()
    suffix = Path(name).suffix

    if suffix in (".yaml", ".yml"):
        return UploadKind.EXAM_CONFIG

    if suffix == ".json":
        return UploadKind.QUESTION_BANK

    if suffix == ".pdf":
        if head and not head.startswith(_PDF_MAGIC):
            raise UnsupportedFormat(
                f"{filename}: extension is .pdf but the file does not start "
                "with a PDF header. Re-export from your PDF tool and retry."
            )
        return UploadKind.PDF

    if suffix == ".docx":
        if head and not head.startswith(_DOCX_MAGIC):
            raise UnsupportedFormat(
                f"{filename}: extension is .docx but the file is not a "
                "valid Office Open XML archive. Re-save from Word and retry."
            )
        return UploadKind.DOCX

    if suffix == ".doc":
        # We accept the kind so the upload endpoint can return the
        # specific 'convert to .docx' guidance. Parser refuses by design.
        return UploadKind.DOC

    raise UnsupportedFormat(
        f"{filename}: unsupported file type {suffix!r}. "
        "Allowed: .yaml, .yml, .json, .pdf, .docx."
    )
