"""Ingest-time errors. All inherit from IngestError so /api/upload can map
them to HTTP 400 with the user-facing message intact."""
from __future__ import annotations


class IngestError(ValueError):
    """Base class. The string form is shown directly to the user."""


class UnsupportedFormat(IngestError):
    """File extension / magic bytes don't match any supported type."""


class EmptyDocument(IngestError):
    """PDF/Word file had no extractable text. Often a scan-only PDF."""


class EncryptedDocument(IngestError):
    """PDF is password-protected and we have no password."""


class CorruptedDocument(IngestError):
    """File header is unreadable — truncated upload or wrong-format-as-pdf."""


class SparseDocument(IngestError):
    """Extracted text is too short to derive any useful seeds from.

    Distinct from EmptyDocument so the UI can offer 'generated questions
    may be limited' rather than 'try a different file'.
    """


class MalformedConfig(IngestError):
    """exam_config.yaml failed YAML parsing or schema validation."""


class MalformedBank(IngestError):
    """question_bank.json failed JSON parsing or schema validation."""
