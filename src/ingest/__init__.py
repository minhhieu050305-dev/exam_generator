"""File ingest pipeline for the upload endpoint.

Takes uploaded files (yaml/yml/json/pdf/docx) and returns structured data
the materialiser can turn into a course folder. Each format lives in its
own submodule; `detect.classify_upload` picks the right one.

Public surface:
    classify_upload(filename, head)   -> UploadKind
    extract_pdf_text(raw)             -> ExtractedDocument
    extract_docx_text(raw)            -> ExtractedDocument
    parse_exam_config(raw)            -> dict   (validated by config.ExamConfig later)
    parse_question_bank(raw)          -> list[dict]  (validated by validate_bank)
    IngestError, UnsupportedFormat, EmptyDocument, EncryptedDocument
"""
from .errors import (
    IngestError,
    UnsupportedFormat,
    EmptyDocument,
    EncryptedDocument,
    CorruptedDocument,
    SparseDocument,
    MalformedConfig,
    MalformedBank,
)
from .detect import classify_upload, UploadKind
from .pdf import extract_pdf_text
from .docx_ import extract_docx_text
from .yaml_config import parse_exam_config
from .bank_json import parse_question_bank
from .chunk import chunk_document
from .models import ExtractedDocument

__all__ = [
    "classify_upload",
    "UploadKind",
    "extract_pdf_text",
    "extract_docx_text",
    "parse_exam_config",
    "parse_question_bank",
    "chunk_document",
    "ExtractedDocument",
    "IngestError",
    "UnsupportedFormat",
    "EmptyDocument",
    "EncryptedDocument",
    "CorruptedDocument",
    "SparseDocument",
    "MalformedConfig",
    "MalformedBank",
]
