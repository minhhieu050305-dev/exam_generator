"""Tests for src/ingest/* — file-type detection, PDF + DOCX text extraction,
config / bank parsing, document chunking."""
from __future__ import annotations

from io import BytesIO

import pytest

from src.ingest import (
    UploadKind,
    chunk_document,
    classify_upload,
    extract_docx_text,
    extract_pdf_text,
    parse_exam_config,
    parse_question_bank,
)
from src.ingest.errors import (
    CorruptedDocument,
    EmptyDocument,
    EncryptedDocument,
    MalformedBank,
    MalformedConfig,
    UnsupportedFormat,
)
from src.ingest.models import ExtractedDocument


# ---------------------------------------------------------------------------
# classify_upload
# ---------------------------------------------------------------------------
class TestClassify:
    def test_yaml(self):
        assert classify_upload("exam_config.yaml", b"course_name: x") == UploadKind.EXAM_CONFIG

    def test_yml(self):
        assert classify_upload("config.yml", b"") == UploadKind.EXAM_CONFIG

    def test_json(self):
        assert classify_upload("bank.json", b"[]") == UploadKind.QUESTION_BANK

    def test_pdf_with_magic(self):
        assert classify_upload("paper.pdf", b"%PDF-1.7\n") == UploadKind.PDF

    def test_pdf_without_magic_rejected(self):
        with pytest.raises(UnsupportedFormat):
            classify_upload("fake.pdf", b"not a pdf")

    def test_docx_with_magic(self):
        assert classify_upload("notes.docx", b"PK\x03\x04rest") == UploadKind.DOCX

    def test_docx_without_magic_rejected(self):
        with pytest.raises(UnsupportedFormat):
            classify_upload("fake.docx", b"plain text")

    def test_doc_legacy_recognised(self):
        # We classify .doc so the upload endpoint can return the right
        # error; the actual parser refuses it.
        assert classify_upload("old.doc", b"\xd0\xcf\x11\xe0") == UploadKind.DOC

    def test_unknown_extension_rejected(self):
        with pytest.raises(UnsupportedFormat) as exc:
            classify_upload("paper.rtf", b"{\\rtf1")
        assert ".rtf" in str(exc.value).lower() or "unsupported" in str(exc.value).lower()


# ---------------------------------------------------------------------------
# YAML parser
# ---------------------------------------------------------------------------
class TestExamConfigParser:
    def test_valid_yaml(self):
        raw = b"course_name: Test\ntotal_marks: 10\n"
        data = parse_exam_config(raw, filename="x.yaml")
        assert data["course_name"] == "Test"

    def test_empty_file_rejected(self):
        with pytest.raises(MalformedConfig, match="empty"):
            parse_exam_config(b"", filename="x.yaml")

    def test_invalid_yaml_rejected(self):
        with pytest.raises(MalformedConfig):
            parse_exam_config(b"course_name: [unbalanced", filename="x.yaml")

    def test_non_mapping_rejected(self):
        with pytest.raises(MalformedConfig, match="mapping"):
            parse_exam_config(b"- just\n- a\n- list\n", filename="x.yaml")

    def test_utf8_bom_tolerated(self):
        raw = b"\xef\xbb\xbfcourse_name: BOM\n"
        data = parse_exam_config(raw, filename="x.yaml")
        assert data["course_name"] == "BOM"


# ---------------------------------------------------------------------------
# JSON bank parser
# ---------------------------------------------------------------------------
class TestQuestionBankParser:
    def test_valid_list(self):
        out = parse_question_bank(b'[{"id": "Q1"}]', filename="b.json")
        assert out == [{"id": "Q1"}]

    def test_invalid_json_rejected(self):
        with pytest.raises(MalformedBank, match="line"):
            parse_question_bank(b"{not json", filename="b.json")

    def test_non_array_rejected(self):
        with pytest.raises(MalformedBank, match="array"):
            parse_question_bank(b'{"id": "Q1"}', filename="b.json")


# ---------------------------------------------------------------------------
# PDF extraction
# ---------------------------------------------------------------------------
def _make_pdf(text_pages: list[str]) -> bytes:
    """Build a minimal valid PDF containing the given text. Uses pypdf
    to assemble it so we exercise the real parser on the round-trip."""
    pypdf = pytest.importorskip("pypdf")
    from pypdf import PdfWriter
    from pypdf.generic import RectangleObject

    # pypdf can't easily author content streams for text without a font,
    # so we build a writer with empty pages and append a content stream
    # manually. Simpler approach: use reportlab if available, else skip.
    reportlab = pytest.importorskip("reportlab", reason="reportlab not installed; PDF generation skipped")
    from reportlab.pdfgen import canvas
    from reportlab.lib.pagesizes import letter

    buf = BytesIO()
    c = canvas.Canvas(buf, pagesize=letter)
    for page_text in text_pages:
        text_obj = c.beginText(40, 750)
        for line in page_text.split("\n"):
            text_obj.textLine(line)
        c.drawText(text_obj)
        c.showPage()
    c.save()
    return buf.getvalue()


class TestPDFExtraction:
    def test_corrupted_pdf_rejected(self):
        with pytest.raises(CorruptedDocument):
            extract_pdf_text(b"not a pdf at all", filename="broken.pdf")

    def test_real_pdf_extracted(self):
        raw = _make_pdf(["Backpropagation propagates gradients through the layers of a neural network using the chain rule of calculus."])
        doc = extract_pdf_text(raw, filename="lecture.pdf")
        assert doc.filename == "lecture.pdf"
        assert doc.page_count == 1
        assert doc.word_count > 5
        assert any("backprop" in p.lower() for p in doc.paragraphs)

    def test_empty_pdf_raises(self):
        # A valid PDF with no text content surfaces as EmptyDocument.
        raw = _make_pdf([""])
        with pytest.raises(EmptyDocument):
            extract_pdf_text(raw, filename="blank.pdf")


# ---------------------------------------------------------------------------
# DOCX extraction
# ---------------------------------------------------------------------------
def _make_docx(paragraphs: list[str]) -> bytes:
    from docx import Document
    doc = Document()
    for p in paragraphs:
        doc.add_paragraph(p)
    buf = BytesIO()
    doc.save(buf)
    return buf.getvalue()


class TestDOCXExtraction:
    def test_real_docx_extracted(self):
        raw = _make_docx([
            "Gradient descent updates parameters in the opposite direction of the gradient.",
            "Learning rate controls the step size.",
        ])
        doc = extract_docx_text(raw, filename="notes.docx")
        assert doc.filename == "notes.docx"
        assert doc.word_count >= 10
        assert len(doc.paragraphs) == 2

    def test_corrupted_docx_rejected(self):
        with pytest.raises(CorruptedDocument):
            extract_docx_text(b"not a docx archive", filename="broken.docx")

    def test_empty_docx_raises(self):
        raw = _make_docx([])
        with pytest.raises(EmptyDocument):
            extract_docx_text(raw, filename="blank.docx")


# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------
class TestChunkDocument:
    def test_short_doc_below_threshold_dropped(self):
        doc = ExtractedDocument(filename="x", paragraphs=["one two three"], word_count=3)
        assert chunk_document(doc) == []

    def test_target_size_pack(self):
        small_paras = ["word " * 20 for _ in range(8)]
        doc = ExtractedDocument(
            filename="x",
            paragraphs=[p.strip() for p in small_paras],
            word_count=160,
        )
        chunks = chunk_document(doc)
        assert chunks, "expected at least one chunk"
        # Each chunk should be at least MIN_WORDS long.
        assert all(len(c.split()) >= 30 for c in chunks)

    def test_oversized_para_split(self):
        # One single very long paragraph should be split on sentence ends.
        long_para = "This is a long sentence. " * 80
        doc = ExtractedDocument(filename="x", paragraphs=[long_para], word_count=400)
        chunks = chunk_document(doc)
        assert len(chunks) >= 2
