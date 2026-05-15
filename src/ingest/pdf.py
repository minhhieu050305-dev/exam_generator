"""PDF text extraction via pypdf.

We don't OCR — if the PDF is scan-only, every page returns empty text and
we raise EmptyDocument with the 'scan-only' hint. Adding OCR would mean
pulling in tesseract and is out of scope for the upload pipeline.
"""
from __future__ import annotations

from io import BytesIO

from .errors import (
    CorruptedDocument,
    EmptyDocument,
    EncryptedDocument,
)
from .models import ExtractedDocument


def extract_pdf_text(raw: bytes, *, filename: str = "uploaded.pdf") -> ExtractedDocument:
    """Extract text from a PDF byte string.

    Raises one of:
        CorruptedDocument     - pypdf could not parse the header
        EncryptedDocument     - PDF is password-protected
        EmptyDocument         - parsed fine, but produced zero readable text
                                (almost always means a scan-only PDF)
    """
    try:
        from pypdf import PdfReader
        from pypdf.errors import PdfReadError
    except ImportError as exc:  # pragma: no cover — covered by requirements.txt
        raise RuntimeError(
            "pypdf is not installed. Run `pip install -r requirements.txt`."
        ) from exc

    try:
        reader = PdfReader(BytesIO(raw))
    except PdfReadError as exc:
        raise CorruptedDocument(
            f"{filename}: PDF is corrupted or not a valid PDF. ({exc})"
        ) from None
    except Exception as exc:
        # pypdf occasionally surfaces stdlib errors (zlib, struct) on
        # malformed input. Treat them all as "corrupted".
        raise CorruptedDocument(
            f"{filename}: could not parse PDF. ({type(exc).__name__})"
        ) from None

    if reader.is_encrypted:
        # pypdf supports empty-password decryption for some PDFs — try it
        # once before giving up.
        try:
            ok = reader.decrypt("")
        except Exception:
            ok = 0
        if not ok:
            raise EncryptedDocument(
                f"{filename}: PDF is password-protected. Remove the password "
                "and re-upload, or use Print-to-PDF to produce an unencrypted copy."
            )

    paragraphs: list[str] = []
    page_count = len(reader.pages)
    for page in reader.pages:
        try:
            text = page.extract_text() or ""
        except Exception:
            # A single bad page should not abort the whole document.
            text = ""
        text = text.strip()
        if not text:
            continue
        for block in _split_into_paragraphs(text):
            paragraphs.append(block)

    word_count = sum(len(p.split()) for p in paragraphs)
    if not paragraphs:
        raise EmptyDocument(
            f"{filename}: no readable text. This usually means the PDF is "
            "scan-only (images of pages) rather than a text PDF. Run OCR on "
            "the file or upload a text-based PDF instead."
        )

    return ExtractedDocument(
        filename=filename,
        paragraphs=paragraphs,
        page_count=page_count,
        word_count=word_count,
    )


def _split_into_paragraphs(text: str) -> list[str]:
    """Split one page's text into paragraph-sized blocks.

    PDFs rarely have clean paragraph breaks; blank lines are the most
    reliable signal. We also collapse runs of internal whitespace so a
    chunk looks like real prose, not column-broken fragments.
    """
    out: list[str] = []
    for block in text.replace("\r", "").split("\n\n"):
        block = " ".join(line.strip() for line in block.splitlines() if line.strip())
        if block:
            out.append(block)
    return out
