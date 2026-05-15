"""DOCX text extraction via python-docx.

Module name has a trailing underscore so `from .docx_ import …` doesn't
shadow the third-party `docx` package.
"""
from __future__ import annotations

from io import BytesIO

from .errors import (
    CorruptedDocument,
    EmptyDocument,
)
from .models import ExtractedDocument


def extract_docx_text(raw: bytes, *, filename: str = "uploaded.docx") -> ExtractedDocument:
    """Extract paragraphs from a .docx byte string.

    Raises CorruptedDocument if python-docx can't open the archive, and
    EmptyDocument if the document contains no readable paragraphs.

    Note: python-docx silently skips header/footer/textbox content. That's
    acceptable here — body paragraphs are what we want for question seeds.
    """
    try:
        from docx import Document
        from docx.opc.exceptions import PackageNotFoundError
    except ImportError as exc:  # pragma: no cover — covered by requirements.txt
        raise RuntimeError(
            "python-docx is not installed. Run `pip install -r requirements.txt`."
        ) from exc

    try:
        document = Document(BytesIO(raw))
    except PackageNotFoundError as exc:
        raise CorruptedDocument(
            f"{filename}: not a valid .docx archive. ({exc})"
        ) from None
    except Exception as exc:
        raise CorruptedDocument(
            f"{filename}: could not open Word document. ({type(exc).__name__})"
        ) from None

    paragraphs: list[str] = []
    for para in document.paragraphs:
        text = (para.text or "").strip()
        if text:
            paragraphs.append(text)

    # Pull table cell text too — slide decks exported as .docx often live
    # entirely in tables.
    for table in document.tables:
        for row in table.rows:
            row_text = " | ".join(
                cell.text.strip() for cell in row.cells if cell.text.strip()
            )
            if row_text:
                paragraphs.append(row_text)

    word_count = sum(len(p.split()) for p in paragraphs)
    if not paragraphs:
        raise EmptyDocument(
            f"{filename}: Word document has no readable text. The file may "
            "contain only images / drawings, or its body is empty."
        )

    return ExtractedDocument(
        filename=filename,
        paragraphs=paragraphs,
        page_count=None,
        word_count=word_count,
    )
