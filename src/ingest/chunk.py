"""Chunk extracted document text into seed-shaped passages.

The materialiser turns each chunk into one entry in question_bank.json,
which the existing rephrase/synthesise pipeline then uses as a seed.

Chunk sizing target: ~80-180 words. Below that, the LLM doesn't have enough
context to rephrase into a 4-option MCQ; above ~250 words the prompt gets
unwieldy and the model picks a narrow slice anyway.
"""
from __future__ import annotations

from .models import ExtractedDocument

MIN_WORDS = 30   # below this, drop the fragment (table of contents, page numbers)
TARGET_WORDS = 120
MAX_WORDS = 250


def chunk_document(doc: ExtractedDocument) -> list[str]:
    """Pack paragraphs into chunks roughly TARGET_WORDS long.

    Rules:
      * Never split a paragraph mid-sentence.
      * Pack consecutive small paragraphs together until we cross TARGET_WORDS.
      * Hard-split paragraphs longer than MAX_WORDS on sentence boundaries.
      * Drop any chunk under MIN_WORDS — they're typically headings, page
        numbers, or footers and produce weak seeds.
    """
    chunks: list[str] = []
    buffer: list[str] = []
    buffer_words = 0

    def flush() -> None:
        nonlocal buffer, buffer_words
        if buffer and buffer_words >= MIN_WORDS:
            chunks.append("\n\n".join(buffer))
        buffer = []
        buffer_words = 0

    for para in doc.paragraphs:
        words = para.split()
        n = len(words)

        if n > MAX_WORDS:
            flush()
            chunks.extend(_split_oversized(para))
            continue

        if buffer_words + n > MAX_WORDS:
            flush()
        buffer.append(para)
        buffer_words += n
        if buffer_words >= TARGET_WORDS:
            flush()

    flush()
    return chunks


def _split_oversized(para: str) -> list[str]:
    """Break one long paragraph into TARGET_WORDS-ish pieces at sentence ends."""
    sentences = _split_sentences(para)
    out: list[str] = []
    buf: list[str] = []
    buf_words = 0
    for sent in sentences:
        n = len(sent.split())
        if buf_words + n > MAX_WORDS and buf:
            out.append(" ".join(buf))
            buf = []
            buf_words = 0
        buf.append(sent)
        buf_words += n
        if buf_words >= TARGET_WORDS:
            out.append(" ".join(buf))
            buf = []
            buf_words = 0
    if buf and buf_words >= MIN_WORDS:
        out.append(" ".join(buf))
    return out


def _split_sentences(text: str) -> list[str]:
    """Crude sentence splitter — splits on `. ` / `? ` / `! ` followed by a
    capital. Good enough for educational prose; not robust to abbreviations
    in research-paper text, but the worst case is a slightly long sentence
    that still rephrases fine."""
    out: list[str] = []
    current: list[str] = []
    for token in text.split(" "):
        current.append(token)
        if token.endswith((".", "?", "!")) and len(token) > 1:
            out.append(" ".join(current))
            current = []
    if current:
        out.append(" ".join(current))
    return out
