"""Shared dataclasses for the ingest pipeline."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class ExtractedDocument:
    """One document's worth of extracted text + provenance.

    `paragraphs` keeps the original block structure so the materialiser
    can chunk on semantic boundaries instead of mid-sentence.
    """
    filename: str
    paragraphs: list[str] = field(default_factory=list)
    page_count: int | None = None
    word_count: int = 0

    @property
    def text(self) -> str:
        return "\n\n".join(self.paragraphs)

    @property
    def is_sparse(self) -> bool:
        # 40 words ~= one short paragraph. Below this a chunk-per-topic
        # strategy can't produce more than 1-2 seeds; tell the user.
        return self.word_count < 40
