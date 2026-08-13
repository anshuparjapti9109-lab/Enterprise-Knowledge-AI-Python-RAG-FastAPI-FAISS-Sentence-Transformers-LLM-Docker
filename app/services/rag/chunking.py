"""
Semantic chunking.

Splits cleaned page text into overlapping, token-bounded chunks while trying
to respect paragraph boundaries so that chunks remain semantically coherent
for embedding and retrieval.
"""
from __future__ import annotations

import re
import uuid
from dataclasses import dataclass

from app.services.rag.pdf_loader import PageRecord
from app.utils.config import get_settings
from app.utils.logger import get_logger

logger = get_logger("chunking")

# Simple, dependency-free whitespace tokenizer approximation. Using a real
# tokenizer (e.g. tiktoken) would be more precise, but a word-count heuristic
# is a good, fast approximation for chunk sizing and keeps the pipeline
# independent of any specific LLM's tokenizer.
_WORD_PATTERN = re.compile(r"\S+")


def count_tokens(text: str) -> int:
    """Approximate token count using whitespace-delimited word counting."""
    return len(_WORD_PATTERN.findall(text))


@dataclass
class Chunk:
    """A semantically coherent slice of a document, ready for embedding."""

    chunk_id: str
    document_id: str
    document_name: str
    page_number: int
    text: str
    token_count: int


class SemanticChunker:
    """
    Splits page text into overlapping chunks.

    Strategy:
        1. Split page text into paragraphs (blank-line separated).
        2. Greedily pack paragraphs into a chunk until `chunk_size_tokens`
           would be exceeded.
        3. When a chunk is finalized, start the next chunk with the last
           `chunk_overlap_tokens` worth of text from the end of the previous
           chunk, preserving continuity across chunk boundaries.
        4. Paragraphs longer than `chunk_size_tokens` are split on sentence
           boundaries as a fallback so no chunk ever exceeds the limit by a
           large margin.
    """

    def __init__(self, chunk_size_tokens: int | None = None, overlap_tokens: int | None = None) -> None:
        settings = get_settings()
        self.chunk_size_tokens = chunk_size_tokens or settings.chunk_size_tokens
        self.overlap_tokens = overlap_tokens or settings.chunk_overlap_tokens
        if self.overlap_tokens >= self.chunk_size_tokens:
            raise ValueError("chunk_overlap_tokens must be smaller than chunk_size_tokens")

    @staticmethod
    def _split_paragraphs(text: str) -> list[str]:
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
        return paragraphs

    @staticmethod
    def _split_sentences(text: str) -> list[str]:
        # Lightweight sentence splitter; avoids pulling in a heavy NLP dep.
        sentences = re.split(r"(?<=[.!?])\s+", text.strip())
        return [s for s in sentences if s]

    def _take_overlap_tail(self, text: str) -> str:
        """Return the trailing words of `text` worth ~overlap_tokens tokens."""
        words = _WORD_PATTERN.findall(text)
        if len(words) <= self.overlap_tokens:
            return text
        tail_words = words[-self.overlap_tokens :]
        return " ".join(tail_words)

    def chunk_page(self, page: PageRecord) -> list[Chunk]:
        """Chunk a single page into one or more overlapping `Chunk` objects."""
        paragraphs = self._split_paragraphs(page.text)
        if not paragraphs:
            return []

        chunks: list[Chunk] = []
        current_parts: list[str] = []
        current_tokens = 0

        def flush_current() -> str:
            """Finalize the current buffer into a Chunk; return overlap seed."""
            nonlocal current_parts, current_tokens
            chunk_text = "\n\n".join(current_parts).strip()
            if chunk_text:
                chunks.append(
                    Chunk(
                        chunk_id=str(uuid.uuid4()),
                        document_id=page.document_id,
                        document_name=page.document_name,
                        page_number=page.page_number,
                        text=chunk_text,
                        token_count=count_tokens(chunk_text),
                    )
                )
            overlap_seed = self._take_overlap_tail(chunk_text) if chunk_text else ""
            current_parts = [overlap_seed] if overlap_seed else []
            current_tokens = count_tokens(overlap_seed) if overlap_seed else 0
            return overlap_seed

        for paragraph in paragraphs:
            paragraph_tokens = count_tokens(paragraph)

            # Fallback: a single paragraph larger than the whole chunk budget
            # must itself be split on sentence boundaries.
            if paragraph_tokens > self.chunk_size_tokens:
                for sentence in self._split_sentences(paragraph):
                    sentence_tokens = count_tokens(sentence)
                    if current_tokens + sentence_tokens > self.chunk_size_tokens and current_parts:
                        flush_current()
                    current_parts.append(sentence)
                    current_tokens += sentence_tokens
                continue

            if current_tokens + paragraph_tokens > self.chunk_size_tokens and current_parts:
                flush_current()

            current_parts.append(paragraph)
            current_tokens += paragraph_tokens

        if current_parts:
            flush_current()

        logger.debug(f"Page {page.page_number} of {page.document_name} -> {len(chunks)} chunks")
        return chunks

    def chunk_document(self, pages: list[PageRecord]) -> list[Chunk]:
        """Chunk every page of a document and return the flattened chunk list."""
        all_chunks: list[Chunk] = []
        for page in pages:
            all_chunks.extend(self.chunk_page(page))
        logger.info(
            f"Chunked document into {len(all_chunks)} chunks "
            f"(chunk_size={self.chunk_size_tokens}, overlap={self.overlap_tokens})"
        )
        return all_chunks
