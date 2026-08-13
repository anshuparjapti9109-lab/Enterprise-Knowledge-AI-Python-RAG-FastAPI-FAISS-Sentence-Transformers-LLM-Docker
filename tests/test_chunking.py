"""Unit tests for app.services.rag.chunking."""
from __future__ import annotations

import pytest

from app.services.rag.chunking import SemanticChunker, count_tokens
from app.services.rag.pdf_loader import PageRecord


def make_page(text: str, page_number: int = 1) -> PageRecord:
    return PageRecord(document_id="doc-1", document_name="test.pdf", page_number=page_number, text=text)


def test_count_tokens_basic():
    assert count_tokens("hello world") == 2
    assert count_tokens("") == 0
    assert count_tokens("   ") == 0


def test_chunker_rejects_invalid_overlap():
    with pytest.raises(ValueError):
        SemanticChunker(chunk_size_tokens=100, overlap_tokens=100)


def test_chunk_empty_page_returns_no_chunks():
    chunker = SemanticChunker(chunk_size_tokens=50, overlap_tokens=10)
    page = make_page("")
    assert chunker.chunk_page(page) == []


def test_chunk_short_page_produces_single_chunk():
    chunker = SemanticChunker(chunk_size_tokens=100, overlap_tokens=10)
    page = make_page("This is a short paragraph.\n\nIt has two parts.")
    chunks = chunker.chunk_page(page)
    assert len(chunks) == 1
    assert chunks[0].document_id == "doc-1"
    assert chunks[0].page_number == 1
    assert "short paragraph" in chunks[0].text


def test_chunk_long_page_produces_multiple_overlapping_chunks():
    chunker = SemanticChunker(chunk_size_tokens=20, overlap_tokens=5)
    paragraphs = [f"Paragraph number {i} contains several distinct words for testing purposes." for i in range(10)]
    page = make_page("\n\n".join(paragraphs))

    chunks = chunker.chunk_page(page)
    assert len(chunks) > 1
    for chunk in chunks:
        # Allow some slack since paragraphs are kept intact.
        assert chunk.token_count <= 40

    # Verify overlap: some words from the end of chunk N should appear at
    # the start of chunk N+1.
    first_chunk_tail_words = set(chunks[0].text.split()[-5:])
    second_chunk_head_words = set(chunks[1].text.split()[:10])
    assert first_chunk_tail_words & second_chunk_head_words


def test_chunk_document_aggregates_all_pages():
    chunker = SemanticChunker(chunk_size_tokens=100, overlap_tokens=10)
    pages = [make_page("Page one content here.", 1), make_page("Page two content here.", 2)]
    chunks = chunker.chunk_document(pages)
    assert len(chunks) == 2
    assert {c.page_number for c in chunks} == {1, 2}


def test_oversized_paragraph_is_split_on_sentences():
    chunker = SemanticChunker(chunk_size_tokens=10, overlap_tokens=2)
    long_paragraph = " ".join([f"Sentence {i} is here." for i in range(20)])
    page = make_page(long_paragraph)
    chunks = chunker.chunk_page(page)
    assert len(chunks) > 1
