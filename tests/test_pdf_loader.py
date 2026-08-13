"""Unit tests for app.services.rag.pdf_loader."""
from __future__ import annotations

import pytest

from app.services.rag.pdf_loader import DuplicateDocumentError, PDFLoader


def test_load_extracts_pages_and_metadata(sample_pdf_path):
    loader = PDFLoader()
    document, pages = loader.load(sample_pdf_path, document_name="handbook.pdf")

    assert document.document_name == "handbook.pdf"
    assert document.num_pages == len(pages)
    assert len(pages) == 2
    assert "Working Hours" in pages[0].text
    assert "Leave Policy" in pages[1].text


def test_duplicate_upload_is_rejected(sample_pdf_path):
    loader = PDFLoader()
    loader.load(sample_pdf_path, document_name="handbook.pdf")
    with pytest.raises(DuplicateDocumentError):
        loader.load(sample_pdf_path, document_name="handbook_copy.pdf")


def test_clean_page_text_strips_page_numbers():
    cleaned = PDFLoader._clean_page_text("Page 3\n\nActual content here.\n\n3")
    assert "Page 3" not in cleaned
    assert "Actual content here." in cleaned


def test_clean_page_text_handles_empty_input():
    assert PDFLoader._clean_page_text("") == ""
    assert PDFLoader._clean_page_text("   \n\n   ") == ""
