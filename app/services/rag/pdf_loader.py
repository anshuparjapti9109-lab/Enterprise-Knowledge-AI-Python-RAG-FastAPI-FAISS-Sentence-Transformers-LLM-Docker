"""
PDF ingestion.

Reads PDF files with PyMuPDF (fitz), extracts per-page text and metadata,
computes a content hash for duplicate detection, and produces cleaned page
records ready for downstream chunking.
"""
from __future__ import annotations

import hashlib
import re
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import fitz  # PyMuPDF

from app.utils.logger import get_logger

logger = get_logger("pdf_loader")


@dataclass
class PageRecord:
    """A single cleaned page of text extracted from a PDF."""

    document_id: str
    document_name: str
    page_number: int
    text: str
    char_count: int = field(init=False)

    def __post_init__(self) -> None:
        self.char_count = len(self.text)


@dataclass
class DocumentRecord:
    """Metadata describing an ingested document."""

    document_id: str
    document_name: str
    file_path: str
    content_hash: str
    num_pages: int
    total_chars: int


class DuplicateDocumentError(Exception):
    """Raised when a document with an identical content hash already exists."""


class PDFLoader:
    """Loads PDFs, extracts text per page, and cleans it for chunking."""

    def __init__(self, known_hashes: dict[str, str] | None = None) -> None:
        # Maps content_hash -> document_id, used for duplicate detection.
        self._known_hashes: dict[str, str] = known_hashes or {}

    @staticmethod
    def _compute_file_hash(file_bytes: bytes) -> str:
        """Compute a SHA-256 hash of raw file bytes for dedup checks."""
        return hashlib.sha256(file_bytes).hexdigest()

    def is_duplicate(self, content_hash: str) -> str | None:
        """Return the existing document_id if this hash was already ingested."""
        return self._known_hashes.get(content_hash)

    def register_hash(self, content_hash: str, document_id: str) -> None:
        self._known_hashes[content_hash] = document_id

    @staticmethod
    def _clean_page_text(raw_text: str) -> str:
        """
        Clean a single page of extracted text.

        - Removes likely running headers/footers (short lines repeated near
          the top/bottom that are mostly digits, page markers, or all-caps).
        - Normalizes whitespace while preserving paragraph breaks.
        """
        if not raw_text or not raw_text.strip():
            return ""

        lines = raw_text.splitlines()
        cleaned_lines: list[str] = []

        page_marker_pattern = re.compile(r"^\s*(page\s*)?\d{1,4}\s*(/\s*\d{1,4})?\s*$", re.IGNORECASE)

        for line in lines:
            stripped = line.strip()
            if not stripped:
                cleaned_lines.append("")  # preserve paragraph breaks
                continue
            # Drop obvious page-number-only lines (headers/footers).
            if page_marker_pattern.match(stripped):
                continue
            # Drop very short, non-informative all-caps footer-like lines
            # (e.g. "CONFIDENTIAL", "INTERNAL USE ONLY") but keep normal text.
            if len(stripped) <= 40 and stripped.isupper() and len(stripped.split()) <= 6:
                continue
            cleaned_lines.append(stripped)

        # Collapse 3+ blank lines into a single paragraph break, then
        # normalize intra-line whitespace.
        text = "\n".join(cleaned_lines)
        text = re.sub(r"\n{3,}", "\n\n", text)
        text = re.sub(r"[ \t]{2,}", " ", text)
        text = re.sub(r" *\n *", "\n", text)
        return text.strip()

    def load(self, file_path: str | Path, document_name: str | None = None) -> tuple[DocumentRecord, list[PageRecord]]:
        """
        Load a single PDF file from disk.

        Raises:
            DuplicateDocumentError: if the file content was already ingested.
            ValueError: if the file cannot be parsed as a PDF.
        """
        file_path = Path(file_path)
        raw_bytes = file_path.read_bytes()
        content_hash = self._compute_file_hash(raw_bytes)

        existing_id = self.is_duplicate(content_hash)
        if existing_id:
            logger.warning(f"Duplicate document detected: {file_path.name} matches existing id={existing_id}")
            raise DuplicateDocumentError(
                f"Document '{file_path.name}' is a duplicate of already-ingested document '{existing_id}'."
            )

        try:
            pdf = fitz.open(file_path)
        except Exception as exc:  # pragma: no cover - fitz raises varied errors
            logger.error(f"Failed to open PDF {file_path}: {exc}")
            raise ValueError(f"Could not parse PDF file: {file_path.name}") from exc

        document_id = str(uuid.uuid4())
        name = document_name or file_path.name

        pages: list[PageRecord] = []
        total_chars = 0
        for page_index in range(pdf.page_count):
            page = pdf.load_page(page_index)
            raw_text = page.get_text("text")
            cleaned = self._clean_page_text(raw_text)
            if not cleaned:
                # Skip empty pages (e.g. scanned images with no text layer).
                logger.debug(f"Skipping empty page {page_index + 1} in {name}")
                continue
            record = PageRecord(
                document_id=document_id,
                document_name=name,
                page_number=page_index + 1,
                text=cleaned,
            )
            pages.append(record)
            total_chars += record.char_count

        pdf.close()

        if not pages:
            logger.warning(f"No extractable text found in {name}")

        document_record = DocumentRecord(
            document_id=document_id,
            document_name=name,
            file_path=str(file_path),
            content_hash=content_hash,
            num_pages=len(pages),
            total_chars=total_chars,
        )
        self.register_hash(content_hash, document_id)

        logger.info(
            f"Loaded document '{name}' id={document_id} pages_with_text={len(pages)} total_chars={total_chars}"
        )
        return document_record, pages

    def load_many(self, file_paths: Iterable[str | Path]) -> list[tuple[DocumentRecord, list[PageRecord]]]:
        """Load multiple PDFs, skipping (and logging) duplicates/errors."""
        results: list[tuple[DocumentRecord, list[PageRecord]]] = []
        for path in file_paths:
            try:
                results.append(self.load(path))
            except (DuplicateDocumentError, ValueError) as exc:
                logger.warning(f"Skipping {path}: {exc}")
        return results
