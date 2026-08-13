"""
Shared pytest fixtures.

Forces the app into an isolated, temporary data directory and the offline
"mock" LLM provider so the full test suite runs deterministically without
network access or API keys.
"""
from __future__ import annotations

import os
from pathlib import Path

import pytest

os.environ.setdefault("LLM_PROVIDER", "mock")
os.environ.setdefault("ENVIRONMENT", "development")


@pytest.fixture()
def tmp_settings(tmp_path, monkeypatch):
    """Provide a Settings instance pointed at an isolated temp directory."""
    from app.utils.config import Settings

    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("UPLOAD_DIR", str(tmp_path / "data" / "uploads"))
    monkeypatch.setenv("INDEX_DIR", str(tmp_path / "data" / "index"))
    monkeypatch.setenv("CACHE_DIR", str(tmp_path / "data" / "cache"))
    monkeypatch.setenv("LOG_DIR", str(tmp_path / "data" / "logs"))
    monkeypatch.setenv("EVAL_REPORT_DIR", str(tmp_path / "data" / "eval_reports"))
    monkeypatch.setenv("LLM_PROVIDER", "mock")

    settings = Settings(
        data_dir=tmp_path / "data",
        upload_dir=tmp_path / "data" / "uploads",
        index_dir=tmp_path / "data" / "index",
        cache_dir=tmp_path / "data" / "cache",
        log_dir=tmp_path / "data" / "logs",
        eval_report_dir=tmp_path / "data" / "eval_reports",
        llm_provider="mock",
    )
    settings.ensure_directories()
    return settings


@pytest.fixture()
def sample_pdf_path(tmp_path) -> Path:
    """Generate a minimal, real PDF file on disk for ingestion tests."""
    import fitz

    pdf_path = tmp_path / "sample.pdf"
    doc = fitz.open()
    page1 = doc.new_page()
    page1.insert_text(
        (72, 72),
        "Employee Handbook\n\n"
        "Section 1: Working Hours\n"
        "All full-time employees are expected to work forty hours per week. "
        "Employees must complete their timesheets every Friday before 5 PM.\n\n"
        "Section 2: Remote Work Policy\n"
        "Employees may work remotely up to three days per week with manager approval. "
        "Remote work requests must be submitted at least one week in advance.",
    )
    page2 = doc.new_page()
    page2.insert_text(
        (72, 72),
        "Section 3: Leave Policy\n\n"
        "Full-time employees accrue fifteen days of paid time off per year. "
        "Unused leave may be carried over up to five days into the next calendar year.",
    )
    doc.save(pdf_path)
    doc.close()
    return pdf_path
