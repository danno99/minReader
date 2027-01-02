"""Shared context managers and helpers for minReader unit tests."""

from __future__ import annotations

import contextlib
import tempfile
from collections.abc import Iterator
from pathlib import Path
from unittest import mock

import parser
import storage
from models import Book


@contextlib.contextmanager
def temp_cache_dir(subdir: str = "") -> Iterator[Path]:
    """Patch storage.CACHE_BOOKS_DIR to a fresh temporary directory for the duration of a test."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / subdir if subdir else Path(tmp)
        with mock.patch.object(storage, "CACHE_BOOKS_DIR", root):
            yield root


@contextlib.contextmanager
def temp_pdf_book(pdf_bytes: bytes, filename: str = "test.pdf") -> Iterator[Book]:
    """Open a PDF lazily inside an isolated temp cache dir and clean it up on exit."""
    with temp_cache_dir():
        book = parser.open_pdf_lazy(pdf_bytes, filename)
        try:
            yield book
        finally:
            storage.delete_cached_book(book.book_id)
