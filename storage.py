"""Disk cache, SHA-256 book storage, annotations, covers, and PDF handle/preview LRU caches."""

from __future__ import annotations

import asyncio
import atexit
import json
import logging
import re
import shutil
import threading
import time
from collections import OrderedDict
from pathlib import Path

import pymupdf

from config import DEFAULT_LANGUAGE
from models import CACHE_BOOKS_DIR, Book
from structured_pages import evict_page_resolver

_page_locks: dict[tuple[str, int], asyncio.Lock] = {}
cache_write_lock = threading.Lock()
pdf_doc_lock = threading.Lock()
_pdf_doc_cache: tuple[str, pymupdf.Document] | None = None
_preview_cache_lock = threading.Lock()
_preview_cache: OrderedDict[tuple[str, int, int], bytes] = OrderedDict()
_PREVIEW_CACHE_MAX = 32
_pending_saves_lock = threading.Lock()
_pending_saves: dict[tuple[str, str], tuple[Book, str, threading.Timer]] = {}

_LANG_SLUG_RE = re.compile(r"[^a-z0-9]+")
logger = logging.getLogger(__name__)


def is_safe_book_id(book_id: str) -> bool:
    """Return True if book_id is a non-empty single path segment safe to join under CACHE_BOOKS_DIR."""
    return bool(book_id) and "/" not in book_id and "\\" not in book_id and ".." not in book_id


def _lang_slug(target_language: str) -> str:
    slug = _LANG_SLUG_RE.sub("_", (target_language or DEFAULT_LANGUAGE).strip().lower()).strip("_")
    return slug or "original"


def get_page_lock(book_id: str, page_idx: int) -> asyncio.Lock:
    """Return a per-(book, page) asyncio Lock to deduplicate concurrent parses of the same page."""
    key = (book_id, page_idx)
    lock = _page_locks.get(key)
    if lock is None:
        lock = asyncio.Lock()
        _page_locks[key] = lock
    return lock


def get_cached_pdf_doc(book_id: str, pdf_bytes: bytes | None = None) -> pymupdf.Document | None:
    """Return a cached PyMuPDF Document handle (caller must hold pdf_doc_lock)."""
    global _pdf_doc_cache
    if _pdf_doc_cache is not None and _pdf_doc_cache[0] == book_id:
        return _pdf_doc_cache[1]
    src_pdf = book_source_pdf_path(book_id)
    if src_pdf.exists():
        doc = pymupdf.open(str(src_pdf))
    elif pdf_bytes:
        doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    else:
        return None
    if _pdf_doc_cache is not None:
        try:
            _pdf_doc_cache[1].close()
        except Exception:
            pass
    _pdf_doc_cache = (book_id, doc)
    return doc


def close_cached_pdf_doc(book_id: str | None = None) -> None:
    """Close the cached PyMuPDF handle (optionally only if matching book_id) and evict its resolver."""
    global _pdf_doc_cache
    with pdf_doc_lock:
        if _pdf_doc_cache is not None and (book_id is None or _pdf_doc_cache[0] == book_id):
            try:
                _pdf_doc_cache[1].close()
            except Exception:
                pass
            _pdf_doc_cache = None
    evict_page_resolver(book_id)


atexit.register(close_cached_pdf_doc)


def book_cache_dir(sha256_hex: str) -> Path:
    return CACHE_BOOKS_DIR / sha256_hex


def book_media_dir(sha256_hex: str) -> Path:
    return book_cache_dir(sha256_hex) / "media"


def book_cache_path(sha256_hex: str, target_language: str = DEFAULT_LANGUAGE) -> Path:
    return book_cache_dir(sha256_hex) / f"{_lang_slug(target_language)}.json"


def book_source_pdf_path(sha256_hex: str) -> Path:
    return book_cache_dir(sha256_hex) / "source.pdf"


def book_cover_path(sha256_hex: str) -> Path:
    return book_cache_dir(sha256_hex) / "cover.jpg"


def book_annotations_path(sha256_hex: str) -> Path:
    return book_cache_dir(sha256_hex) / "annotations.json"


def atomic_write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    tmp.replace(path)


def atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def save_cover_from_image_bytes(sha256_hex: str, img_bytes: bytes, filetype: str) -> None:
    """Save a crisp <= 280px wide JPEG thumbnail to cover.jpg (ignores errors on corrupt images)."""
    if not img_bytes or not is_safe_book_id(sha256_hex):
        return
    try:
        doc = pymupdf.open(stream=img_bytes, filetype=filetype)
        try:
            if len(doc) == 0:
                return
            page = doc[0]
            scale = min(1.0, 280.0 / max(1.0, page.rect.width))
            jpg = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False).tobytes("jpeg", jpg_quality=82)
            atomic_write_bytes(book_cover_path(sha256_hex), jpg)
        finally:
            doc.close()
    except Exception:
        pass


def has_pdf_source(book: Book) -> bool:
    """Return True if a PDF book has raw PDF data on disk or in memory for parsing/preview."""
    return bool(book.pdf_bytes) or (bool(book.book_id) and book_source_pdf_path(book.book_id).exists())


def load_cached_book(sha256_hex: str, target_language: str = DEFAULT_LANGUAGE) -> Book | None:
    """Load a previously parsed Book from ~/.cache/minreader/books/{sha256}/{lang}.json if present."""
    path = book_cache_path(sha256_hex, target_language=target_language)
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return Book.from_dict(data, media_dir=book_media_dir(sha256_hex))
    except Exception:
        return None


def _write_book_meta(book: Book) -> None:
    """Write a tiny meta.json sidecar (preserving saved reading position) for instant Library loading."""
    meta_path = book_cache_dir(book.book_id) / "meta.json"
    existing: dict = {}
    if meta_path.exists():
        try:
            existing = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            existing = {}
    payload = {
        "book_id": book.book_id,
        "title": book.title,
        "source_format": book.source_format,
        "total_chapters": len(book.chapters),
        "parsed_chapters": sum(1 for c in book.chapters if c.is_parsed),
        "updated_at": time.time(),
    }
    for key in ("last_chapter_idx", "last_sentence_idx"):
        if key in existing:
            payload[key] = existing[key]
    atomic_write_json(meta_path, payload)


def save_cached_book(book: Book, target_language: str = DEFAULT_LANGUAGE) -> Path:
    """Persist a parsed Book to ~/.cache/minreader/books/{sha256}/{lang}.json (thread-safe atomic write)."""
    with cache_write_lock:
        dest = book_cache_path(book.book_id, target_language=target_language)
        atomic_write_json(dest, book.to_dict(media_dir=book_media_dir(book.book_id)))
        _write_book_meta(book)
        return dest


def load_reading_position(sha256_hex: str) -> tuple[int, int]:
    """Return saved (chapter_idx, sentence_idx) for a cached book, or (0, 0) if unset."""
    if not is_safe_book_id(sha256_hex):
        return 0, 0
    meta_path = book_cache_dir(sha256_hex) / "meta.json"
    if not meta_path.exists():
        return 0, 0
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        return max(0, int(meta.get("last_chapter_idx") or 0)), max(0, int(meta.get("last_sentence_idx") or 0))
    except Exception:
        return 0, 0


def save_reading_position(sha256_hex: str, chapter_idx: int, sentence_idx: int = 0) -> None:
    """Persist the user's current chapter/page and sentence into the book's meta.json."""
    if not is_safe_book_id(sha256_hex):
        return
    meta_path = book_cache_dir(sha256_hex) / "meta.json"
    with cache_write_lock:
        if not meta_path.exists():
            return
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            meta["last_chapter_idx"] = max(0, int(chapter_idx))
            meta["last_sentence_idx"] = max(0, int(sentence_idx))
            meta["updated_at"] = time.time()
            atomic_write_json(meta_path, meta)
        except Exception:
            pass


def load_annotations(sha256_hex: str) -> dict:
    """Load saved bookmarks and highlights for a book from annotations.json."""
    empty = {"bookmarks": [], "highlights": []}
    if not is_safe_book_id(sha256_hex):
        return empty
    path = book_annotations_path(sha256_hex)
    if not path.exists():
        return empty
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return {
            "bookmarks": list(data.get("bookmarks") or []),
            "highlights": list(data.get("highlights") or []),
        }
    except Exception:
        return empty


def save_annotations(sha256_hex: str, data: dict) -> None:
    """Persist a book's bookmarks and highlights atomically."""
    if not is_safe_book_id(sha256_hex):
        return
    with cache_write_lock:
        atomic_write_json(
            book_annotations_path(sha256_hex),
            {
                "bookmarks": list(data.get("bookmarks") or []),
                "highlights": list(data.get("highlights") or []),
            },
        )


def render_pdf_page_image(book_id: str, page_idx: int, dpi: int = 150) -> bytes | None:
    """Render a single page from a cached book's source.pdf to JPEG (reuses PyMuPDF handle + 32-page LRU)."""
    if not is_safe_book_id(book_id) or page_idx < 0:
        return None
    cache_key = (book_id, page_idx, dpi)
    with _preview_cache_lock:
        hit = _preview_cache.get(cache_key)
        if hit is not None:
            _preview_cache.move_to_end(cache_key)
            return hit
    with pdf_doc_lock:
        doc = get_cached_pdf_doc(book_id)
        if doc is None or page_idx >= len(doc):
            return None
        jpg = doc[page_idx].get_pixmap(dpi=dpi, alpha=False).tobytes("jpeg", jpg_quality=90)
    with _preview_cache_lock:
        _preview_cache[cache_key] = jpg
        _preview_cache.move_to_end(cache_key)
        while len(_preview_cache) > _PREVIEW_CACHE_MAX:
            _preview_cache.popitem(last=False)
    return jpg


def list_cached_books() -> list[dict]:
    """Return lightweight metadata for all cached books, sorted by most recently updated."""
    if not CACHE_BOOKS_DIR.exists():
        return []
    entries: list[dict] = []
    for folder in CACHE_BOOKS_DIR.iterdir():
        meta_path = folder / "meta.json"
        if not folder.is_dir() or not meta_path.exists():
            continue
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        hc_path = folder / "hardcover.json"
        if hc_path.exists():
            try:
                hc = json.loads(hc_path.read_text(encoding="utf-8"))
                meta["authors"] = str(hc.get("authors") or "")
                meta["hc_pages"] = hc.get("pages")
                meta["hc_progress_pages"] = hc.get("progress_pages")
                meta["hc_status_id"] = hc.get("status_id")
                meta["cover_url"] = str(hc.get("cover_url") or "")
            except Exception:
                pass
        if (folder / "cover.jpg").exists():
            meta["local_cover"] = True
        entries.append(meta)
    entries.sort(key=lambda m: float(m.get("updated_at") or 0), reverse=True)
    return entries


def delete_cached_book(sha256_hex: str) -> None:
    """Cancel any pending debounced saves and remove a cached book directory completely."""
    if not is_safe_book_id(sha256_hex):
        return
    with _pending_saves_lock:
        for key in [k for k in _pending_saves if k[0] == sha256_hex]:
            _b, _lang, timer = _pending_saves.pop(key)
            timer.cancel()
    close_cached_pdf_doc(sha256_hex)
    with _preview_cache_lock:
        for key in [k for k in _preview_cache if k[0] == sha256_hex]:
            _preview_cache.pop(key, None)
    for key in [k for k in _page_locks if k[0] == sha256_hex]:
        _page_locks.pop(key, None)
    target = book_cache_dir(sha256_hex)
    if target.exists() and target.is_dir():
        shutil.rmtree(target, ignore_errors=True)
        logger.info("Deleted cached book %s", sha256_hex[:12])


def schedule_save_cached_book(
    book: Book,
    target_language: str = DEFAULT_LANGUAGE,
    delay: float = 2.5,
) -> None:
    """Debounce full-book JSON cache writes so rapid parallel page parses batch into one flush."""
    key = (book.book_id, _lang_slug(target_language))

    def _flush() -> None:
        with _pending_saves_lock:
            entry = _pending_saves.pop(key, None)
        if entry is not None:
            b, lang, _t = entry
            try:
                save_cached_book(b, target_language=lang)
            except Exception:
                pass

    with _pending_saves_lock:
        old = _pending_saves.get(key)
        if old is not None:
            old[2].cancel()
        timer = threading.Timer(delay, _flush)
        timer.daemon = True
        _pending_saves[key] = (book, target_language, timer)
        timer.start()


def flush_pending_saves() -> None:
    """Flush any debounced book cache writes synchronously (called on clean shutdown or export)."""
    with _pending_saves_lock:
        items = list(_pending_saves.values())
        _pending_saves.clear()
    for b, lang, timer in items:
        timer.cancel()
        try:
            save_cached_book(b, target_language=lang)
        except Exception:
            pass


atexit.register(flush_pending_saves)
