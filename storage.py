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
import weakref
from collections import OrderedDict
from pathlib import Path

import pymupdf

from config import DEFAULT_LANGUAGE
from models import CACHE_BOOKS_DIR, Book, Chapter, atomic_write_bytes, atomic_write_json
from structured_pages import evict_page_resolver

_page_locks: weakref.WeakValueDictionary[tuple[str, int], asyncio.Lock] = weakref.WeakValueDictionary()
cache_write_lock = threading.Lock()
pdf_doc_lock = threading.Lock()
_pdf_doc_cache: OrderedDict[str, pymupdf.Document] = OrderedDict()
_PDF_DOC_CACHE_MAX = 4
_preview_cache_lock = threading.Lock()
_preview_cache: OrderedDict[tuple[str, int, int], bytes] = OrderedDict()
_PREVIEW_CACHE_MAX = 32
_pending_saves_lock = threading.Lock()
_pending_saves: dict[tuple[str, str], tuple[Book, str, threading.Timer]] = {}
_pending_meta_saves: dict[str, tuple[Book, threading.Timer]] = {}
_delta_counts: dict[tuple[str, str], int] = {}
_DELTA_COMPACT_THRESHOLD = 48

_LANG_SLUG_RE = re.compile(r"[^a-z0-9]+")
logger = logging.getLogger(__name__)


def is_safe_book_id(book_id: str) -> bool:
    """Return True if book_id is a non-empty single path segment safe to join under CACHE_BOOKS_DIR."""
    return (
        bool(book_id)
        and book_id not in (".", "..")
        and "/" not in book_id
        and "\\" not in book_id
        and ".." not in book_id
    )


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
    """Return a cached PyMuPDF Document handle from a 4-slot LRU (caller must hold pdf_doc_lock)."""
    doc = _pdf_doc_cache.get(book_id)
    if doc is not None:
        _pdf_doc_cache.move_to_end(book_id)
        return doc
    src_pdf = book_source_pdf_path(book_id)
    if src_pdf.exists():
        doc = pymupdf.open(str(src_pdf))
    elif pdf_bytes:
        doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    else:
        return None
    _pdf_doc_cache[book_id] = doc
    _pdf_doc_cache.move_to_end(book_id)
    while len(_pdf_doc_cache) > _PDF_DOC_CACHE_MAX:
        _old_id, old_doc = _pdf_doc_cache.popitem(last=False)
        try:
            old_doc.close()
        except Exception:
            pass
    return doc


def close_cached_pdf_doc(book_id: str | None = None) -> None:
    """Close cached PyMuPDF handles (optionally only matching book_id) and evict resolvers."""
    with pdf_doc_lock:
        if book_id is None:
            for doc in _pdf_doc_cache.values():
                try:
                    doc.close()
                except Exception:
                    pass
            _pdf_doc_cache.clear()
        else:
            doc = _pdf_doc_cache.pop(book_id, None)
            if doc is not None:
                try:
                    doc.close()
                except Exception:
                    pass
    evict_page_resolver(book_id)


atexit.register(close_cached_pdf_doc)


def book_cache_dir(sha256_hex: str) -> Path:
    return CACHE_BOOKS_DIR / sha256_hex


def book_media_dir(sha256_hex: str) -> Path:
    return book_cache_dir(sha256_hex) / "media"


def book_cache_path(sha256_hex: str, target_language: str = DEFAULT_LANGUAGE) -> Path:
    return book_cache_dir(sha256_hex) / f"{_lang_slug(target_language)}.json"


def book_pages_dir(sha256_hex: str, target_language: str = DEFAULT_LANGUAGE) -> Path:
    return book_cache_dir(sha256_hex) / "pages" / _lang_slug(target_language)


def book_source_pdf_path(sha256_hex: str) -> Path:
    return book_cache_dir(sha256_hex) / "source.pdf"


def book_cover_path(sha256_hex: str) -> Path:
    return book_cache_dir(sha256_hex) / "cover.jpg"


def book_annotations_path(sha256_hex: str) -> Path:
    return book_cache_dir(sha256_hex) / "annotations.json"


def save_cover_from_pdf_doc(sha256_hex: str, doc: pymupdf.Document) -> None:
    """Save a crisp <= 280px wide JPEG thumbnail from page 0 of an already-open PyMuPDF Document."""
    if not is_safe_book_id(sha256_hex) or len(doc) == 0:
        return
    try:
        page = doc[0]
        scale = min(1.0, 280.0 / max(1.0, page.rect.width))
        jpg = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False).tobytes("jpeg", jpg_quality=82)
        atomic_write_bytes(book_cover_path(sha256_hex), jpg)
    except Exception:
        pass


def save_cover_from_image_bytes(sha256_hex: str, img_bytes: bytes, filetype: str) -> None:
    """Save a crisp <= 280px wide JPEG thumbnail to cover.jpg (ignores errors on corrupt images)."""
    if not img_bytes or not is_safe_book_id(sha256_hex):
        return
    try:
        doc = pymupdf.open(stream=img_bytes, filetype=filetype)
        try:
            save_cover_from_pdf_doc(sha256_hex, doc)
        finally:
            doc.close()
    except Exception:
        pass


def page_media_prefix(book_id: str, page_idx: int) -> str:
    """Canonical media_id prefix for assets belonging to a specific 0-based PDF page."""
    return f"{book_id[:12]}-p{page_idx + 1}-"


def has_pdf_source(book: Book) -> bool:
    """Return True if a PDF book has raw PDF data on disk or in memory for parsing/preview."""
    return bool(book.pdf_bytes) or (bool(book.book_id) and book_source_pdf_path(book.book_id).exists())


def _load_merged_book_dict_unlocked(sha256_hex: str, target_language: str = DEFAULT_LANGUAGE) -> dict | None:
    """Load {lang}.json and fold in all pending per-page delta files (caller MUST hold cache_write_lock)."""
    path = book_cache_path(sha256_hex, target_language=target_language)
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    if not isinstance(data, dict):
        return None
    raw_chapters = data.get("chapters")
    raw_media = data.get("media")
    pages_dir = book_pages_dir(sha256_hex, target_language=target_language)
    if isinstance(raw_chapters, list) and isinstance(raw_media, dict) and pages_dir.is_dir():
        for p_file in pages_dir.iterdir():
            if p_file.suffix != ".json":
                continue
            try:
                p_idx = int(p_file.stem)
                if not (0 <= p_idx < len(raw_chapters)):
                    continue
                delta = json.loads(p_file.read_text(encoding="utf-8"))
                if isinstance(delta.get("chapter"), dict):
                    raw_chapters[p_idx] = delta["chapter"]
                prefix = page_media_prefix(sha256_hex, p_idx)
                for old_mid in [k for k in raw_media if k.startswith(prefix)]:
                    raw_media.pop(old_mid, None)
                for mid, mv in (delta.get("media") or {}).items():
                    raw_media[mid] = mv
            except Exception:
                continue
    return data


def load_cached_book(sha256_hex: str, target_language: str = DEFAULT_LANGUAGE) -> Book | None:
    """Load a previously parsed Book from ~/.cache/minreader/books/{sha256}/{lang}.json + per-page deltas."""
    if not is_safe_book_id(sha256_hex):
        return None
    media_dir = book_media_dir(sha256_hex)
    with cache_write_lock:
        data = _load_merged_book_dict_unlocked(sha256_hex, target_language=target_language)
    if data is None:
        return None
    try:
        return Book.from_dict(data, media_dir=media_dir)
    except Exception:
        return None


def load_cached_book_or_default(
    sha256_hex: str,
    target_language: str = DEFAULT_LANGUAGE,
    *,
    allow_pdf_fallback: bool = False,
) -> Book | None:
    """Load cached book for target_language; for uncached PDF languages, return a clean unparsed skeleton."""
    book = load_cached_book(sha256_hex, target_language)
    if book is not None or _lang_slug(target_language) == _lang_slug(DEFAULT_LANGUAGE):
        return book
    default_book = load_cached_book(sha256_hex, DEFAULT_LANGUAGE)
    if default_book is None:
        return None
    if default_book.source_format != "pdf" or allow_pdf_fallback:
        return default_book
    # Never mix original-language parsed PDF pages into a different target_language session.
    return Book(
        book_id=default_book.book_id,
        title=default_book.title,
        source_format=default_book.source_format,
        chapters=[
            Chapter(
                chapter_id=c.chapter_id,
                title=c.title,
                is_parsed=False,
                group_title=c.group_title,
            )
            for c in default_book.chapters
        ],
        toc=list(default_book.toc),
    )


def _write_book_meta(book: Book, *, parsed_chapters: int | None = None) -> None:
    """Write a tiny meta.json sidecar (preserving saved reading position) for instant Library loading."""
    meta_path = book_cache_dir(book.book_id) / "meta.json"
    existing: dict = {}
    if meta_path.exists():
        try:
            existing = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            existing = {}
    parsed_count = (
        parsed_chapters
        if parsed_chapters is not None
        else sum(1 for c in book.chapters if c.is_parsed)
    )
    payload = {
        "book_id": book.book_id,
        "title": book.title,
        "source_format": book.source_format,
        "total_chapters": len(book.chapters),
        "parsed_chapters": parsed_count,
        "updated_at": time.time(),
    }
    for key in ("last_chapter_idx", "last_sentence_idx"):
        if key in existing:
            payload[key] = existing[key]
    atomic_write_json(meta_path, payload)


def save_cached_book(book: Book, target_language: str = DEFAULT_LANGUAGE) -> Path:
    """Persist a full Book snapshot to {lang}.json and prune superseded per-page delta files."""
    lang_key = (book.book_id, _lang_slug(target_language))
    with cache_write_lock:
        dest = book_cache_path(book.book_id, target_language=target_language)
        atomic_write_json(dest, book.to_dict(media_dir=book_media_dir(book.book_id)))
        pages_dir = book_pages_dir(book.book_id, target_language=target_language)
        if pages_dir.is_dir():
            shutil.rmtree(pages_dir, ignore_errors=True)
        _delta_counts.pop(lang_key, None)
        _write_book_meta(book)
        return dest


def save_cached_chapter(
    book: Book,
    page_idx: int,
    target_language: str = DEFAULT_LANGUAGE,
) -> Path:
    """Persist a single parsed page as a tiny O(1) delta file (~15 KB), safely merging on compaction."""
    media_dir = book_media_dir(book.book_id)
    base_path = book_cache_path(book.book_id, target_language=target_language)
    pages_dir = book_pages_dir(book.book_id, target_language=target_language)
    prefix = page_media_prefix(book.book_id, page_idx)
    ch = book.chapters[page_idx]
    dest = pages_dir / f"{page_idx}.json"
    lang_key = (book.book_id, _lang_slug(target_language))
    should_compact = False

    with cache_write_lock:
        if not base_path.exists():
            skeleton = Book(
                book_id=book.book_id,
                title=book.title,
                source_format=book.source_format,
                chapters=[
                    Chapter(
                        chapter_id=c.chapter_id,
                        title=c.title,
                        is_parsed=False,
                        group_title=c.group_title,
                    )
                    for c in book.chapters
                ],
                toc=list(book.toc),
            )
            atomic_write_json(base_path, skeleton.to_dict(media_dir=media_dir))
            _delta_counts[lang_key] = 0
        page_media = {
            mid: item.to_dict(media_dir=media_dir)
            for mid, item in book.media.items()
            if mid.startswith(prefix)
        }
        existed = dest.exists()
        atomic_write_json(dest, {"chapter": ch.to_dict(), "media": page_media})
        if lang_key not in _delta_counts:
            try:
                _delta_counts[lang_key] = sum(1 for p in pages_dir.iterdir() if p.suffix == ".json")
            except OSError:
                _delta_counts[lang_key] = 1
        elif not existed:
            _delta_counts[lang_key] += 1
        should_compact = _delta_counts[lang_key] >= _DELTA_COMPACT_THRESHOLD
        if should_compact:
            # Merge the on-disk snapshot + ALL pending delta files (including from other tabs/sessions)
            # so concurrent tabs never discard each other's parsed pages.
            merged = _load_merged_book_dict_unlocked(book.book_id, target_language=target_language)
            if merged is None:
                merged = book.to_dict(media_dir=media_dir)
            atomic_write_json(base_path, merged)
            shutil.rmtree(pages_dir, ignore_errors=True)
            _delta_counts[lang_key] = 0
            raw_chs = merged.get("chapters") if isinstance(merged, dict) else None
            merged_parsed = (
                sum(1 for c in raw_chs if isinstance(c, dict) and c.get("is_parsed", True))
                if isinstance(raw_chs, list)
                else None
            )
            _write_book_meta(book, parsed_chapters=merged_parsed)

    if not should_compact:
        schedule_meta_update(book)
    return dest


def schedule_meta_update(book: Book, delay: float = 1.5) -> None:
    """Debounce tiny meta.json progress updates while pages parse in parallel."""
    key = book.book_id
    timer_holder: list[threading.Timer] = []

    def _flush() -> None:
        with _pending_saves_lock:
            entry = _pending_meta_saves.get(key)
            if entry is None or (timer_holder and entry[1] is not timer_holder[0]):
                return
            _pending_meta_saves.pop(key, None)
        b = entry[0]
        try:
            with cache_write_lock:
                if book_cache_dir(b.book_id).is_dir():
                    _write_book_meta(b)
        except Exception:
            pass

    with _pending_saves_lock:
        old = _pending_meta_saves.get(key)
        if old is not None:
            old[1].cancel()
        timer = threading.Timer(delay, _flush)
        timer.daemon = True
        timer_holder.append(timer)
        _pending_meta_saves[key] = (book, timer)
        timer.start()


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
        meta_entry = _pending_meta_saves.pop(sha256_hex, None)
        if meta_entry is not None:
            meta_entry[1].cancel()
    close_cached_pdf_doc(sha256_hex)
    with _preview_cache_lock:
        for key in [k for k in _preview_cache if k[0] == sha256_hex]:
            _preview_cache.pop(key, None)
    for key in [k for k in _page_locks if k[0] == sha256_hex]:
        _page_locks.pop(key, None)
    with cache_write_lock:
        for key in [k for k in _delta_counts if k[0] == sha256_hex]:
            _delta_counts.pop(key, None)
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
    timer_holder: list[threading.Timer] = []

    def _flush() -> None:
        with _pending_saves_lock:
            entry = _pending_saves.get(key)
            if entry is None or (timer_holder and entry[2] is not timer_holder[0]):
                return
            _pending_saves.pop(key, None)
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
        timer_holder.append(timer)
        _pending_saves[key] = (book, target_language, timer)
        timer.start()


def flush_pending_saves() -> None:
    """Flush any debounced book/meta cache writes synchronously (called on clean shutdown or export)."""
    with _pending_saves_lock:
        items = list(_pending_saves.values())
        _pending_saves.clear()
        meta_items = list(_pending_meta_saves.values())
        _pending_meta_saves.clear()
    for b, lang, timer in items:
        timer.cancel()
        try:
            save_cached_book(b, target_language=lang)
        except Exception:
            pass
    for b, timer in meta_items:
        timer.cancel()
        try:
            with cache_write_lock:
                _write_book_meta(b)
        except Exception:
            pass


atexit.register(flush_pending_saves)
