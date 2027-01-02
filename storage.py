"""Disk cache, SHA-256 book storage, annotations, covers, and PDF handle/preview LRU caches."""

from __future__ import annotations

import asyncio
import atexit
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
from models import (
    _PAGE_MEDIA_RE,
    CACHE_BOOKS_DIR,
    Book,
    atomic_write_bytes,
    atomic_write_json,
    is_safe_book_id,
    read_json_dict,
)
from structured_pages import evict_page_resolver

_page_locks: weakref.WeakValueDictionary[tuple[str, int], asyncio.Lock] = weakref.WeakValueDictionary()
_book_write_locks: weakref.WeakValueDictionary[str, threading.Lock] = weakref.WeakValueDictionary()
cache_write_lock = threading.Lock()
_state_lock = threading.Lock()
pdf_doc_lock = threading.Lock()
_pdf_doc_cache: OrderedDict[str, pymupdf.Document] = OrderedDict()
_PDF_DOC_CACHE_MAX = 4
_preview_cache_lock = threading.Lock()
_preview_cache: OrderedDict[tuple[str, int, int], bytes] = OrderedDict()
_PREVIEW_CACHE_MAX = 32
_meta_debouncer_cond = threading.Condition()
_pending_meta_saves: dict[tuple[str, str], tuple[Book, str, int, float]] = {}  # (book_id, lang_slug) -> (book, lang, gen, deadline)
_pending_compactions: dict[tuple[str, str], tuple[Book, str, int]] = {}  # (book_id, lang_slug) -> (book, lang, gen)
_pending_positions: dict[str, tuple[int, int, float]] = {}  # book_id -> (chapter_idx, sentence_idx, deadline)
_meta_debouncer_thread: threading.Thread | None = None
_meta_inflight = 0
_STATE_CACHE_MAX = 64
_delta_counts: OrderedDict[tuple[str, str], int] = OrderedDict()
_parsed_page_sets: OrderedDict[tuple[str, str], set[int]] = OrderedDict()
_gen_lock = threading.Lock()
_book_generations: dict[str, int] = {}
_DELTA_COMPACT_THRESHOLD = 48


def _state_cache_put(cache: OrderedDict, key: tuple[str, str], value) -> None:
    cache[key] = value
    cache.move_to_end(key)
    while len(cache) > _STATE_CACHE_MAX:
        cache.popitem(last=False)

_LANG_SLUG_RE = re.compile(r"[^a-z0-9]+")
logger = logging.getLogger(__name__)


def _lang_slug(target_language: str) -> str:
    slug = _LANG_SLUG_RE.sub("_", (target_language or DEFAULT_LANGUAGE).strip().lower()).strip("_")
    return slug or "original"


def _compact_threshold(total_chapters: int) -> int:
    """Scale compaction threshold with book size so large books don't rewrite full snapshots every 48 pages."""
    return max(_DELTA_COMPACT_THRESHOLD, min(256, total_chapters // 4))


def get_book_write_lock(book_id: str) -> threading.Lock:
    """Return a per-book threading Lock so concurrent writes to different books do not serialize."""
    with _gen_lock:
        lock = _book_write_locks.get(book_id)
        if lock is None:
            lock = threading.Lock()
            _book_write_locks[book_id] = lock
        return lock


def get_book_generation(book_id: str) -> int:
    """Return the current deletion-generation token for book_id without acquiring cache_write_lock."""
    with _gen_lock:
        return _book_generations.get(book_id, 0)


def get_page_media_snapshot(book: Book, page_idx: int) -> list[tuple[str, object]]:
    """Thread-safe O(page_media) snapshot of media items for page_idx (intended for asyncio.to_thread)."""
    with cache_write_lock:
        return book.get_page_media(page_idx)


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


def book_profile_path(sha256_hex: str) -> Path:
    return book_cache_dir(sha256_hex) / "profile.json"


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


def has_pdf_source(book: Book) -> bool:
    """Return True if a PDF book has raw PDF data on disk or in memory for parsing/preview."""
    return bool(book.pdf_bytes) or (bool(book.book_id) and book_source_pdf_path(book.book_id).exists())


def _load_merged_book_dict_unlocked(sha256_hex: str, target_language: str = DEFAULT_LANGUAGE) -> dict | None:
    """Load {lang}.json and fold in all pending per-page delta files in one pass (caller holds cache_write_lock)."""
    data = read_json_dict(book_cache_path(sha256_hex, target_language=target_language))
    if data is None:
        return None
    raw_chapters = data.get("chapters")
    raw_media = data.get("media")
    pages_dir = book_pages_dir(sha256_hex, target_language=target_language)
    if isinstance(raw_chapters, list) and isinstance(raw_media, dict) and pages_dir.is_dir():
        stale_pages: set[int] = set()
        added_media: dict[str, dict] = {}
        for p_file in pages_dir.iterdir():
            if p_file.suffix != ".json":
                continue
            try:
                p_idx = int(p_file.stem)
            except ValueError:
                continue
            if not (0 <= p_idx < len(raw_chapters)):
                continue
            delta = read_json_dict(p_file)
            if delta is None:
                continue
            if isinstance(delta.get("chapter"), dict):
                raw_chapters[p_idx] = delta["chapter"]
            stale_pages.add(p_idx)
            for mid, mv in (delta.get("media") or {}).items():
                added_media[mid] = mv
        if stale_pages:
            prefix_head = f"{sha256_hex[:12]}-p" if sha256_hex else ""
            stale_mids: list[str] = []
            for old_mid in raw_media:
                if prefix_head and not old_mid.startswith(prefix_head):
                    continue
                m = _PAGE_MEDIA_RE.search(old_mid)
                if m and (int(m.group(1)) - 1) in stale_pages:
                    stale_mids.append(old_mid)
            for old_mid in stale_mids:
                raw_media.pop(old_mid, None)
        if added_media:
            raw_media.update(added_media)
    return data


def load_cached_book(sha256_hex: str, target_language: str = DEFAULT_LANGUAGE) -> Book | None:
    """Load a previously parsed Book from ~/.cache/minreader/books/{sha256}/{lang}.json + per-page deltas."""
    if not is_safe_book_id(sha256_hex):
        return None
    media_dir = book_media_dir(sha256_hex)
    with get_book_write_lock(sha256_hex):
        data = _load_merged_book_dict_unlocked(sha256_hex, target_language=target_language)
        if data is not None and isinstance(data.get("chapters"), list):
            lang_key = (sha256_hex, _lang_slug(target_language))
            pset = {i for i, c in enumerate(data["chapters"]) if isinstance(c, dict) and c.get("is_parsed", True)}
            with _state_lock:
                _state_cache_put(_parsed_page_sets, lang_key, pset)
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
    if book is not None:
        return book
    default_book = (
        None
        if _lang_slug(target_language) == _lang_slug(DEFAULT_LANGUAGE)
        else load_cached_book(sha256_hex, DEFAULT_LANGUAGE)
    )
    if default_book is None:
        # Recover older translation-only caches where original.json was not written yet.
        cache_dir = book_cache_dir(sha256_hex)
        if cache_dir.is_dir():
            for cand in sorted(cache_dir.glob("*.json")):
                if cand.name in ("meta.json", "profile.json", "annotations.json", "hardcover.json"):
                    continue
                alt = load_cached_book(sha256_hex, cand.stem)
                if alt is not None:
                    default_book = alt
                    break
    if default_book is None:
        return None
    if default_book.source_format != "pdf" or allow_pdf_fallback:
        return default_book
    # Never mix parsed PDF pages from another language into a different target_language session.
    return default_book.unparsed_skeleton()


def _ensure_parsed_page_set_unlocked(
    book: Book,
    target_language: str = DEFAULT_LANGUAGE,
) -> set[int]:
    """Return the merged set of parsed 0-based page indices for (book_id, lang), initializing from disk once."""
    lang_key = (book.book_id, _lang_slug(target_language))
    pset = _parsed_page_sets.get(lang_key)
    if pset is not None:
        _parsed_page_sets.move_to_end(lang_key)
        return pset
    pset = {i for i, c in enumerate(book.chapters) if c.is_parsed}
    merged = _load_merged_book_dict_unlocked(book.book_id, target_language=target_language)
    if isinstance(merged, dict) and isinstance(merged.get("chapters"), list):
        for i, c in enumerate(merged["chapters"]):
            if isinstance(c, dict) and c.get("is_parsed", True):
                pset.add(i)
    _state_cache_put(_parsed_page_sets, lang_key, pset)
    return pset


def _write_book_meta(
    book: Book,
    *,
    parsed_chapters: int | None = None,
    target_language: str = DEFAULT_LANGUAGE,
) -> None:
    """Write a tiny meta.json sidecar (preserving reading position and per-language progress) for Library loading."""
    meta_path = book_cache_dir(book.book_id) / "meta.json"
    existing = read_json_dict(meta_path) or {}
    slug = _lang_slug(target_language)
    if parsed_chapters is not None:
        parsed_count = parsed_chapters
    else:
        lang_key = (book.book_id, slug)
        pset = _parsed_page_sets.get(lang_key)
        parsed_count = len(pset) if pset is not None else sum(1 for c in book.chapters if c.is_parsed)
    raw_by_lang = existing.get("parsed_by_lang")
    parsed_by_lang: dict[str, int] = (
        {str(k): int(v) for k, v in raw_by_lang.items()}
        if isinstance(raw_by_lang, dict)
        else {}
    )
    parsed_by_lang[slug] = int(parsed_count)
    orig_slug = _lang_slug(DEFAULT_LANGUAGE)
    default_parsed = parsed_by_lang.get(orig_slug, 0)
    payload = {
        "book_id": book.book_id,
        "title": book.title,
        "source_format": book.source_format,
        "total_chapters": len(book.chapters),
        "parsed_chapters": default_parsed,
        "parsed_by_lang": parsed_by_lang,
        "updated_at": time.time(),
    }
    for key in ("last_chapter_idx", "last_sentence_idx"):
        if key in existing:
            payload[key] = existing[key]
    atomic_write_json(meta_path, payload)


def _compact_and_save_merged_unlocked(
    book: Book,
    target_language: str = DEFAULT_LANGUAGE,
    *,
    expected_generation: int | None = None,
    update_toc: bool = False,
    require_deltas: bool = False,
) -> bool:
    """Merge pending delta files into {lang}.json, optionally refresh TOC/group_titles, and update meta.json (caller holds cache_write_lock)."""
    if expected_generation is not None and _book_generations.get(book.book_id, 0) != expected_generation:
        return False
    if not book_cache_dir(book.book_id).is_dir():
        return False
    lang_key = (book.book_id, _lang_slug(target_language))
    pages_dir = book_pages_dir(book.book_id, target_language=target_language)
    if require_deltas and not pages_dir.is_dir():
        _state_cache_put(_delta_counts, lang_key, 0)
        return False
    media_dir = book_media_dir(book.book_id)
    base_path = book_cache_path(book.book_id, target_language=target_language)
    merged = _load_merged_book_dict_unlocked(book.book_id, target_language=target_language)
    if merged is None:
        merged = book.to_dict(media_dir=media_dir)
    if update_toc:
        merged["toc"] = [list(item) for item in book.toc]
    raw_chs = merged.get("chapters") if isinstance(merged, dict) else None
    if isinstance(raw_chs, list):
        if update_toc:
            for idx, ch in enumerate(book.chapters):
                if idx < len(raw_chs) and isinstance(raw_chs[idx], dict):
                    raw_chs[idx]["group_title"] = ch.group_title
        pset = {i for i, c in enumerate(raw_chs) if isinstance(c, dict) and c.get("is_parsed", True)}
        _state_cache_put(_parsed_page_sets, lang_key, pset)
        merged_parsed: int | None = len(pset)
    else:
        merged_parsed = None
    atomic_write_json(base_path, merged)
    if pages_dir.is_dir():
        shutil.rmtree(pages_dir, ignore_errors=True)
    _state_cache_put(_delta_counts, lang_key, 0)
    _write_book_meta(book, parsed_chapters=merged_parsed, target_language=target_language)
    return True


def _compact_book_deltas_unlocked(
    book: Book,
    target_language: str = DEFAULT_LANGUAGE,
    *,
    expected_generation: int | None = None,
) -> None:
    """Merge pending delta files into {lang}.json and update meta.json (caller holds cache_write_lock)."""
    _compact_and_save_merged_unlocked(
        book,
        target_language=target_language,
        expected_generation=expected_generation,
        update_toc=False,
        require_deltas=True,
    )


def save_cached_book(book: Book, target_language: str = DEFAULT_LANGUAGE) -> Path:
    """Persist a full Book snapshot to {lang}.json and prune superseded per-page delta files."""
    lang_key = (book.book_id, _lang_slug(target_language))
    with get_book_write_lock(book.book_id):
        dest = book_cache_path(book.book_id, target_language=target_language)
        atomic_write_json(dest, book.to_dict(media_dir=book_media_dir(book.book_id)))
        pages_dir = book_pages_dir(book.book_id, target_language=target_language)
        if pages_dir.is_dir():
            shutil.rmtree(pages_dir, ignore_errors=True)
        with _state_lock:
            _delta_counts.pop(lang_key, None)
            _state_cache_put(_parsed_page_sets, lang_key, {i for i, c in enumerate(book.chapters) if c.is_parsed})
        _write_book_meta(book, target_language=target_language)
        return dest


def save_cached_book_toc(
    book: Book,
    target_language: str = DEFAULT_LANGUAGE,
    *,
    expected_generation: int | None = None,
) -> bool:
    """Update a cached book's TOC and chapter group_titles without losing concurrent page deltas or recreating deleted books."""
    with get_book_write_lock(book.book_id):
        return _compact_and_save_merged_unlocked(
            book,
            target_language=target_language,
            expected_generation=expected_generation,
            update_toc=True,
            require_deltas=False,
        )


def save_cached_chapter(
    book: Book,
    page_idx: int,
    target_language: str = DEFAULT_LANGUAGE,
    *,
    expected_generation: int | None = None,
    chapter=None,
) -> Path | None:
    """Persist a single parsed page as a tiny O(1) delta file (~15 KB), compacting adaptively in the background."""
    media_dir = book_media_dir(book.book_id)
    base_path = book_cache_path(book.book_id, target_language=target_language)
    pages_dir = book_pages_dir(book.book_id, target_language=target_language)
    ch = book.chapters[page_idx] if chapter is None else chapter
    dest = pages_dir / f"{page_idx}.json"
    lang_key = (book.book_id, _lang_slug(target_language))
    should_compact = False

    with get_book_write_lock(book.book_id):
        current_gen = _book_generations.get(book.book_id, 0)
        if expected_generation is not None and current_gen != expected_generation:
            return None
        if not base_path.exists():
            atomic_write_json(base_path, book.unparsed_skeleton().to_dict(media_dir=media_dir))
            with _state_lock:
                _state_cache_put(_delta_counts, lang_key, 0)
        page_media = {
            mid: item.to_dict(media_dir=media_dir)
            for mid, item in book.get_page_media(page_idx)
        }
        existed = dest.exists()
        atomic_write_json(dest, {"chapter": ch.to_dict(), "media": page_media})
        # Do any cold disk reads/directory scans under the per-book lock, NOT under the global _state_lock.
        with _state_lock:
            pset = _parsed_page_sets.get(lang_key)
            if pset is not None:
                _parsed_page_sets.move_to_end(lang_key)
            need_delta_scan = lang_key not in _delta_counts
        if pset is None:
            new_pset = {i for i, c in enumerate(book.chapters) if c.is_parsed}
            merged = _load_merged_book_dict_unlocked(book.book_id, target_language=target_language)
            if isinstance(merged, dict) and isinstance(merged.get("chapters"), list):
                for i, c in enumerate(merged["chapters"]):
                    if isinstance(c, dict) and c.get("is_parsed", True):
                        new_pset.add(i)
            pset = new_pset
        scanned_deltas: int | None = None
        if need_delta_scan:
            try:
                scanned_deltas = sum(1 for p in pages_dir.iterdir() if p.suffix == ".json")
            except OSError:
                scanned_deltas = 1
        # Update parsed-page tracking and delta counts ONLY after the disk write succeeds.
        with _state_lock:
            if lang_key not in _parsed_page_sets:
                _state_cache_put(_parsed_page_sets, lang_key, pset)
            else:
                pset = _parsed_page_sets[lang_key]
                _parsed_page_sets.move_to_end(lang_key)
            if ch.is_parsed:
                pset.add(page_idx)
            else:
                pset.discard(page_idx)
            if lang_key not in _delta_counts:
                _state_cache_put(_delta_counts, lang_key, scanned_deltas if scanned_deltas is not None else 1)
            elif not existed:
                _state_cache_put(_delta_counts, lang_key, _delta_counts[lang_key] + 1)
            else:
                _delta_counts.move_to_end(lang_key)
            should_compact = _delta_counts[lang_key] >= _compact_threshold(len(book.chapters))
        gen_for_bg = current_gen

    if should_compact:
        _schedule_background_compaction(book, target_language, gen_for_bg)
    else:
        schedule_meta_update(book, target_language=target_language, expected_generation=gen_for_bg)
    return dest


def _ensure_debouncer_thread_locked() -> None:
    """Start the shared background writer/compactor thread if not running (caller holds _meta_debouncer_cond)."""
    global _meta_debouncer_thread
    if _meta_debouncer_thread is None or not _meta_debouncer_thread.is_alive():
        _meta_debouncer_thread = threading.Thread(
            target=_meta_debouncer_loop, name="minreader-meta-writer", daemon=True
        )
        _meta_debouncer_thread.start()


def _schedule_background_compaction(book: Book, target_language: str, gen: int) -> None:
    """Queue a full-book delta compaction on the shared background worker thread."""
    lang_slug = _lang_slug(target_language)
    with _meta_debouncer_cond:
        _pending_compactions[(book.book_id, lang_slug)] = (book, target_language, gen)
        _pending_meta_saves.pop((book.book_id, lang_slug), None)
        _ensure_debouncer_thread_locked()
        _meta_debouncer_cond.notify()


def _execute_pending_flushes(
    compactions: list[tuple[Book, str, int]],
    metas: list[tuple[Book, str, int]],
    positions: list[tuple[str, int, int]] = (),  # type: ignore[assignment]
) -> None:
    """Run pending delta compactions, meta.json updates, and reading-position writes under per-book locks."""
    for b, lang, gen in compactions:
        try:
            with get_book_write_lock(b.book_id):
                _compact_book_deltas_unlocked(b, target_language=lang, expected_generation=gen)
        except Exception as exc:
            logger.warning("Background delta compaction failed for %s (%s): %s", b.book_id[:12], lang, exc)
    for b, lang, gen in metas:
        try:
            with get_book_write_lock(b.book_id):
                if get_book_generation(b.book_id) == gen and book_cache_dir(b.book_id).is_dir():
                    _write_book_meta(b, target_language=lang)
        except Exception as exc:
            logger.warning("Background meta.json update failed for %s (%s): %s", b.book_id[:12], lang, exc)
    for bid, ch_idx, sent_idx in positions:
        try:
            save_reading_position(bid, ch_idx, sent_idx)
        except Exception as exc:
            logger.warning("Background reading position save failed for %s: %s", bid[:12], exc)


def _meta_debouncer_loop() -> None:
    """Single shared daemon thread flushing debounced meta.json updates, position writes, and delta compactions."""
    global _meta_inflight
    while True:
        due_compactions: list[tuple[Book, str, int]] = []
        due_meta: list[tuple[Book, str, int]] = []
        due_positions: list[tuple[str, int, int]] = []
        with _meta_debouncer_cond:
            while not _pending_meta_saves and not _pending_compactions and not _pending_positions:
                _meta_debouncer_cond.wait()
            if _pending_compactions:
                due_compactions.extend(_pending_compactions.values())
                _pending_compactions.clear()
            else:
                now = time.monotonic()
                deadlines = [dl for _b, _lang, _gen, dl in _pending_meta_saves.values()]
                deadlines.extend(dl for _c, _s, dl in _pending_positions.values())
                wait_sec = min(deadlines) - now
                if wait_sec > 0.0:
                    _meta_debouncer_cond.wait(timeout=wait_sec)
                    continue
                for key in [k for k, (_b, _lang, _gen, dl) in _pending_meta_saves.items() if dl <= now]:
                    b, lang, gen, _dl = _pending_meta_saves.pop(key)
                    due_meta.append((b, lang, gen))
                for bid in [k for k, (_c, _s, dl) in _pending_positions.items() if dl <= now]:
                    ch_idx, sent_idx, _dl = _pending_positions.pop(bid)
                    due_positions.append((bid, ch_idx, sent_idx))
            _meta_inflight += 1
        try:
            _execute_pending_flushes(due_compactions, due_meta, due_positions)
        finally:
            with _meta_debouncer_cond:
                _meta_inflight -= 1
                _meta_debouncer_cond.notify_all()


def schedule_reading_position(
    sha256_hex: str,
    chapter_idx: int,
    sentence_idx: int = 0,
    delay: float = 1.0,
) -> None:
    """Coalesce rapid reading-position updates into the shared background writer thread."""
    if not is_safe_book_id(sha256_hex):
        return
    deadline = time.monotonic() + max(0.0, float(delay))
    with _meta_debouncer_cond:
        _pending_positions[sha256_hex] = (max(0, int(chapter_idx)), max(0, int(sentence_idx)), deadline)
        _ensure_debouncer_thread_locked()
        _meta_debouncer_cond.notify()


def schedule_meta_update(
    book: Book,
    delay: float = 1.5,
    *,
    target_language: str = DEFAULT_LANGUAGE,
    expected_generation: int | None = None,
) -> None:
    """Debounce tiny meta.json progress updates via one shared background writer thread."""
    gen = get_book_generation(book.book_id) if expected_generation is None else expected_generation
    deadline = time.monotonic() + max(0.0, float(delay))
    meta_key = (book.book_id, _lang_slug(target_language))
    with _meta_debouncer_cond:
        _pending_meta_saves[meta_key] = (book, target_language, gen, deadline)
        _ensure_debouncer_thread_locked()
        _meta_debouncer_cond.notify()


def load_reading_position(sha256_hex: str) -> tuple[int, int]:
    """Return saved (chapter_idx, sentence_idx) for a cached book, or (0, 0) if unset."""
    if not is_safe_book_id(sha256_hex):
        return 0, 0
    meta = read_json_dict(book_cache_dir(sha256_hex) / "meta.json")
    if meta is None:
        return 0, 0
    try:
        return max(0, int(meta.get("last_chapter_idx") or 0)), max(0, int(meta.get("last_sentence_idx") or 0))
    except Exception:
        return 0, 0


def save_reading_position(sha256_hex: str, chapter_idx: int, sentence_idx: int = 0) -> None:
    """Persist the user's current chapter/page and sentence into the book's meta.json."""
    if not is_safe_book_id(sha256_hex):
        return
    meta_path = book_cache_dir(sha256_hex) / "meta.json"
    with _meta_debouncer_cond:
        _pending_positions.pop(sha256_hex, None)
    with get_book_write_lock(sha256_hex):
        meta = read_json_dict(meta_path)
        if meta is None:
            return
        try:
            meta["last_chapter_idx"] = max(0, int(chapter_idx))
            meta["last_sentence_idx"] = max(0, int(sentence_idx))
            meta["updated_at"] = time.time()
            atomic_write_json(meta_path, meta)
        except Exception as exc:
            logger.warning("Could not save reading position for %s: %s", sha256_hex[:12], exc)


def load_annotations(sha256_hex: str) -> dict:
    """Load saved bookmarks and highlights for a book from annotations.json."""
    empty = {"bookmarks": [], "highlights": []}
    if not is_safe_book_id(sha256_hex):
        return empty
    data = read_json_dict(book_annotations_path(sha256_hex))
    if data is None:
        return empty
    return {
        "bookmarks": list(data.get("bookmarks") or []),
        "highlights": list(data.get("highlights") or []),
    }


def _bm_key(b: dict) -> int:
    return int(b.get("chapter_idx", -1))


def _hl_key(h: dict) -> str:
    hid = str(h.get("id") or "").strip()
    if hid:
        return hid
    return f"{h.get('chapter_idx', -1)}:{h.get('start_wid', -1)}:{h.get('end_wid', -1)}"


def diff_annotations(
    prev: dict | None,
    cur: dict,
) -> tuple[dict[int, dict], set[int], dict[str, dict], set[str]]:
    """Compute (upsert_bms, delete_bms, upsert_hls, delete_hls) between two annotation snapshots."""
    base = prev or {}
    base_bm_map = {_bm_key(b): dict(b) for b in (base.get("bookmarks") or ())}
    cur_bm_map = {_bm_key(b): dict(b) for b in (cur.get("bookmarks") or ())}
    up_bms = {k: v for k, v in cur_bm_map.items() if k not in base_bm_map or base_bm_map[k] != v}
    del_bms = set(base_bm_map.keys()) - set(cur_bm_map.keys())

    base_hl_map = {_hl_key(h): dict(h) for h in (base.get("highlights") or ())}
    cur_hl_map = {_hl_key(h): dict(h) for h in (cur.get("highlights") or ())}
    up_hls = {k: v for k, v in cur_hl_map.items() if k not in base_hl_map or base_hl_map[k] != v}
    del_hls = set(base_hl_map.keys()) - set(cur_hl_map.keys())
    return up_bms, del_bms, up_hls, del_hls


def apply_annotation_deltas(
    sha256_hex: str,
    *,
    upsert_bookmarks: dict[int, dict] | None = None,
    delete_bookmarks: set[int] | None = None,
    upsert_highlights: dict[str, dict] | None = None,
    delete_highlights: set[str] | None = None,
    expected_generation: int | None = None,
) -> dict:
    """Apply explicit local bookmark/highlight upserts and deletes onto disk atomically under cache_write_lock."""
    if not is_safe_book_id(sha256_hex):
        return {"bookmarks": [], "highlights": []}
    with cache_write_lock:
        path = book_annotations_path(sha256_hex)
        disk = read_json_dict(path) or {"bookmarks": [], "highlights": []}
        if expected_generation is not None and _book_generations.get(sha256_hex, 0) != expected_generation:
            return {
                "bookmarks": [dict(b) for b in (disk.get("bookmarks") or [])],
                "highlights": [dict(h) for h in (disk.get("highlights") or [])],
            }
        del_bms = delete_bookmarks or set()
        bm_map = {_bm_key(b): dict(b) for b in (disk.get("bookmarks") or []) if _bm_key(b) not in del_bms}
        for k, v in (upsert_bookmarks or {}).items():
            bm_map[k] = dict(v)

        del_hls = delete_highlights or set()
        hl_map = {_hl_key(h): dict(h) for h in (disk.get("highlights") or []) if _hl_key(h) not in del_hls}
        for k, v in (upsert_highlights or {}).items():
            hl_map[k] = dict(v)

        payload = {"bookmarks": list(bm_map.values()), "highlights": list(hl_map.values())}
        atomic_write_json(path, payload)
        return payload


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


def list_cached_books(target_language: str | None = None) -> list[dict]:
    """Return lightweight metadata for all cached books, sorted by most recently updated."""
    if not CACHE_BOOKS_DIR.exists():
        return []
    lang_slug = _lang_slug(target_language) if target_language else None
    entries: list[dict] = []
    for folder in CACHE_BOOKS_DIR.iterdir():
        if not folder.is_dir():
            continue
        meta = read_json_dict(folder / "meta.json")
        if meta is None:
            continue
        by_lang = meta.get("parsed_by_lang")
        if lang_slug is not None and meta.get("source_format") == "pdf":
            meta["parsed_chapters"] = int(by_lang.get(lang_slug, 0)) if isinstance(by_lang, dict) else 0
        hc = read_json_dict(folder / "hardcover.json")
        if hc is not None:
            meta["authors"] = str(hc.get("authors") or "")
            meta["hc_pages"] = hc.get("pages")
            meta["hc_progress_pages"] = hc.get("progress_pages")
            meta["hc_status_id"] = hc.get("status_id")
            meta["cover_url"] = str(hc.get("cover_url") or "")
        if (folder / "cover.jpg").exists():
            meta["local_cover"] = True
        entries.append(meta)
    entries.sort(key=lambda m: float(m.get("updated_at") or 0), reverse=True)
    return entries


def delete_cached_book(sha256_hex: str) -> None:
    """Cancel any pending debounced saves, invalidate caches/generations, and remove a cached book directory."""
    if not is_safe_book_id(sha256_hex):
        return
    with _meta_debouncer_cond:
        for key in [k for k in _pending_meta_saves if k[0] == sha256_hex]:
            _pending_meta_saves.pop(key, None)
        for key in [k for k in _pending_compactions if k[0] == sha256_hex]:
            _pending_compactions.pop(key, None)
        _pending_positions.pop(sha256_hex, None)
    close_cached_pdf_doc(sha256_hex)
    try:
        from pdf_profile import invalidate_book_profile

        invalidate_book_profile(sha256_hex)
    except Exception:
        pass
    with _preview_cache_lock:
        for key in [k for k in _preview_cache if k[0] == sha256_hex]:
            _preview_cache.pop(key, None)
    for key in [k for k in _page_locks if k[0] == sha256_hex]:
        _page_locks.pop(key, None)
    with get_book_write_lock(sha256_hex):
        with _gen_lock:
            _book_generations[sha256_hex] = _book_generations.get(sha256_hex, 0) + 1
        with _state_lock:
            for key in [k for k in _delta_counts if k[0] == sha256_hex]:
                _delta_counts.pop(key, None)
            for key in [k for k in _parsed_page_sets if k[0] == sha256_hex]:
                _parsed_page_sets.pop(key, None)
        target = book_cache_dir(sha256_hex)
        if target.exists() and target.is_dir():
            shutil.rmtree(target, ignore_errors=True)
            logger.info("Deleted cached book %s", sha256_hex[:12])


def flush_pending_saves(book_id: str | None = None) -> None:
    """Flush debounced meta.json writes, position writes, and compactions (optionally scoped to one book_id)."""
    with _meta_debouncer_cond:
        if book_id is None:
            compactions = list(_pending_compactions.values())
            _pending_compactions.clear()
            metas = [(b, lang, gen) for b, lang, gen, _dl in _pending_meta_saves.values()]
            _pending_meta_saves.clear()
            positions = [(bid, ch_idx, sent_idx) for bid, (ch_idx, sent_idx, _dl) in _pending_positions.items()]
            _pending_positions.clear()
        else:
            comp_keys = [k for k in _pending_compactions if k[0] == book_id]
            compactions = [_pending_compactions.pop(k) for k in comp_keys]
            meta_keys = [k for k in _pending_meta_saves if k[0] == book_id]
            metas = [(_b, _lang, _gen) for k in meta_keys for _b, _lang, _gen, _dl in (_pending_meta_saves.pop(k),)]
            pos = _pending_positions.pop(book_id, None)
            positions = [(book_id, pos[0], pos[1])] if pos is not None else []
    _execute_pending_flushes(compactions, metas, positions)
    if book_id is None:
        with _meta_debouncer_cond:
            while _meta_inflight > 0:
                _meta_debouncer_cond.wait(timeout=1.0)


atexit.register(flush_pending_saves)
