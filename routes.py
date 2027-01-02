"""Shared runtime singletons, static asset registration, FastAPI /api/* routes, and shutdown hook."""

from __future__ import annotations

import asyncio
import html
import logging
from collections import OrderedDict
from pathlib import Path
from urllib.parse import quote

from fastapi import HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from nicegui import app

from config import DEFAULT_LANGUAGE, PDF_PREVIEW_DPI, chapter_divider_label, flush_settings_save, safe_filename_slug
from exporter import export_book_epub, export_book_markdown
from hardcover import close_hc_client_async
from llm import close_http_client_async
from models import Book, Chapter, MediaItem
from storage import (
    book_cover_path,
    close_cached_pdf_doc,
    flush_pending_saves,
    is_safe_book_id,
    load_cached_book_or_default,
    render_pdf_page_image,
)
from tts import TTSEngine

# Shared TTS engine (loads model once, shares LRU cache across requests).
tts_engine = TTSEngine()
# Bounded multi-tab-safe in-memory store for extracted PDF/EPUB images served via /api/media/{media_id}.
media_store: OrderedDict[str, MediaItem] = OrderedDict()
_MEDIA_STORE_MAX = 512
# Bounded per-tab active Book registry for fast HTTP chapter hydration (/api/chapters/{session_id}).
_session_books: OrderedDict[str, Book] = OrderedDict()
_SESSION_BOOKS_MAX = 32


_PARSE_SOURCE_LABELS: dict[str, tuple[str, str]] = {
    "text": ("Direct Text", "Parsed directly from PDF text layer (no LLM)"),
    "toc": ("Direct TOC", "Parsed deterministically from PDF table of contents"),
    "index": ("Direct Index", "Parsed deterministically from PDF index"),
    "blank": ("Blank", "Blank PDF page"),
    "epub": ("EPUB", "Native EPUB HTML"),
    "hybrid-table": ("Hybrid", "Direct PDF text/figures/callouts + Vision table extraction"),
    "vision": ("Vision", "Parsed by Vision LLM"),
    "llm-text": ("LLM Text", "Formatted/translated by Text LLM"),
    "llm-toc": ("LLM TOC", "Structured TOC refined by Text LLM"),
    "llm-index": ("LLM Index", "Structured Index refined by Text LLM"),
    "llm-glossary": ("LLM Glossary", "Glossary formatted by Text LLM"),
    "glossary": ("Glossary", "Direct PDF Glossary"),
    "vision-toc": ("Vision TOC", "Parsed by Vision LLM (TOC)"),
    "vision-index": ("Vision Index", "Parsed by Vision LLM (Index)"),
}


def format_parse_source_badge(parse_source: str) -> str:
    """Format a compact HTML pill describing which engine/model parsed a page."""
    raw = (parse_source or "").strip()
    if not raw:
        return ""
    kind, _, model = raw.partition(":")
    kind_l = kind.lower()
    model = model.strip()
    if len(model) > 28:
        model = model[:27] + "…"
    is_llm = kind_l.startswith(("vision", "llm", "hybrid"))
    label, tip = _PARSE_SOURCE_LABELS.get(kind_l, (kind.upper(), f"Parsed by {raw}"))
    if model:
        label = f"{label} · {model}"
        tip = f"{tip} ({model})"
    cls = "parse-source-badge parse-source-llm" if is_llm else "parse-source-badge parse-source-local"
    return f'<span class="{cls}" title="{html.escape(tip)}">{html.escape(label)}</span>'


_chapter_html_cache: OrderedDict[tuple[int, bool, str, str, str, int], tuple[str, str]] = OrderedDict()
_CHAPTER_HTML_CACHE_MAX = 128


def render_chapter_html(chapter: Chapter) -> str:
    """Render a chapter's pre-built HTML (or waiting placeholder for unparsed PDF pages)."""
    cache_key = (
        chapter.chapter_id,
        chapter.is_parsed,
        chapter.parse_source,
        chapter.title,
        chapter.group_title,
        id(chapter.rendered_html),
    )
    cached = _chapter_html_cache.get(cache_key)
    if cached is not None and cached[0] is chapter.rendered_html:
        _chapter_html_cache.move_to_end(cache_key)
        return cached[1]
    label = chapter_divider_label(chapter)
    if not chapter.is_parsed:
        out = (
            f'<h1 class="reader-chapter-title">{html.escape(label)}</h1>\n'
            f'<p class="reader-placeholder">'
            f"<span>Waiting to parse {html.escape(chapter.title)}...</span>"
            f"</p>"
        )
    else:
        rendered = chapter.rendered_html or f'<h1 class="reader-chapter-title">{html.escape(label)}</h1>'
        badge = format_parse_source_badge(chapter.parse_source)
        if badge:
            marker = '<h1 class="reader-chapter-title">'
            start = rendered.find(marker)
            if start != -1:
                end = rendered.find("</h1>", start + len(marker))
                if end != -1:
                    out = f"{rendered[:end]} {badge}{rendered[end:]}"
                else:
                    out = f'<div class="parse-source-row">{badge}</div>\n{rendered}'
            else:
                out = f'<div class="parse-source-row">{badge}</div>\n{rendered}'
        else:
            out = rendered
    _chapter_html_cache[cache_key] = (chapter.rendered_html, out)
    _chapter_html_cache.move_to_end(cache_key)
    while len(_chapter_html_cache) > _CHAPTER_HTML_CACHE_MAX:
        _chapter_html_cache.popitem(last=False)
    return out


def register_media_items(items: dict[str, MediaItem] | list[tuple[str, MediaItem]]) -> None:
    """Register media items into the bounded LRU media_store without clearing other open tabs."""
    pairs = items.items() if isinstance(items, dict) else items
    for mid, item in pairs:
        media_store[mid] = item
        media_store.move_to_end(mid)
    while len(media_store) > _MEDIA_STORE_MAX:
        media_store.popitem(last=False)


def set_session_book(session_id: str, book: Book | None) -> None:
    """Associate a browser tab session_id with its currently open Book for HTTP chapter streaming."""
    if not session_id:
        return
    if book is None or not book.book_id:
        _session_books.pop(session_id, None)
        return
    _session_books[session_id] = book
    _session_books.move_to_end(session_id)
    while len(_session_books) > _SESSION_BOOKS_MAX:
        _session_books.popitem(last=False)


def clear_session_book(session_id: str) -> None:
    _session_books.pop(session_id, None)

STATIC_DIR = Path(__file__).parent / "static"
_registered = False
logger = logging.getLogger(__name__)


async def _on_app_shutdown() -> None:
    """Flush pending cache writes and close shared HTTP/PDF/TTS resources cleanly."""
    logger.info("Shutting down minReader — flushing pending caches")
    await asyncio.to_thread(flush_pending_saves)
    await asyncio.to_thread(flush_settings_save)
    await asyncio.to_thread(close_cached_pdf_doc)
    await close_http_client_async()
    await close_hc_client_async()
    tts_engine.shutdown()


def _parse_byte_range(range_hdr: str | None, total: int) -> tuple[int, int] | str | None:
    """Parse an HTTP Range header; returns (start, end), 'invalid' for 416, or None if no valid range."""
    if not range_hdr or not range_hdr.startswith("bytes="):
        return None
    spec = range_hdr[6:].split(",", 1)[0].strip()
    start_s, _, end_s = spec.partition("-")
    try:
        if start_s == "":
            suffix = int(end_s)
            if suffix <= 0:
                return "invalid"
            start, end = max(0, total - suffix), total - 1
        else:
            start = int(start_s)
            end = min(int(end_s), total - 1) if end_s else total - 1
    except ValueError:
        return None
    if start >= total or start < 0 or start > end:
        return "invalid"
    return start, end


def register_routes() -> None:
    """Mount static files, shutdown hook, and FastAPI endpoints once."""
    global _registered
    if _registered:
        return
    _registered = True

    app.add_static_files("/static", str(STATIC_DIR))
    app.on_shutdown(_on_app_shutdown)

    @app.get("/api/health")
    async def health_check() -> JSONResponse:
        return JSONResponse({"status": "ok", "tts_loaded": tts_engine.is_loaded})

    @app.get("/api/chapters/{session_id}")
    async def get_session_chapters(session_id: str, indices: str = "") -> JSONResponse:
        book = _session_books.get(session_id)
        if book is None:
            raise HTTPException(status_code=404, detail="Session book not found")
        _session_books.move_to_end(session_id)
        total = len(book.chapters)
        out: dict[str, dict[str, object]] = {}
        count = 0
        for tok in indices.split(","):
            if count >= 32:
                break
            tok = tok.strip()
            if not tok:
                continue
            try:
                idx = int(tok)
            except ValueError:
                continue
            if 0 <= idx < total and str(idx) not in out:
                ch = book.chapters[idx]
                out[str(idx)] = {"html": render_chapter_html(ch), "parsed": ch.is_parsed}
                count += 1
        return JSONResponse(out, headers={"Cache-Control": "no-store"})

    @app.get("/api/audio/{cache_key}")
    async def get_audio(cache_key: str, request: Request) -> Response:
        item = tts_engine.get_cached(cache_key)
        if item is None:
            raise HTTPException(status_code=404, detail="Audio chunk not found in cache")
        data = item.wav_bytes
        total = len(data)
        parsed_range = _parse_byte_range(request.headers.get("range"), total)
        if parsed_range == "invalid":
            return Response(status_code=416, headers={"Content-Range": f"bytes */{total}"})
        if parsed_range is not None:
            start, end = parsed_range
            return Response(
                content=data[start : end + 1],
                status_code=206,
                media_type="audio/wav",
                headers={
                    "Cache-Control": "public, max-age=3600",
                    "Accept-Ranges": "bytes",
                    "Content-Range": f"bytes {start}-{end}/{total}",
                    "Content-Length": str(end - start + 1),
                },
            )
        return Response(
            content=data,
            media_type="audio/wav",
            headers={
                "Cache-Control": "public, max-age=3600",
                "Accept-Ranges": "bytes",
                "Content-Length": str(total),
            },
        )

    @app.get("/api/media/{media_id}")
    async def get_media(media_id: str) -> Response:
        item = media_store.get(media_id)
        if item is not None:
            media_store.move_to_end(media_id)
        else:
            for b in reversed(_session_books.values()):
                item = b.media.get(media_id)
                if item is not None:
                    register_media_items([(media_id, item)])
                    break
        if item is None:
            raise HTTPException(status_code=404, detail="Media item not found")
        if item.disk_path is not None and item.disk_path.exists():
            return FileResponse(
                item.disk_path,
                media_type=item.mime_type,
                headers={"Cache-Control": "public, max-age=3600"},
            )
        if item._data:
            return Response(
                content=item._data,
                media_type=item.mime_type,
                headers={"Cache-Control": "public, max-age=3600"},
            )
        raise HTTPException(status_code=404, detail="Media item file missing")

    @app.get("/api/pdf-page/{book_id}/{page_idx}")
    async def get_pdf_page(book_id: str, page_idx: int) -> Response:
        jpg_bytes = await asyncio.to_thread(render_pdf_page_image, book_id, page_idx, PDF_PREVIEW_DPI)
        if jpg_bytes is None:
            raise HTTPException(status_code=404, detail="PDF page preview unavailable")
        return Response(
            content=jpg_bytes,
            media_type="image/jpeg",
            headers={"Cache-Control": "private, max-age=3600"},
        )

    @app.get("/api/cover/{book_id}")
    async def get_book_cover(book_id: str) -> Response:
        if not is_safe_book_id(book_id):
            raise HTTPException(status_code=404, detail="Cover not found")
        path = book_cover_path(book_id)
        if not path.exists():
            raise HTTPException(status_code=404, detail="Cover not found")
        return FileResponse(
            path,
            media_type="image/jpeg",
            headers={"Cache-Control": "public, max-age=86400"},
        )

    @app.get("/api/export/{book_id}/{fmt}")
    async def export_book_route(book_id: str, fmt: str, lang: str = DEFAULT_LANGUAGE) -> Response:
        if not is_safe_book_id(book_id):
            raise HTTPException(status_code=404, detail="Book not found")
        fmt_clean = fmt.lower().strip()
        if fmt_clean not in ("md", "epub"):
            raise HTTPException(status_code=400, detail="Unsupported export format")
        book = await asyncio.to_thread(load_cached_book_or_default, book_id, lang, allow_pdf_fallback=True)
        if book is None or not book.chapters:
            raise HTTPException(status_code=404, detail="Cached book not found")
        ascii_slug = safe_filename_slug(book.title, ascii_only=True)
        utf8_slug = safe_filename_slug(book.title, fallback=ascii_slug)
        disp = f'attachment; filename="{ascii_slug}.{fmt_clean}"; filename*=UTF-8\'\'{quote(utf8_slug)}.{fmt_clean}'
        if fmt_clean == "md":
            md_bytes = (await asyncio.to_thread(export_book_markdown, book)).encode("utf-8")
            logger.info("Exported %r as .md (%d bytes)", book.title, len(md_bytes))
            return Response(
                content=md_bytes,
                media_type="text/markdown; charset=utf-8",
                headers={"Content-Disposition": disp},
            )
        epub_bytes = await asyncio.to_thread(export_book_epub, book)
        logger.info("Exported %r as .epub (%d bytes)", book.title, len(epub_bytes))
        return Response(
            content=epub_bytes,
            media_type="application/epub+zip",
            headers={"Content-Disposition": disp},
        )
