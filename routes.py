"""Shared runtime singletons, static asset registration, FastAPI /api/* routes, and shutdown hook."""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from urllib.parse import quote

from fastapi import HTTPException
from fastapi.responses import FileResponse, JSONResponse, Response
from nicegui import app

from config import DEFAULT_LANGUAGE, safe_filename_slug
from exporter import export_book_epub, export_book_markdown
from hardcover import close_hc_client_async
from llm import close_http_client_async
from models import MediaItem
from storage import (
    book_cover_path,
    close_cached_pdf_doc,
    flush_pending_saves,
    is_safe_book_id,
    load_cached_book,
    render_pdf_page_image,
)
from tts import TTSEngine

# Shared TTS engine (loads model once, shares LRU cache across requests).
tts_engine = TTSEngine()
# In-memory store for extracted PDF/EPUB images served via /api/media/{media_id}.
media_store: dict[str, MediaItem] = {}

STATIC_DIR = Path(__file__).parent / "static"
_registered = False
logger = logging.getLogger(__name__)


async def _on_app_shutdown() -> None:
    """Flush pending cache writes and close shared HTTP/PDF/TTS resources cleanly."""
    logger.info("Shutting down minReader — flushing pending caches")
    flush_pending_saves()
    close_cached_pdf_doc()
    await close_http_client_async()
    await close_hc_client_async()
    tts_engine.shutdown()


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

    @app.get("/api/audio/{cache_key}")
    async def get_audio(cache_key: str) -> Response:
        item = tts_engine.get_cached(cache_key)
        if item is None:
            raise HTTPException(status_code=404, detail="Audio chunk not found in cache")
        return Response(
            content=item.wav_bytes,
            media_type="audio/wav",
            headers={"Cache-Control": "public, max-age=3600", "Accept-Ranges": "bytes"},
        )

    @app.get("/api/media/{media_id}")
    async def get_media(media_id: str) -> Response:
        item = media_store.get(media_id)
        if item is None:
            raise HTTPException(status_code=404, detail="Media item not found")
        if item.disk_path is not None and item.disk_path.exists():
            return FileResponse(
                item.disk_path,
                media_type=item.mime_type,
                headers={"Cache-Control": "public, max-age=3600"},
            )
        return Response(
            content=item.data,
            media_type=item.mime_type,
            headers={"Cache-Control": "public, max-age=3600"},
        )

    @app.get("/api/pdf-page/{book_id}/{page_idx}")
    async def get_pdf_page(book_id: str, page_idx: int) -> Response:
        jpg_bytes = await asyncio.to_thread(render_pdf_page_image, book_id, page_idx, 150)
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
        flush_pending_saves()
        book = await asyncio.to_thread(
            lambda: load_cached_book(book_id, lang) or load_cached_book(book_id, DEFAULT_LANGUAGE)
        )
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
