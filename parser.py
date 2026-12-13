"""Document parser: PDF via OpenAI-compatible multimodal LLM API + PyMuPDF images, EPUB via ebooklib.

Includes SHA-256 parsed-book caching in ~/.cache/minreader/books/{sha256}/
and chapter grouping for both EPUB and PDF.
"""

from __future__ import annotations

import asyncio
import atexit
import base64
import hashlib
import html
import json
import mimetypes
import os
import posixpath
import re
import shutil
import tempfile
import threading
import time
from collections import OrderedDict
from pathlib import Path

import ebooklib
import httpx
import markdown2
import pymupdf
from bs4 import BeautifulSoup, NavigableString
from ebooklib import epub

from models import CACHE_BOOKS_DIR, Book, Chapter, MediaItem, Sentence
from structured_pages import (
    INDEX_LLM_SYSTEM_PROMPT,
    TOC_LLM_SYSTEM_PROMPT,
    PageResolver,
    build_page_resolver,
    build_sidebar_toc,
    classify_pdf_page,
    collect_page_spans,
    evict_page_resolver,
    extract_index_from_pdf_page,
    extract_toc_from_pdf_page,
    parse_index_llm_output,
    parse_toc_llm_output,
    render_index_chapter,
    render_toc_chapter,
)

DEFAULT_LLM_URL = os.environ.get("MINREADER_LLM_URL", "http://localhost:8080")
DEFAULT_LLM_MODEL = os.environ.get("MINREADER_LLM_MODEL", "")
DEFAULT_LLM_API_KEY = os.environ.get("MINREADER_LLM_API_KEY", "")
DEFAULT_LANGUAGE = "Original"
PDF_RENDER_DPI = max(72, int(os.environ.get("MINREADER_PDF_DPI", "144")))

_page_locks: dict[tuple[str, int], asyncio.Lock] = {}
_cache_write_lock = threading.Lock()
_preview_cache_lock = threading.Lock()
_preview_cache: OrderedDict[tuple[str, int, int], bytes] = OrderedDict()
_PREVIEW_CACHE_MAX = 32
_pdf_doc_lock = threading.Lock()
_pdf_doc_cache: tuple[str, pymupdf.Document] | None = None
_http_client: httpx.AsyncClient | None = None


def _get_cached_pdf_doc(book_id: str, pdf_bytes: bytes | None = None) -> pymupdf.Document | None:
    """Return a cached PyMuPDF Document handle (caller must hold _pdf_doc_lock)."""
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


def _close_cached_pdf_doc(book_id: str | None = None) -> None:
    global _pdf_doc_cache
    with _pdf_doc_lock:
        if _pdf_doc_cache is not None and (book_id is None or _pdf_doc_cache[0] == book_id):
            try:
                _pdf_doc_cache[1].close()
            except Exception:
                pass
            _pdf_doc_cache = None
    evict_page_resolver(book_id)


atexit.register(_close_cached_pdf_doc)


def _get_http_client() -> httpx.AsyncClient:
    """Return a shared httpx.AsyncClient so TCP/TLS connections are reused across parallel pages."""
    global _http_client
    if _http_client is None or _http_client.is_closed:
        _http_client = httpx.AsyncClient(
            timeout=300.0,
            limits=httpx.Limits(max_connections=16, max_keepalive_connections=8),
        )
    return _http_client


async def close_http_client_async() -> None:
    """Close the shared LLM HTTP client cleanly on shutdown."""
    global _http_client
    if _http_client is not None and not _http_client.is_closed:
        await _http_client.aclose()
    _http_client = None


def _get_page_lock(book_id: str, page_idx: int) -> asyncio.Lock:
    key = (book_id, page_idx)
    lock = _page_locks.get(key)
    if lock is None:
        lock = asyncio.Lock()
        _page_locks[key] = lock
    return lock


_LANG_SLUG_RE = re.compile(r"[^a-z0-9]+")


def _lang_slug(target_language: str) -> str:
    slug = _LANG_SLUG_RE.sub("_", (target_language or DEFAULT_LANGUAGE).strip().lower()).strip("_")
    return slug or "original"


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


def _save_cover_from_image_bytes(sha256_hex: str, img_bytes: bytes, filetype: str) -> None:
    """Save a crisp <= 280px wide JPEG thumbnail to cover.jpg (ignores errors on corrupt images)."""
    if not img_bytes or not _is_safe_book_id(sha256_hex):
        return
    try:
        doc = pymupdf.open(stream=img_bytes, filetype=filetype)
        try:
            if len(doc) == 0:
                return
            page = doc[0]
            scale = min(1.0, 280.0 / max(1.0, page.rect.width))
            jpg = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False).tobytes("jpeg", jpg_quality=82)
            _atomic_write_bytes(book_cover_path(sha256_hex), jpg)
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


def _atomic_write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    tmp.replace(path)


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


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
    _atomic_write_json(meta_path, payload)


def load_reading_position(sha256_hex: str) -> tuple[int, int]:
    """Return saved (chapter_idx, sentence_idx) for a cached book, or (0, 0) if unset."""
    if not _is_safe_book_id(sha256_hex):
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
    if not _is_safe_book_id(sha256_hex):
        return
    meta_path = book_cache_dir(sha256_hex) / "meta.json"
    with _cache_write_lock:
        if not meta_path.exists():
            return
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            meta["last_chapter_idx"] = max(0, int(chapter_idx))
            meta["last_sentence_idx"] = max(0, int(sentence_idx))
            meta["updated_at"] = time.time()
            _atomic_write_json(meta_path, meta)
        except Exception:
            pass


def load_annotations(sha256_hex: str) -> dict:
    """Load saved bookmarks and highlights for a book from annotations.json."""
    empty = {"bookmarks": [], "highlights": []}
    if not _is_safe_book_id(sha256_hex):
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
    if not _is_safe_book_id(sha256_hex):
        return
    with _cache_write_lock:
        _atomic_write_json(
            book_annotations_path(sha256_hex),
            {
                "bookmarks": list(data.get("bookmarks") or []),
                "highlights": list(data.get("highlights") or []),
            },
        )


def export_annotations_markdown(book_title: str, annotations: dict) -> str:
    """Render a book's bookmarks and highlights as a clean Markdown document."""
    lines: list[str] = [f"# {book_title or 'Reading Notes'}", ""]
    bookmarks = sorted(annotations.get("bookmarks") or [], key=lambda b: int(b.get("chapter_idx", 0)))
    highlights = sorted(
        annotations.get("highlights") or [],
        key=lambda h: (int(h.get("chapter_idx", 0)), int(h.get("start_wid", 0))),
    )
    if bookmarks:
        lines.append("## Bookmarks")
        lines.append("")
        for bm in bookmarks:
            label = str(bm.get("label") or f"Section {int(bm.get('chapter_idx', 0)) + 1}")
            lines.append(f"- {label}")
        lines.append("")
    if highlights:
        lines.append("## Highlights")
        lines.append("")
        for hl in highlights:
            loc = str(hl.get("label") or f"Section {int(hl.get('chapter_idx', 0)) + 1}")
            quote = str(hl.get("text") or "").strip().replace("\n", "\n> ")
            lines.append(f"### {loc}")
            lines.append("")
            lines.append(f"> {quote}")
            note = str(hl.get("note") or "").strip()
            if note:
                lines.append("")
                lines.append(note)
            lines.append("")
    if not bookmarks and not highlights:
        lines.append("_No bookmarks or highlights saved yet._")
    return "\n".join(lines).rstrip() + "\n"


def save_cached_book(book: Book, target_language: str = DEFAULT_LANGUAGE) -> Path:
    """Persist a parsed Book to ~/.cache/minreader/books/{sha256}/{lang}.json (thread-safe atomic write)."""
    with _cache_write_lock:
        dest = book_cache_path(book.book_id, target_language=target_language)
        _atomic_write_json(dest, book.to_dict(media_dir=book_media_dir(book.book_id)))
        _write_book_meta(book)
        return dest


def _is_safe_book_id(book_id: str) -> bool:
    return bool(book_id) and "/" not in book_id and "\\" not in book_id and ".." not in book_id


def render_pdf_page_image(book_id: str, page_idx: int, dpi: int = 150) -> bytes | None:
    """Render a single page from a cached book's source.pdf to JPEG (reuses PyMuPDF handle + 32-page LRU)."""
    if not _is_safe_book_id(book_id) or page_idx < 0:
        return None
    cache_key = (book_id, page_idx, dpi)
    with _preview_cache_lock:
        hit = _preview_cache.get(cache_key)
        if hit is not None:
            _preview_cache.move_to_end(cache_key)
            return hit
    with _pdf_doc_lock:
        doc = _get_cached_pdf_doc(book_id)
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
    if not _is_safe_book_id(sha256_hex):
        return
    with _pending_saves_lock:
        for key in [k for k in _pending_saves if k[0] == sha256_hex]:
            _b, _lang, timer = _pending_saves.pop(key)
            timer.cancel()
    _close_cached_pdf_doc(sha256_hex)
    with _preview_cache_lock:
        for key in [k for k in _preview_cache if k[0] == sha256_hex]:
            _preview_cache.pop(key, None)
    for key in [k for k in _page_locks if k[0] == sha256_hex]:
        _page_locks.pop(key, None)
    target = book_cache_dir(sha256_hex)
    if target.exists() and target.is_dir():
        shutil.rmtree(target, ignore_errors=True)


_pending_saves_lock = threading.Lock()
_pending_saves: dict[tuple[str, str], tuple[Book, str, threading.Timer]] = {}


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
    """Flush any debounced book cache writes synchronously (called on clean shutdown)."""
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


# Common abbreviations that should not trigger a sentence break.
_ABBREVIATIONS = frozenset({
    "mr.", "mrs.", "ms.", "dr.", "prof.", "sr.", "jr.", "st.", "vs.",
    "etc.", "e.g.", "i.e.", "fig.", "no.", "vol.", "pp.", "ch.",
    "jan.", "feb.", "mar.", "apr.", "jun.", "jul.", "aug.", "sep.",
    "sept.", "oct.", "nov.", "dec.", "u.s.", "u.k.", "a.m.", "p.m.",
})

_SENTENCE_END_RE = re.compile(r'([.!?]["\')\]]*)\s+(?=[A-Z0-9"\'(\[“‘])')
_SUB_SENTENCE_SPLIT_RE = re.compile(r"(?<=[;:—])\s+")
_WHITESPACE_RE = re.compile(r"\s+")
_FIGURE_MARKER_RE = re.compile(r"\[\[\s*FIGURE\s*\]\]", re.IGNORECASE)
_WORD_TOKEN_RE = re.compile(r"\S+")
_OUTER_FENCE_RE = re.compile(r"^```(?:markdown|md)?\s*\n(.*?)\n```\s*$", re.DOTALL | re.IGNORECASE)
_DISPLAY_MATH_RE = re.compile(r"\$\$(.+?)\$\$", re.DOTALL)
_INLINE_MATH_RE = re.compile(r"(?<!\\)(?<!\$)\$(?!\s)([^\n$`]+?)(?<!\s)\$(?!\$|\d)")
_CURRENCY_RE = re.compile(r"^\d[\d,.\s]*(?:[kKmMbB]|USD|EUR|GBP)?$")
_CAPTION_PREFIX_RE = re.compile(r"^(?:figure|fig\.|table|listing|diagram)\s+\d", re.IGNORECASE)
_CALLOUT_PREFIX_RE = re.compile(
    r"^(note|tip|hint|warning|caution|important|try it yourself|exercises?|practice|\d+-\d+\.?)\b",
    re.IGNORECASE,
)
_EXERCISE_HEADING_RE = re.compile(r"^(?:try it yourself|exercises?)\s*:?$", re.IGNORECASE)
_CODE_TITLE_RE = re.compile(
    r"^(?:(?:listing|example|snippet|file)\s+\d+(?:[.\-]\d+)*(?:[:.\s].*)?|"
    r"[\w./\\-]+\.(?:py|js|ts|jsx|tsx|html|css|json|ya?ml|toml|sh|bash|zsh|sql|rs|go|java|c|cpp|h|hpp|rb|php|md|txt|env|ini|cfg|conf|xml))$",
    re.IGNORECASE,
)
_BLOCK_TAGS = frozenset({
    "h1", "h2", "h3", "h4", "h5", "h6", "p", "li", "blockquote", "td", "th", "figcaption", "dt", "dd",
})
_EPUB_STRIP_ATTRS = frozenset({"style", "class", "id", "width", "height", "bgcolor", "color", "align", "valign"})
_EPUB_DROP_TAGS = ("script", "style", "nav", "noscript", "iframe", "object", "embed", "link", "meta", "title", "head")


def _normalize_whitespace(text: str) -> str:
    return _WHITESPACE_RE.sub(" ", text).strip()


def _split_into_sentences(paragraph: str, max_words: int = 55) -> list[str]:
    """Split a paragraph into clean, natural sentences."""
    text = _normalize_whitespace(paragraph)
    if not text:
        return []

    raw_parts: list[str] = []
    start = 0
    for match in _SENTENCE_END_RE.finditer(text):
        end = match.end(1)
        candidate = text[start:end].strip()
        last_token = candidate.split()[-1].lower().strip("\"'()[]“”‘’")
        if last_token in _ABBREVIATIONS:
            continue
        raw_parts.append(candidate)
        start = match.end()

    tail = text[start:].strip()
    if tail:
        raw_parts.append(tail)

    sentences: list[str] = []
    for part in raw_parts:
        words = part.split()
        if len(words) <= max_words:
            sentences.append(part)
            continue

        sub_parts = _SUB_SENTENCE_SPLIT_RE.split(part)
        for sub in sub_parts:
            sub_words = sub.split()
            if len(sub_words) <= max_words:
                if sub.strip():
                    sentences.append(sub.strip())
            else:
                idx = 0
                while idx < len(sub_words):
                    chunk = sub_words[idx : idx + max_words]
                    if idx + max_words < len(sub_words):
                        split_at = len(chunk)
                        for back in range(len(chunk) - 1, max(10, len(chunk) - 16), -1):
                            if chunk[back].endswith(","):
                                split_at = back + 1
                                break
                        chunk = chunk[:split_at]
                    sentences.append(" ".join(chunk))
                    idx += len(chunk)

    return [s for s in sentences if s and any(ch.isalnum() for ch in s)]


def _non_ws_children(tag) -> list[object]:
    """Return direct children of `tag`, excluding pure-whitespace text nodes."""
    return [c for c in tag.children if not (isinstance(c, NavigableString) and not str(c).strip())]


def _decorate_soup(soup: BeautifulSoup) -> None:
    """Enhance code language badges, figure captions, callout blockquotes, and external links in-place."""
    # Open external links in a new tab so clicking a link never navigates away from the reader.
    for a in soup.find_all("a"):
        href = str(a.get("href") or "").strip()
        if href.startswith(("http://", "https://")):
            a["target"] = "_blank"
            a["rel"] = "noopener noreferrer"
        else:
            a.unwrap()

    # Tag <pre> blocks with data-lang for syntax highlighting & language badge.
    for pre in soup.find_all("pre"):
        code = pre.find("code")
        if code:
            for cls in code.get("class") or []:
                lang = cls[9:] if cls.startswith("language-") else cls
                if lang and lang not in ("codehilite", "highlight") and lang.replace("-", "").replace("+", "").isalnum():
                    pre["data-lang"] = lang.lower()
                    break

    # Attach italicized / "Figure N..." caption paragraphs directly inside their preceding <figure>.
    for fig in list(soup.find_all("figure")):
        if fig.find("figcaption"):
            continue
        sib = fig.find_next_sibling()
        if sib is None or sib.name != "p":
            continue
        non_ws = _non_ws_children(sib)
        sib_text = _normalize_whitespace(sib.get_text(" ", strip=True))
        is_only_em = len(non_ws) == 1 and getattr(non_ws[0], "name", None) in ("em", "i")
        if is_only_em or (sib_text and len(sib_text) <= 260 and _CAPTION_PREFIX_RE.match(sib_text)):
            sib.name = "figcaption"
            fig.append(sib.extract())

    # Promote standalone short bold/italic subheading paragraphs (e.g. "*On Windows*") to <h4>.
    for p in list(soup.find_all("p")):
        if p.find_parent(["blockquote", "li", "td", "th", "figure"]):
            continue
        non_ws = _non_ws_children(p)
        if len(non_ws) != 1 or getattr(non_ws[0], "name", None) not in ("em", "i", "strong", "b"):
            continue
        p_text = _normalize_whitespace(p.get_text(" ", strip=True))
        if (
            p_text
            and len(p_text) <= 75
            and not p_text.endswith((".", "?", "!", ":", ";", ","))
            and not _CAPTION_PREFIX_RE.match(p_text)
        ):
            p.name = "h4"

    # Attach short filename / "Listing N.M" headers directly to the top of their following <pre> block.
    for pre in list(soup.find_all("pre")):
        parent = pre.parent
        code_box = (
            parent
            if parent is not None and getattr(parent, "name", None) == "div" and "codehilite" in (parent.get("class") or ())
            else pre
        )
        prev = code_box.find_previous_sibling()
        if prev is None or getattr(prev, "name", None) not in ("p", "h4"):
            continue
        prev_text = _normalize_whitespace(prev.get_text(" ", strip=True))
        if not prev_text or len(prev_text) > 110 or not _CODE_TITLE_RE.match(prev_text):
            continue
        wrap = soup.new_tag("div", attrs={"class": "code-block-wrap"})
        title_div = soup.new_tag("div", attrs={"class": "code-block-title"})
        title_div.string = prev_text
        prev.replace_with(wrap)
        wrap.append(title_div)
        wrap.append(code_box.extract())

    # Merge empty wrapper <li> elements whose only child is a nested <ul>/<ol> into their preceding <li>.
    for li in list(soup.find_all("li")):
        non_ws = _non_ws_children(li)
        if len(non_ws) == 1 and getattr(non_ws[0], "name", None) in ("ul", "ol"):
            nested_list = non_ws[0]
            prev_li = li.find_previous_sibling("li")
            if prev_li is not None:
                prev_nested = prev_li.find(nested_list.name, recursive=False)
                if prev_nested is not None:
                    for child_li in list(nested_list.children):
                        if getattr(child_li, "name", None) == "li":
                            prev_nested.append(child_li.extract())
                else:
                    prev_li.append(nested_list.extract())
                li.decompose()

    # Wrap un-quoted "TRY IT YOURSELF" / "EXERCISES" headings and their following items in a callout box.
    for h in list(soup.find_all(["h2", "h3", "h4"])):
        if h.find_parent("blockquote"):
            continue
        if not _EXERCISE_HEADING_RE.match(_normalize_whitespace(h.get_text(" ", strip=True))):
            continue
        siblings_to_wrap = []
        sib = h.find_next_sibling()
        while sib is not None:
            if getattr(sib, "name", None) in ("h1", "h2", "h3", "hr", "blockquote", "figure"):
                break
            siblings_to_wrap.append(sib)
            sib = sib.find_next_sibling()
        if siblings_to_wrap:
            box = soup.new_tag("blockquote", attrs={"class": ["callout-exercise"]})
            h.replace_with(box)
            box.append(h)
            for s in siblings_to_wrap:
                box.append(s.extract())

    # Tag callout blockquotes (Note / Tip / Warning / Exercise, plus any titled sidebar box).
    for bq in soup.find_all("blockquote"):
        cls: str | None = None
        first_label = bq.find(["h1", "h2", "h3", "h4", "strong", "b"])
        if first_label is not None:
            m = _CALLOUT_PREFIX_RE.match(_normalize_whitespace(first_label.get_text(" ", strip=True)))
            if m:
                kind = m.group(1).lower()
                if kind in ("warning", "caution"):
                    cls = "callout-warning"
                elif kind in ("tip", "hint"):
                    cls = "callout-tip"
                elif kind.startswith(("try it yourself", "exercise", "practice")) or kind[0].isdigit():
                    cls = "callout-exercise"
                else:
                    cls = "callout-note"
        if cls is None:
            # Any blockquote starting with a heading or leading bold title renders as a non-italic callout card.
            bq_children = _non_ws_children(bq)
            first_child = bq_children[0] if bq_children else None
            if first_child is not None:
                if getattr(first_child, "name", None) in ("h1", "h2", "h3", "h4", "h5", "h6"):
                    cls = "callout-note"
                elif getattr(first_child, "name", None) == "p":
                    p_children = _non_ws_children(first_child)
                    if p_children and getattr(p_children[0], "name", None) in ("strong", "b"):
                        cls = "callout-note"
        if cls is not None:
            existing = list(bq.get("class") or [])
            if cls not in existing:
                bq["class"] = existing + [cls]


def _direct_text_nodes(tag) -> list[NavigableString]:
    """Return non-skipped direct text nodes of `tag`, pruning nested blocks, code, and math early."""
    out: list[NavigableString] = []

    def _walk(el) -> None:
        for child in el.children:
            if isinstance(child, NavigableString):
                out.append(child)
                continue
            name = getattr(child, "name", None)
            if not name or name in _BLOCK_TAGS or name == "pre":
                continue
            cls = child.get("class") or ()
            if "reader-math" in cls or "reader-inline-math" in cls:
                continue
            _walk(child)

    _walk(tag)
    return out


_WORD_SLOT_RE = re.compile(r"\x00W(\d+)\x00")


def _wrap_soup_to_chapter(
    chapter_id: int,
    title: str,
    soup: BeautifulSoup,
    include_header: bool = True,
    root: object | None = None,
) -> Chapter:
    """Wrap readable words in clickable spans (slot-substituted, zero per-word BS4 tags) and build TTS sentences."""
    target = root if root is not None else soup
    _decorate_soup(target)

    sentences: list[Sentence] = []
    word_slots: list[str] = []
    word_id = 0
    sentence_id = 0

    for tag in target.find_all(_BLOCK_TAGS):
        if tag.find_parent("pre"):
            continue
        if tag.name == "p":
            non_ws = _non_ws_children(tag)
            if len(non_ws) == 1 and getattr(non_ws[0], "name", None) == "code":
                continue

        direct_nodes = _direct_text_nodes(tag)
        raw_text = _normalize_whitespace(" ".join(str(node) for node in direct_nodes))
        if not raw_text or not any(ch.isalnum() for ch in raw_text):
            continue

        sent_texts = _split_into_sentences(raw_text)
        if not sent_texts:
            continue

        block_word_start = word_id
        for s_text in sent_texts:
            tokens = s_text.split()
            if not tokens:
                continue
            sentences.append(
                Sentence(
                    sentence_id=sentence_id,
                    text=" ".join(tokens),
                    w0=word_id,
                    word_count=len(tokens),
                )
            )
            word_id += len(tokens)
            sentence_id += 1

        wid_cursor = block_word_start
        for text_node in direct_nodes:
            src = str(text_node).replace("\x00", "")
            if not src.strip():
                continue
            parts: list[str] = []
            last = 0
            for m in _WORD_TOKEN_RE.finditer(src):
                if m.start() > last:
                    parts.append(html.escape(src[last : m.start()], quote=False))
                tok_esc = html.escape(m.group(0), quote=False)
                if wid_cursor < word_id:
                    parts.append(f'<span class="w" id="w{chapter_id}-{wid_cursor}">{tok_esc}</span>')
                    wid_cursor += 1
                else:
                    parts.append(tok_esc)
                last = m.end()
            if last < len(src):
                parts.append(html.escape(src[last:], quote=False))
            slot_idx = len(word_slots)
            word_slots.append("".join(parts))
            text_node.replace_with(NavigableString(f"\x00W{slot_idx}\x00"))

    header_html = f'<h1 class="reader-chapter-title">{html.escape(title)}</h1>\n' if include_header else ""
    body_html = "".join(str(c) for c in target.contents) if root is not None else str(soup)
    if word_slots:
        body_html = _WORD_SLOT_RE.sub(lambda m: word_slots[int(m.group(1))], body_html)
    return Chapter(
        chapter_id=chapter_id,
        title=title,
        sentences=sentences,
        is_parsed=True,
        rendered_html=f"{header_html}{body_html}",
    )


_FENCE_SPLIT_RE = re.compile(r"(```.*?```)", re.DOTALL)
_INLINE_CODE_SPLIT_RE = re.compile(r"(`[^`\n]+`)")


def _protect_markdown_math(md: str) -> tuple[str, dict[str, str]]:
    """Protect $$...$$ and $...$ math outside code blocks so markdown2 doesn't mangle LaTeX."""
    math_slots: dict[str, str] = {}

    def _stash(raw: str, is_display: bool) -> str:
        key = f"MINREADERMATH{len(math_slots)}END"
        escaped = html.escape(raw)
        if is_display:
            math_slots[key] = f'\n\n<div class="reader-math">$${escaped}$$</div>\n\n'
        else:
            math_slots[key] = f'<span class="reader-inline-math">${escaped}$</span>'
        return key

    # Split around fenced code blocks so $ inside code is untouched.
    segments = _FENCE_SPLIT_RE.split(md)
    out_segments: list[str] = []
    for idx, seg in enumerate(segments):
        if idx % 2 == 1:
            out_segments.append(seg)
            continue
        seg = _DISPLAY_MATH_RE.sub(lambda m: _stash(m.group(1).strip(), True), seg)
        # Split around inline `code` spans before matching inline $...$.
        inline_parts = _INLINE_CODE_SPLIT_RE.split(seg)
        for j, part in enumerate(inline_parts):
            if j % 2 == 1:
                continue

            def _sub_inline(m: re.Match) -> str:
                inner = m.group(1)
                if _CURRENCY_RE.match(inner):
                    return m.group(0)
                return _stash(inner, False)

            inline_parts[j] = _INLINE_MATH_RE.sub(_sub_inline, part)
        out_segments.append("".join(inline_parts))
    return "".join(out_segments), math_slots


def _build_chapter_from_markdown(
    chapter_id: int,
    title: str,
    md_text: str,
    img_items: list[tuple[str, str]],
) -> Chapter:
    """Convert LLM Markdown to HTML via markdown2, inject figures & math, and wrap words for 60fps TTS."""
    cleaned_md = (md_text or "").strip()
    outer_fence = _OUTER_FENCE_RE.match(cleaned_md)
    if outer_fence:
        cleaned_md = outer_fence.group(1).strip()

    # Ensure fenced code blocks have blank lines around them (markdown2 requires a blank line before ```),
    # capture each fence's language for data-lang badges, and escape un-fenced Python REPL prompts ('>>>').
    fixed_lines: list[str] = []
    fence_langs: list[str] = []
    in_fence = False
    for ln in cleaned_md.splitlines():
        stripped = ln.strip()
        if stripped.startswith("```"):
            if not in_fence:
                if fixed_lines and fixed_lines[-1].strip() != "":
                    fixed_lines.append("")
                fixed_lines.append(ln)
                lang_tok = stripped[3:].strip().split()[:1]
                fence_langs.append(lang_tok[0].lower() if lang_tok else "")
                in_fence = True
            else:
                fixed_lines.append(ln)
                fixed_lines.append("")
                in_fence = False
        elif not in_fence and ln.lstrip().startswith(">>>"):
            fixed_lines.append("\\" + ln.lstrip())
        else:
            fixed_lines.append(ln)
    cleaned_md = "\n".join(fixed_lines)

    def _figure_html(media_id: str) -> str:
        return (
            f'\n\n<figure class="reader-figure">'
            f'<img src="/api/media/{html.escape(media_id)}" alt="Document figure" loading="lazy" />'
            f"</figure>\n\n"
        )

    img_iter = iter(img_items)

    def _replace_figure(_match: re.Match) -> str:
        nxt = next(img_iter, None)
        return _figure_html(nxt[1]) if nxt is not None else ""

    md_with_figs = _FIGURE_MARKER_RE.sub(_replace_figure, cleaned_md)
    leftovers = "".join(_figure_html(mid) for _k, mid in img_iter)

    protected_md, math_slots = _protect_markdown_math(md_with_figs + leftovers)
    raw_html = markdown2.markdown(
        protected_md,
        extras=["fenced-code-blocks", "tables", "strike", "footnotes", "task_list"],
    )
    for key, math_html in math_slots.items():
        raw_html = raw_html.replace(f"<p>{key}</p>", math_html).replace(key, math_html)

    soup = BeautifulSoup(raw_html, "html.parser")
    for pre, lang in zip(soup.find_all("pre"), fence_langs):
        if lang and not pre.get("data-lang") and lang.replace("-", "").replace("+", "").isalnum():
            pre["data-lang"] = lang
    return _wrap_soup_to_chapter(chapter_id, title, soup)


def _chat_completions_url(base_url: str) -> str:
    """Resolve any OpenAI-compatible base URL (llama.cpp, Gemini, OpenRouter, Groq, etc.) to /chat/completions."""
    url = base_url.strip().rstrip("/")
    if url.endswith("/chat/completions"):
        return url
    if url.endswith("/v1") or url.endswith("/openai"):
        return f"{url}/chat/completions"
    return f"{url}/v1/chat/completions"


_THINK_BLOCK_RE = re.compile(
    r"<(?:think|thought)>.*?</(?:think|thought)>\s*|<\|channel>thought.*?<channel\|>\s*",
    re.DOTALL | re.IGNORECASE,
)
_ORPHAN_THINK_END_RE = re.compile(r"^.*?(?:</(?:think|thought)>|<channel\|>)\s*", re.DOTALL | re.IGNORECASE)
_UNCLOSED_THINK_RE = re.compile(r"<(?:think|thought)>.*$", re.DOTALL | re.IGNORECASE)
_NO_THINKING_KWARGS_ENDPOINTS: set[str] = set()


def _strip_thinking(content: str) -> str:
    """Remove model reasoning blocks (closed, prompt-prefilled closing-only, or truncated)."""
    text = _THINK_BLOCK_RE.sub("", content)
    text = _ORPHAN_THINK_END_RE.sub("", text)
    text = _UNCLOSED_THINK_RE.sub("", text)
    return text.strip()


async def _post_chat_completion_async(
    llm_url: str,
    payload: dict,
    llm_model: str = DEFAULT_LLM_MODEL,
    llm_api_key: str = DEFAULT_LLM_API_KEY,
    error_prefix: str = "LLM API request failed",
) -> str:
    """POST to /chat/completions with thinking disabled, caching fallback if a cloud API rejects extra kwargs."""
    endpoint = _chat_completions_url(llm_url)
    body = dict(payload)
    if llm_model and llm_model.strip():
        body["model"] = llm_model.strip()
    headers = {"Authorization": f"Bearer {llm_api_key.strip()}"} if llm_api_key and llm_api_key.strip() else {}
    client = _get_http_client()
    try:
        if endpoint in _NO_THINKING_KWARGS_ENDPOINTS:
            resp = await client.post(endpoint, json=body, headers=headers)
        else:
            req_payload = {
                **body,
                "chat_template_kwargs": {"enable_thinking": False},
                "thinking_budget_tokens": 0,
            }
            resp = await client.post(endpoint, json=req_payload, headers=headers)
            if resp.status_code == 400:
                resp = await client.post(endpoint, json=body, headers=headers)
                if resp.is_success:
                    _NO_THINKING_KWARGS_ENDPOINTS.add(endpoint)
        resp.raise_for_status()
        data = resp.json()
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        detail = str(exc) or type(exc).__name__
        raise RuntimeError(f"{error_prefix} at {endpoint}: {detail}") from exc
    content = str((data.get("choices") or [{}])[0].get("message", {}).get("content", "") or "")
    return _strip_thinking(content)


async def _post_vision_completion_async(
    page_jpg: bytes,
    system_prompt: str,
    user_text: str,
    *,
    llm_url: str = DEFAULT_LLM_URL,
    llm_model: str = DEFAULT_LLM_MODEL,
    llm_api_key: str = DEFAULT_LLM_API_KEY,
    temperature: float = 0.1,
    frequency_penalty: float | None = None,
) -> str:
    """Send a base64 JPEG page image with system/user prompts to an OpenAI-compatible vision API."""
    b64_img = base64.b64encode(page_jpg).decode("ascii")
    payload: dict = {
        "messages": [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": user_text},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_img}"}},
                ],
            },
        ],
        "temperature": temperature,
        "max_tokens": 4096,
    }
    if frequency_penalty is not None:
        payload["frequency_penalty"] = frequency_penalty
    return await _post_chat_completion_async(llm_url, payload, llm_model=llm_model, llm_api_key=llm_api_key)


async def _llm_parse_page_async(
    page_jpg: bytes,
    llm_url: str = DEFAULT_LLM_URL,
    target_language: str = DEFAULT_LANGUAGE,
    num_images: int = 0,
    img_hints: list[str] | None = None,
    llm_model: str = DEFAULT_LLM_MODEL,
    llm_api_key: str = DEFAULT_LLM_API_KEY,
) -> str:
    """Send a rendered PDF page image to an OpenAI-compatible multimodal LLM and return Markdown."""
    translate_clause = (
        f"Translate prose naturally into {target_language} (keep code blocks verbatim)."
        if target_language and target_language.lower() != "original"
        else "Keep the text in its original language."
    )
    # Keep instructions in a static system message so llama-server reuses the KV prompt cache across pages.
    system_prompt = (
        "You convert document pages into clean, faithful Markdown in top-to-bottom reading order.\n"
        "- Merge wrapped prose lines and de-hyphenate split words into smooth sentences.\n"
        "- Use Markdown headings (`#` for chapter titles, `##` for major sections, `###` for subsections, `####` for minor bold/italic subheadings like `On Windows`) for every heading—never leave headings as plain or italic paragraphs.\n"
        "- Preserve **bold**, *italic*, inline `code` (for commands, filenames, keys, and identifiers), bullet/numbered lists, tables, and `>` blockquotes for NOTE/TIP/WARNING callouts and shaded exercise/sidebar boxes (such as TRY IT YOURSELF—keep the heading and all its exercise items inside the `>` blockquote).\n"
        "- Always wrap code snippets and terminal sessions (including `>>>` Python prompts and `C:\\>` commands) in fenced ``` code blocks (with language name when obvious, e.g. ```python).\n"
        "- Use LaTeX math ($...$ inline, $$...$$ display) for mathematical equations and formulas.\n"
        "- Omit running page headers, footers (such as section names or roman/arabic page numbers in the top/bottom margin), and standalone page numbers.\n"
        f"- {translate_clause}\n"
        "- If the page is blank, output an empty string.\n"
        "- Output ONLY the raw Markdown—no commentary, and do NOT wrap the whole page in a ```markdown fence."
    )
    if num_images > 0:
        hint_clause = f" ({'; '.join(img_hints)})" if img_hints else ""
        user_text = (
            f"Convert this page to Markdown. This page has {num_images} embedded image(s)/screenshot(s){hint_clause}: "
            "output a standalone line [[FIGURE]] at the exact spot where each image appears (even at the very top of the page), "
            "followed by its italicized caption if present. Do not transcribe text inside screenshots."
        )
    else:
        user_text = "Convert this page to Markdown."

    return await _post_vision_completion_async(
        page_jpg,
        system_prompt,
        user_text,
        llm_url=llm_url,
        llm_model=llm_model,
        llm_api_key=llm_api_key,
        temperature=0.1,
        frequency_penalty=0.2,
    )


async def _llm_parse_structured_page_async(
    page_jpg: bytes,
    page_kind: str,
    llm_url: str = DEFAULT_LLM_URL,
    target_language: str = DEFAULT_LANGUAGE,
    llm_model: str = DEFAULT_LLM_MODEL,
    llm_api_key: str = DEFAULT_LLM_API_KEY,
) -> str:
    """Extract a scanned or translated TOC/Index page using dedicated strict pipe-delimited prompts."""
    base_prompt = TOC_LLM_SYSTEM_PROMPT if page_kind == "toc" else INDEX_LLM_SYSTEM_PROMPT
    if target_language and target_language.lower() != "original":
        system_prompt = (
            f"{base_prompt}\n"
            f"- Translate titles/terms naturally into {target_language} while preserving page numbers verbatim."
        )
    else:
        system_prompt = base_prompt
    user_text = (
        "Extract this Table of Contents page into strict pipe-delimited lines."
        if page_kind == "toc"
        else "Extract this Back-of-Book Index page into strict pipe-delimited lines."
    )
    return await _post_vision_completion_async(
        page_jpg,
        system_prompt,
        user_text,
        llm_url=llm_url,
        llm_model=llm_model,
        llm_api_key=llm_api_key,
        temperature=0.0,
    )


_LOOKUP_SYSTEM_PROMPT = (
    "You are a concise reading assistant. Output ONLY the final definition or explanation "
    "in clean Markdown—never show reasoning steps, scratchpad notes, or a 'Thinking Process' section."
)


async def explain_selection_async(
    selection: str,
    context: str = "",
    llm_url: str = DEFAULT_LLM_URL,
    target_language: str = DEFAULT_LANGUAGE,
    llm_model: str = DEFAULT_LLM_MODEL,
    llm_api_key: str = DEFAULT_LLM_API_KEY,
) -> tuple[str, str, list[dict[str, str]]]:
    """Ask the LLM to define a word or explain a passage. Returns (html, raw_md, conversation_messages)."""
    sel = selection.strip()[:1200]
    ctx = context.strip()[:1500]
    word_count = len(sel.split())
    lang_clause = (
        f" Respond in {target_language}."
        if target_language and target_language.lower() != "original"
        else ""
    )
    if word_count <= 3:
        instruction = (
            f"Define the term `{sel}` briefly (1–3 sentences) as used in this context."
            f"{lang_clause} Be direct and skip filler."
        )
    else:
        instruction = (
            "Explain the following selected passage or code snippet clearly and concisely "
            f"(2–4 sentences, or short bullets if helpful) in the context of the book.{lang_clause} "
            "Be direct and skip filler."
        )
    user_msg = f"{instruction}\n\nSelected text:\n{sel}"
    if ctx and ctx != sel:
        user_msg += f"\n\nSurrounding context:\n{ctx}"

    messages = [
        {"role": "system", "content": _LOOKUP_SYSTEM_PROMPT},
        {"role": "user", "content": user_msg},
    ]
    payload: dict = {"messages": messages, "temperature": 0.2, "max_tokens": 2048}
    raw_md = await _post_chat_completion_async(
        llm_url,
        payload,
        llm_model=llm_model,
        llm_api_key=llm_api_key,
        error_prefix="Lookup failed",
    )
    if not raw_md:
        return "<p>No response returned.</p>", "", messages
    history = messages + [{"role": "assistant", "content": raw_md}]
    return markdown2.markdown(raw_md, extras=["fenced-code-blocks"]), raw_md, history


async def ask_lookup_followup_async(
    history: list[dict[str, str]],
    question: str,
    *,
    page_context: str = "",
    llm_url: str = DEFAULT_LLM_URL,
    llm_model: str = DEFAULT_LLM_MODEL,
    llm_api_key: str = DEFAULT_LLM_API_KEY,
) -> tuple[str, str, list[dict[str, str]]]:
    """Continue a lookup conversation with a user follow-up question."""
    q = question.strip()[:1000]
    if not q:
        return "", "", history
    msgs = list(history) if history else [{"role": "system", "content": _LOOKUP_SYSTEM_PROMPT}]
    user_content = q
    if page_context and len(msgs) <= 2:
        user_content += f"\n\nCurrent page excerpt:\n{page_context.strip()[:2000]}"
    msgs.append({"role": "user", "content": user_content})
    raw_md = await _post_chat_completion_async(
        llm_url,
        {"messages": msgs, "temperature": 0.25, "max_tokens": 2048},
        llm_model=llm_model,
        llm_api_key=llm_api_key,
        error_prefix="Follow-up failed",
    )
    if not raw_md:
        return "<p>No response returned.</p>", "", msgs
    msgs.append({"role": "assistant", "content": raw_md})
    return markdown2.markdown(raw_md, extras=["fenced-code-blocks"]), raw_md, msgs


def _build_pdf_chapter_groups(
    sidebar_toc: list[tuple[int, str, int]],
    num_pages: int,
    section_size: int | None = None,
) -> list[Chapter]:
    """Create per-page PDF entries tagged with their parent Chapter (from sidebar TOC) or scaled page Section."""
    if num_pages == 0:
        return []
    if section_size is None:
        section_size = 10 if num_pages <= 150 else (20 if num_pages <= 400 else 25)

    entries = [(title, p_idx) for lvl, title, p_idx in sidebar_toc if lvl == 1 and 0 <= p_idx < num_pages]
    if len(entries) < 2:
        entries = [(title, p_idx) for lvl, title, p_idx in sidebar_toc if lvl <= 2 and 0 <= p_idx < num_pages]

    deduped: list[tuple[str, int]] = []
    seen_starts: set[int] = set()
    for title, start_p in sorted(entries, key=lambda x: x[1]):
        if start_p not in seen_starts and title:
            seen_starts.add(start_p)
            deduped.append((title, start_p))

    page_groups: list[str] = [""] * num_pages
    if len(deduped) >= 2:
        if deduped[0][1] > 0:
            for p in range(0, deduped[0][1]):
                page_groups[p] = "Front Matter"
        for idx, (title, start_p) in enumerate(deduped):
            end_p = deduped[idx + 1][1] if idx + 1 < len(deduped) else num_pages
            for p in range(start_p, end_p):
                page_groups[p] = title
    else:
        for sec_idx, start_p in enumerate(range(0, num_pages, section_size), start=1):
            end_p = min(start_p + section_size, num_pages)
            label = (
                f"Section {sec_idx} (pp. {start_p + 1}–{end_p})"
                if end_p > start_p + 1
                else f"Section {sec_idx} (p. {start_p + 1})"
            )
            for p in range(start_p, end_p):
                page_groups[p] = label

    return [
        Chapter(
            chapter_id=p,
            title=f"Page {p + 1}",
            is_parsed=False,
            group_title=page_groups[p],
        )
        for p in range(num_pages)
    ]


def open_pdf_lazy(data: bytes, filename: str, book_id: str | None = None) -> Book:
    """Open a PDF with clean sidebar TOC & chapter grouping; pages are parsed on demand."""
    doc = pymupdf.open(stream=data, filetype="pdf")
    try:
        stem = Path(filename).stem
        title = ((doc.metadata or {}).get("title") or stem).strip() or stem
        if not book_id:
            book_id = hashlib.sha256(data).hexdigest()
        raw_toc = doc.get_toc(simple=True) or []
        num_pages = len(doc)
        sidebar_toc = build_sidebar_toc(doc, book_id, raw_toc)
        return Book(
            book_id=book_id,
            title=title,
            source_format="pdf",
            chapters=_build_pdf_chapter_groups(sidebar_toc, num_pages),
            toc=sidebar_toc,
            pdf_bytes=data,
        )
    finally:
        doc.close()


def _purge_page_media(book: Book, page_idx: int, keep_ids: set[str] | None = None) -> None:
    """Remove stale media entries (and their disk files) for a given PDF page."""
    kept = keep_ids or set()
    page_prefix = f"{book.book_id[:12]}-p{page_idx + 1}-"
    with _cache_write_lock:
        for old_id in [k for k in book.media if k.startswith(page_prefix) and k not in kept]:
            old_item = book.media.pop(old_id, None)
            if old_item is not None and old_item.disk_path is not None:
                old_item.disk_path.unlink(missing_ok=True)


def _extract_page_images(
    doc: pymupdf.Document,
    page: pymupdf.Page,
    book: Book,
    page_idx: int,
    *,
    page_text_len: int | None = None,
) -> tuple[list[tuple[str, str]], list[str], bool]:
    """Extract raster images AND vector diagrams from a PDF page, returning (items, hints, has_content)."""
    positioned: list[tuple[float, float, float, str]] = []
    raster_rects: list[pymupdf.Rect] = []
    seen_xrefs: set[int] = set()
    pic_counter = 0
    pw, ph = page.rect.width, page.rect.height
    page_area = max(1.0, pw * ph)
    if page_text_len is None:
        page_text_len = len(page.get_text("text").strip())

    def _store_image(kind: str, png_bytes: bytes, rect: pymupdf.Rect) -> None:
        nonlocal pic_counter
        img_hash = hashlib.sha1(png_bytes).hexdigest()[:8]
        media_id = f"{book.book_id[:12]}-p{page_idx + 1}-{kind}{pic_counter}-{img_hash}"
        pic_counter += 1
        with _cache_write_lock:
            book.media[media_id] = MediaItem(media_id=media_id, mime_type="image/png", data=png_bytes)
        positioned.append((rect.y0, rect.x0, rect.y1, media_id))

    # 1. Embedded raster images (only those actually drawn visibly on this page—ignores shared /Resources XObjects)
    for img_info in page.get_images(full=True):
        xref = img_info[0]
        smask = img_info[1] if len(img_info) > 1 else 0
        if xref in seen_xrefs:
            continue
        seen_xrefs.add(xref)
        if len(img_info) > 3 and (img_info[2] < 32 or img_info[3] < 32):
            continue
        rects = [
            r
            for r in page.get_image_rects(xref)
            if not (r & page.rect).is_empty and r.width >= 16 and r.height >= 16
        ]
        if not rects:
            continue
        img_rect = rects[0]
        if (img_rect.get_area() / page_area) > 0.72:
            clip_len = len(page.get_text("text", clip=img_rect).strip())
            if clip_len >= 120 or (page_text_len >= 80 and clip_len >= page_text_len * 0.55):
                continue
        try:
            pix = pymupdf.Pixmap(doc, xref)
            if smask > 0:
                mask_pix = pymupdf.Pixmap(doc, smask)
                pix = pymupdf.Pixmap(pix, mask_pix)
            if pix.width < 32 or pix.height < 32:
                continue
            if pix.n - pix.alpha >= 4:
                pix = pymupdf.Pixmap(pymupdf.csRGB, pix)
            png_bytes = pix.tobytes("png")
        except Exception:
            continue
        raster_rects.extend(rects)
        _store_image("img", png_bytes, img_rect)

    # 2. Vector diagrams / charts via PyMuPDF drawing clustering (skips rules, borders, and dense text boxes)
    try:
        drawings = page.get_drawings()
        clusters = page.cluster_drawings(drawings=drawings, x_tolerance=8, y_tolerance=8) if drawings else []
    except Exception:
        drawings = []
        clusters = []

    drawing_rects = [dr for d in drawings if (dr := d.get("rect")) is not None] if clusters else []
    for rect in clusters:
        if rect.width < 90 or rect.height < 70:
            continue
        if rect.width > pw * 0.90 and rect.height > ph * 0.85:
            continue
        # Skip clusters overlapping an already-extracted raster image.
        overlaps_raster = False
        for r in raster_rects:
            inter = rect & r
            if not inter.is_empty:
                inter_area = inter.get_area()
                min_area = min(rect.get_area(), r.get_area())
                if min_area > 0 and inter_area / min_area > 0.45:
                    overlaps_raster = True
                    break
        if overlaps_raster:
            continue
        # Require at least 6 vector paths to be a diagram/chart (filters out 1-4 path callout/code frames).
        x0, y0, x1, y1 = rect.x0 - 1, rect.y0 - 1, rect.x1 + 1, rect.y1 + 1
        path_count = 0
        for dr in drawing_rects:
            if dr.x1 >= x0 and dr.x0 <= x1 and dr.y1 >= y0 and dr.y0 <= y1:
                path_count += 1
                if path_count >= 6:
                    break
        if path_count < 6:
            continue
        # Skip prose/table boxes and page-spanning chapter openers (diagrams have sparse labels, not body text).
        clip_text = page.get_text("text", clip=rect).strip()
        clip_len = len(clip_text)
        rect_area = rect.get_area()
        area_ratio = rect_area / page_area
        if rect_area > 0 and (clip_len / rect_area) > 0.006:
            continue
        if area_ratio > 0.55 and clip_len >= 120:
            continue
        if page_text_len >= 80 and clip_len >= page_text_len * 0.55:
            continue
        try:
            pad_rect = (rect + (-4, -4, 4, 4)) & page.rect
            png_bytes = page.get_pixmap(dpi=150, clip=pad_rect, alpha=False).tobytes("png")
        except Exception:
            continue
        _store_image("vec", png_bytes, rect)

    positioned.sort(key=lambda t: (t[0], t[1]))
    _purge_page_media(book, page_idx, keep_ids={mid for _y0, _x0, _y1, mid in positioned})
    hints: list[str] = []
    safe_ph = max(1.0, ph)
    for idx, (y0, _x0, y1, _mid) in enumerate(positioned, start=1):
        p0 = max(0, min(100, round(y0 / safe_ph * 100)))
        p1 = max(p0, min(100, round(y1 / safe_ph * 100)))
        mid_pct = (p0 + p1) / 2
        band = "top" if mid_pct < 33 else ("bottom" if mid_pct > 66 else "middle")
        hints.append(f"Image {idx}: {band} ({p0}%–{p1}% down)")
    has_content = bool(positioned or page_text_len or drawings)
    return [("image", mid) for _y0, _x0, _y1, mid in positioned], hints, has_content


def _prepare_pdf_page(
    book: Book,
    page_idx: int,
    title: str,
    group_title: str,
    target_language: str,
) -> tuple[str, Chapter | None, bytes | None, list[tuple[str, str]], list[str], PageResolver | None]:
    """Classify a PDF page, run deterministic TOC/Index extraction when possible, or render for LLM.

    Runs in a worker thread while holding _pdf_doc_lock.
    Returns (mode, direct_chapter, page_jpg, img_items, img_hints, resolver) where mode is
    'direct' | 'toc' | 'index' | 'prose' | 'blank'.
    """
    with _pdf_doc_lock:
        doc = _get_cached_pdf_doc(book.book_id, pdf_bytes=book.pdf_bytes)
        if doc is None:
            raise RuntimeError("PDF data is missing for on-demand parsing")
        page = doc[page_idx]
        # Extract text spans once and reuse them for blank check, classification, TOC/Index extraction, and image filtering.
        spans = collect_page_spans(page)
        page_text_len = sum(len(s[4].strip()) for s in spans)
        if not spans and not page.get_images(full=True) and not page.get_drawings():
            _purge_page_media(book, page_idx)
            return "blank", None, None, [], [], None
        page_kind = classify_pdf_page(page, group_title, spans=spans)
        if page_kind in ("toc", "index"):
            _purge_page_media(book, page_idx)
            use_original = not target_language or target_language.lower() == "original"
            if use_original and spans:
                if page_kind == "toc":
                    heading, items = extract_toc_from_pdf_page(doc, page, book.book_id, outline_toc=book.toc, spans=spans)
                    if items:
                        return (
                            "direct",
                            render_toc_chapter(page_idx, title, group_title, heading, items),
                            None,
                            [],
                            [],
                            None,
                        )
                else:
                    heading, entries = extract_index_from_pdf_page(doc, page, book.book_id, spans=spans)
                    if entries:
                        return (
                            "direct",
                            render_index_chapter(page_idx, title, group_title, heading, entries),
                            None,
                            [],
                            [],
                            None,
                        )
                # Digital page with text layer yielded 0 TOC/Index entries (e.g. header-only separator page)
                return "blank", None, None, [], [], None
            resolver = build_page_resolver(doc, book.book_id)
            page_jpg = page.get_pixmap(dpi=PDF_RENDER_DPI, alpha=False).tobytes("jpeg", jpg_quality=85)
            return page_kind, None, page_jpg, [], [], resolver

        img_items, img_hints, has_content = _extract_page_images(doc, page, book, page_idx, page_text_len=page_text_len)
        if not has_content:
            return "blank", None, None, [], [], None
        page_jpg = page.get_pixmap(dpi=PDF_RENDER_DPI, alpha=False).tobytes("jpeg", jpg_quality=85)
        return "prose", None, page_jpg, img_items, img_hints, None


async def parse_pdf_page_async(
    book: Book,
    page_idx: int,
    llm_url: str = DEFAULT_LLM_URL,
    target_language: str = DEFAULT_LANGUAGE,
    llm_model: str = DEFAULT_LLM_MODEL,
    llm_api_key: str = DEFAULT_LLM_API_KEY,
) -> Chapter:
    """Parse a single PDF page (deterministic TOC/Index or multimodal LLM) and update the SHA-256 cache."""
    if not (0 <= page_idx < len(book.chapters)):
        raise IndexError(f"Page index {page_idx} out of range")

    async with _get_page_lock(book.book_id, page_idx):
        existing = book.chapters[page_idx]
        if existing.is_parsed:
            return existing

        mode, direct_chapter, page_jpg, img_items, img_hints, resolver = await asyncio.to_thread(
            _prepare_pdf_page,
            book,
            page_idx,
            existing.title,
            existing.group_title,
            target_language,
        )
        chapter: Chapter | None = direct_chapter if mode == "direct" else None
        if chapter is None and mode in ("toc", "index") and page_jpg is not None:
            raw_structured = await _llm_parse_structured_page_async(
                page_jpg,
                mode,
                llm_url=llm_url,
                target_language=target_language,
                llm_model=llm_model,
                llm_api_key=llm_api_key,
            )
            if mode == "toc":
                heading, items = parse_toc_llm_output(raw_structured, resolver)
                if items:
                    chapter = render_toc_chapter(page_idx, existing.title, existing.group_title, heading, items)
            else:
                heading, entries = parse_index_llm_output(raw_structured, resolver)
                if entries:
                    chapter = render_index_chapter(page_idx, existing.title, existing.group_title, heading, entries)

        if chapter is None:
            md_text = (
                ""
                if page_jpg is None
                else await _llm_parse_page_async(
                    page_jpg,
                    llm_url=llm_url,
                    target_language=target_language,
                    num_images=len(img_items),
                    img_hints=img_hints,
                    llm_model=llm_model,
                    llm_api_key=llm_api_key,
                )
            )
            header_title = (
                f"{existing.group_title} · {existing.title}"
                if existing.group_title and existing.group_title != existing.title
                else existing.title
            )
            chapter = await asyncio.to_thread(
                _build_chapter_from_markdown,
                page_idx,
                header_title,
                md_text,
                img_items,
            )
            chapter.title = existing.title
            chapter.group_title = existing.group_title

        book.chapters[page_idx] = chapter
        schedule_save_cached_book(book, target_language)
        return chapter


def _prepare_epub_soup(
    html_bytes: bytes,
    item_href: str,
    href_to_media_id: dict[str, str],
) -> tuple[str | None, BeautifulSoup, object, bool]:
    """Sanitize EPUB chapter HTML while preserving rich formatting (bold, italic, code, lists, tables, figures)."""
    soup = BeautifulSoup(html_bytes, "html.parser")
    for tag in soup(list(_EPUB_DROP_TAGS)):
        tag.decompose()

    heading_title: str | None = None
    for h_tag in ("h1", "h2", "h3"):
        found = soup.find(h_tag)
        if found:
            text = _normalize_whitespace(found.get_text(" ", strip=True))
            if text:
                heading_title = text
                break

    base_dir = posixpath.dirname(item_href)

    def _resolve_img(src: str | None) -> str | None:
        if not src:
            return None
        clean_src = src.split("#")[0].split("?")[0]
        joined = posixpath.normpath(posixpath.join(base_dir, clean_src)) if base_dir else posixpath.normpath(clean_src)
        return (
            href_to_media_id.get(joined)
            or href_to_media_id.get(clean_src.lstrip("./"))
            or href_to_media_id.get(os.path.basename(clean_src))
        )

    body = soup.body or soup
    has_media = False
    for img in list(body.find_all(["img", "image"])):
        src = img.get("src") or img.get("xlink:href") or img.get("href")
        mid = _resolve_img(src)
        if not mid:
            img.decompose()
            continue
        has_media = True
        new_img = soup.new_tag(
            "img",
            src=f"/api/media/{mid}",
            alt=str(img.get("alt") or "Book figure"),
            loading="lazy",
        )
        if img.find_parent("figure"):
            img.replace_with(new_img)
        else:
            fig = soup.new_tag("figure", attrs={"class": "reader-figure"})
            fig.append(new_img)
            svg_parent = img.find_parent("svg")
            (svg_parent or img).replace_with(fig)

    for tag in body.find_all(True):
        if tag.name == "figure":
            tag["class"] = ["reader-figure"]
            for attr in list(tag.attrs):
                if attr != "class":
                    del tag.attrs[attr]
            continue
        if tag.name == "code":
            # Keep language-* class for syntax highlighting, drop publisher layout classes.
            langs = [c for c in (tag.get("class") or []) if c.startswith("language-")]
            tag.attrs = {"class": langs} if langs else {}
            continue
        for attr in list(tag.attrs):
            if attr in _EPUB_STRIP_ATTRS or attr.startswith("on") or attr.startswith("epub:"):
                del tag.attrs[attr]

    # Convert leaf <div> blocks containing bare prose (common in older EPUBs) into <p> so TTS wraps them.
    for div in body.find_all("div"):
        if not div.find(_BLOCK_TAGS) and not div.find(["pre", "figure", "table", "ul", "ol", "div"]):
            if _normalize_whitespace(div.get_text(" ", strip=True)):
                div.name = "p"

    has_content = has_media or bool(_normalize_whitespace(body.get_text(" ", strip=True)))
    return heading_title, soup, body, has_content


def parse_epub(path: str | Path, book_id: str | None = None) -> Book:
    """Parse an EPUB file into a normalized Book, preserving inline images."""
    path = Path(path)
    eb = epub.read_epub(str(path), options={"ignore_ncx": True})

    dc_title = eb.get_metadata("DC", "title")
    title = dc_title[0][0].strip() if dc_title and dc_title[0] else path.stem

    if not book_id:
        book_id = hashlib.sha256(path.read_bytes()).hexdigest()

    media: dict[str, MediaItem] = {}
    href_to_media_id: dict[str, str] = {}
    cover_candidate: tuple[bytes, str] | None = None
    first_image: tuple[bytes, str] | None = None
    for idx, img_item in enumerate(eb.get_items_of_type(ebooklib.ITEM_IMAGE)):
        name = img_item.get_name()
        mime, _ = mimetypes.guess_type(name)
        mime = mime or "image/png"
        img_bytes = img_item.get_content()
        media_id = f"{book_id[:12]}-epub-img{idx}"
        media[media_id] = MediaItem(
            media_id=media_id,
            mime_type=mime,
            data=img_bytes,
        )
        ext = Path(name).suffix.lstrip(".").lower() or "png"
        if first_image is None and len(img_bytes) > 2048:
            first_image = (img_bytes, ext)
        if cover_candidate is None and "cover" in name.lower() and len(img_bytes) > 2048:
            cover_candidate = (img_bytes, ext)
        norm_name = posixpath.normpath(name)
        href_to_media_id[norm_name] = media_id
        href_to_media_id[os.path.basename(norm_name)] = media_id

    for cov_item in eb.get_items_of_type(ebooklib.ITEM_COVER):
        cov_bytes = cov_item.get_content()
        if cov_bytes:
            cov_ext = Path(cov_item.get_name()).suffix.lstrip(".").lower() or "jpg"
            cover_candidate = (cov_bytes, cov_ext)
            break
    chosen_cover = cover_candidate or first_image
    if chosen_cover is not None:
        _save_cover_from_image_bytes(book_id, chosen_cover[0], chosen_cover[1])

    toc_titles: dict[str, str] = {}

    def _walk_toc(items: object) -> None:
        if isinstance(items, (list, tuple)):
            for item in items:
                _walk_toc(item)
        elif hasattr(items, "href") and hasattr(items, "title"):
            href = str(items.href).split("#")[0]
            if href and items.title:
                toc_titles[href] = str(items.title).strip()

    _walk_toc(eb.toc)

    ordered_items: list[epub.EpubItem] = []
    seen_ids: set[str] = set()
    for item_id, _linear in eb.spine:
        item = eb.get_item_with_id(item_id)
        if item is not None and item.get_type() == ebooklib.ITEM_DOCUMENT:
            ordered_items.append(item)
            seen_ids.add(item_id)

    for item in eb.get_items_of_type(ebooklib.ITEM_DOCUMENT):
        if item.get_id() not in seen_ids:
            ordered_items.append(item)

    chapters: list[Chapter] = []
    chapter_id = 0
    for item in ordered_items:
        item_name = item.get_name()
        heading_title, soup, body, has_content = _prepare_epub_soup(
            item.get_content(), item_name, href_to_media_id
        )
        if not has_content:
            continue

        chap_title = (
            toc_titles.get(item_name)
            or toc_titles.get(os.path.basename(item_name))
            or heading_title
            or f"Chapter {chapter_id + 1}"
        )
        # Avoid repeating the chapter title if the EPUB already starts with a matching heading.
        first_h = body.find(["h1", "h2"])
        include_header = not (
            first_h is not None
            and _normalize_whitespace(first_h.get_text(" ", strip=True)).lower() == chap_title.lower()
        )
        chapter = _wrap_soup_to_chapter(chapter_id, chap_title, soup, include_header=include_header, root=body)
        if chapter.sentences or chapter.rendered_html.strip():
            chapters.append(chapter)
            chapter_id += 1

    return Book(
        book_id=book_id,
        title=title,
        source_format="epub",
        chapters=chapters,
        media=media,
    )


def parse_book_bytes(
    data: bytes,
    filename: str,
    target_language: str = DEFAULT_LANGUAGE,
) -> tuple[Book, bool]:
    """Load a .pdf or .epub from SHA-256 cache if available, otherwise parse and cache it.

    Returns (book, from_cache). PDFs persist source.pdf on disk and avoid holding raw bytes in RAM.
    """
    suffix = Path(filename).suffix.lower()
    if suffix not in (".pdf", ".epub"):
        raise ValueError(f"Unsupported file format: {suffix}. Please upload a .pdf or .epub file.")

    sha256_hex = hashlib.sha256(data).hexdigest()
    cache_lang = target_language if suffix == ".pdf" else "Original"
    cached = load_cached_book(sha256_hex, target_language=cache_lang)
    if cached is not None:
        return cached, True

    if suffix == ".pdf":
        book = open_pdf_lazy(data, filename, book_id=sha256_hex)
        if book.chapters:
            _atomic_write_bytes(book_source_pdf_path(sha256_hex), data)
            _save_cover_from_image_bytes(sha256_hex, data, "pdf")
            book.pdf_bytes = None
            save_cached_book(book, target_language=cache_lang)
        return book, False

    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(data)
        tmp_path = Path(tmp.name)

    try:
        book = parse_epub(tmp_path, book_id=sha256_hex)
        if book.title == tmp_path.stem:
            book.title = Path(filename).stem
        save_cached_book(book)
        return book, False
    finally:
        tmp_path.unlink(missing_ok=True)
