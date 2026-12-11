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

from models import CACHE_BOOKS_DIR, Book, Chapter, MediaItem, Sentence, Word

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
    """Write a tiny meta.json sidecar so the Library landing page loads in milliseconds."""
    _atomic_write_json(
        book_cache_dir(book.book_id) / "meta.json",
        {
            "book_id": book.book_id,
            "title": book.title,
            "source_format": book.source_format,
            "total_chapters": len(book.chapters),
            "parsed_chapters": sum(1 for c in book.chapters if c.is_parsed),
            "updated_at": time.time(),
        },
    )


def save_cached_book(book: Book, target_language: str = DEFAULT_LANGUAGE) -> Path:
    """Persist a parsed Book to ~/.cache/minreader/books/{sha256}/{lang}.json (thread-safe atomic write)."""
    with _cache_write_lock:
        dest = book_cache_path(book.book_id, target_language=target_language)
        _atomic_write_json(dest, book.to_dict(media_dir=book_media_dir(book.book_id)))
        _write_book_meta(book)
        return dest


def render_pdf_page_image(book_id: str, page_idx: int, dpi: int = 150) -> bytes | None:
    """Render a single page from a cached book's source.pdf to JPEG (reuses PyMuPDF handle + 32-page LRU)."""
    if not book_id or "/" in book_id or "\\" in book_id or ".." in book_id or page_idx < 0:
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
        entries.append(meta)
    entries.sort(key=lambda m: float(m.get("updated_at") or 0), reverse=True)
    return entries


def delete_cached_book(sha256_hex: str) -> None:
    """Cancel any pending debounced saves and remove a cached book directory completely."""
    if not sha256_hex or "/" in sha256_hex or "\\" in sha256_hex or ".." in sha256_hex:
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
_DOT_LEADER_RE = re.compile(r"(?:\.\s+){2,}\.?|\.{4,}")
_DOUBLE_BULLET_RE = re.compile(r"^([ \t]*)[-*+][ \t]+[-*+][ \t]+")
_TOC_LINE_RE = re.compile(
    r"^([ \t]*)(?![#>*`|\-+]|\d+\.)(.+?)\s*(?:—|–|-|•|·)\s*(\d+|[ivxlcdm]{1,6})\s*$",
    re.IGNORECASE,
)
_DISPLAY_MATH_RE = re.compile(r"\$\$(.+?)\$\$", re.DOTALL)
_INLINE_MATH_RE = re.compile(r"(?<!\\)(?<!\$)\$(?!\s)([^\n$`]+?)(?<!\s)\$(?!\$|\d)")
_CURRENCY_RE = re.compile(r"^\d[\d,.\s]*(?:[kKmMbB]|USD|EUR|GBP)?$")
_CAPTION_PREFIX_RE = re.compile(r"^(?:figure|fig\.|table|listing|diagram)\s+\d", re.IGNORECASE)
_CALLOUT_PREFIX_RE = re.compile(
    r"^(note|tip|hint|warning|caution|important|try it yourself|exercises?|practice|\d+-\d+\.?)\b",
    re.IGNORECASE,
)
_EXERCISE_HEADING_RE = re.compile(r"^(?:try it yourself|exercises?)\s*:?$", re.IGNORECASE)
_TOC_ITEM_SEP_RE = re.compile(r"\s*[—–\-•·|]\s*(\d{1,4}|[ivxlcdm]{1,6})\s*$", re.IGNORECASE)
_TOC_ITEM_LOOSE_RE = re.compile(r"(?:\s*[—–\-•·|.]+\s*|\s+)(\d{1,4}|[ivxlcdm]{1,6})\s*$", re.IGNORECASE)
_ROMAN_VALS = {"i": 1, "v": 5, "x": 10, "l": 50, "c": 100, "d": 500, "m": 1000}


def _parse_page_token(tok: str) -> int | None:
    if tok.isdigit():
        return int(tok)
    s = tok.lower()
    if not s or any(ch not in _ROMAN_VALS for ch in s):
        return None
    total = 0
    prev = 0
    for ch in reversed(s):
        v = _ROMAN_VALS[ch]
        total = total - v if v < prev else total + v
        prev = v
    return total if 1 <= total <= 200 else None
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

    # Format Table of Contents lists with print-style dotted leaders and right-aligned page numbers.
    def _find_last_text(nodes: list[object]) -> NavigableString | None:
        for node in reversed(nodes):
            if isinstance(node, NavigableString):
                if str(node).strip():
                    return node
            elif hasattr(node, "contents"):
                found = _find_last_text(node.contents)
                if found is not None:
                    return found
        return None

    top_uls = [ul for ul in soup.find_all("ul") if not ul.find_parent("ul")]
    ul_candidates: list[tuple[object, int, list[tuple[object, NavigableString, re.Match, object | None, int]], bool]] = []
    for ul in top_uls:
        all_lis = ul.find_all("li")
        if not all_lis:
            continue
        sep_matches = 0
        loose_items: list[tuple[object, NavigableString, re.Match, object | None, int]] = []
        for li in all_lis:
            non_ws = _non_ws_children(li)
            p_wrapper = non_ws[0] if non_ws and getattr(non_ws[0], "name", None) == "p" else None
            inline_nodes: list[object] = (
                list(p_wrapper.contents)
                if p_wrapper is not None
                else [c for c in li.children if getattr(c, "name", None) not in ("ul", "ol")]
            )
            last_txt = _find_last_text(inline_nodes)
            if last_txt is None:
                continue
            src = str(last_txt)
            m_sep = _TOC_ITEM_SEP_RE.search(src)
            m = m_sep or _TOC_ITEM_LOOSE_RE.search(src)
            if not m or (m.start() == 0 and len(inline_nodes) <= 1):
                continue
            p_val = _parse_page_token(m.group(1))
            if p_val is None:
                continue
            if m_sep is not None:
                sep_matches += 1
            loose_items.append((li, last_txt, m, p_wrapper, p_val))

        is_toc = len(all_lis) >= 2 and (sep_matches / len(all_lis) >= 0.6)
        if not is_toc and len(loose_items) >= 4 and (len(loose_items) / len(all_lis) >= 0.75):
            nums = [item[4] for item in loose_items]
            non_dec = sum(1 for a, b in zip(nums, nums[1:]) if a <= b)
            avg_label = sum(
                max(0, len(_normalize_whitespace(item[0].get_text(" ", strip=True))) - len(item[2].group(0)))
                for item in loose_items
            ) / len(loose_items)
            if non_dec >= (len(nums) - 1) * 0.8 and max(nums) > min(nums) and avg_label >= 8:
                is_toc = True
        ul_candidates.append((ul, len(all_lis), loose_items, is_toc))

    page_has_toc = any(c[3] for c in ul_candidates)
    for ul, n_lis, loose_items, is_toc in ul_candidates:
        # Also format 1-item TOC continuations (e.g. first/last item before a page break) on TOC pages.
        if not is_toc and page_has_toc and n_lis == 1 and len(loose_items) == 1:
            is_toc = True
        if is_toc:
            existing_ul_cls = list(ul.get("class") or [])
            if "reader-toc" not in existing_ul_cls:
                ul["class"] = existing_ul_cls + ["reader-toc"]
            for li, last_txt, m, p_wrapper, _p_val in loose_items:
                page_num = m.group(1)
                prefix_text = str(last_txt)[: m.start()].rstrip(" .")
                if prefix_text:
                    last_txt.replace_with(NavigableString(prefix_text))
                else:
                    last_txt.extract()
                direct_inline = (
                    list(p_wrapper.contents)
                    if p_wrapper is not None
                    else [c for c in list(li.children) if getattr(c, "name", None) not in ("ul", "ol")]
                )
                entry_span = soup.new_tag("span", attrs={"class": "toc-entry"})
                label_span = soup.new_tag("span", attrs={"class": "toc-label"})
                for node in direct_inline:
                    label_span.append(node.extract())
                leader_span = soup.new_tag("span", attrs={"class": "toc-leader", "aria-hidden": "true"})
                page_span = soup.new_tag("span", attrs={"class": "toc-page"})
                page_span.string = page_num
                entry_span.append(label_span)
                entry_span.append(leader_span)
                entry_span.append(page_span)
                if p_wrapper is not None:
                    p_wrapper.replace_with(entry_span)
                else:
                    li.insert(0, entry_span)
            # Also right-align trailing page numbers on TOC headings adjacent (above or below) this TOC list.
            def _align_toc_heading(el) -> None:
                h_txt = _find_last_text(list(el.contents))
                if h_txt is None:
                    return
                hm = _TOC_ITEM_SEP_RE.search(str(h_txt)) or _TOC_ITEM_LOOSE_RE.search(str(h_txt))
                if not hm or hm.start() == 0 or _parse_page_token(hm.group(1)) is None:
                    return
                h_page = hm.group(1)
                h_prefix = str(h_txt)[: hm.start()].rstrip(" .")
                if h_prefix:
                    h_txt.replace_with(NavigableString(h_prefix))
                else:
                    h_txt.extract()
                h_cls = list(el.get("class") or [])
                if "toc-heading" not in h_cls:
                    el["class"] = h_cls + ["toc-heading"]
                h_entry = soup.new_tag("span", attrs={"class": "toc-entry"})
                h_label = soup.new_tag("span", attrs={"class": "toc-label"})
                for node in list(el.contents):
                    h_label.append(node.extract())
                h_p = soup.new_tag("span", attrs={"class": "toc-page"})
                h_p.string = h_page
                h_entry.append(h_label)
                h_entry.append(h_p)
                el.append(h_entry)

            for walk_fn in ("find_previous_sibling", "find_next_sibling"):
                sib = getattr(ul, walk_fn)()
                while sib is not None and getattr(sib, "name", None) in ("h1", "h2", "h3"):
                    if "toc-heading" not in (sib.get("class") or ()):
                        _align_toc_heading(sib)
                    sib = getattr(sib, walk_fn)()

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


def _wrap_soup_to_chapter(
    chapter_id: int,
    title: str,
    soup: BeautifulSoup,
    include_header: bool = True,
    root: object | None = None,
) -> Chapter:
    """Wrap readable words in clickable spans while skipping code/math blocks and building TTS sentences."""
    target = root if root is not None else soup
    _decorate_soup(target)

    sentences: list[Sentence] = []
    word_id = 0
    sentence_id = 0
    para_idx = 0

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
            words = [
                Word(word_id=word_id + i, sentence_id=sentence_id, text=tok)
                for i, tok in enumerate(tokens)
            ]
            word_id += len(words)
            sentences.append(
                Sentence(
                    sentence_id=sentence_id,
                    chapter_id=chapter_id,
                    text=" ".join(tokens),
                    words=words,
                    paragraph_index=para_idx,
                )
            )
            sentence_id += 1
        para_idx += 1

        wid_cursor = block_word_start
        for text_node in direct_nodes:
            src = str(text_node)
            if not src.strip():
                continue
            parts: list[NavigableString | object] = []
            last = 0
            for m in _WORD_TOKEN_RE.finditer(src):
                if m.start() > last:
                    parts.append(NavigableString(src[last : m.start()]))
                tok = m.group(0)
                if wid_cursor < word_id:
                    span = soup.new_tag("span", id=f"w{chapter_id}-{wid_cursor}", attrs={"class": "w"})
                    wid_cursor += 1
                    span.string = tok
                    parts.append(span)
                else:
                    parts.append(NavigableString(tok))
                last = m.end()
            if last < len(src):
                parts.append(NavigableString(src[last:]))
            text_node.replace_with(*parts)

    header_html = f'<h1 class="reader-chapter-title">{html.escape(title)}</h1>\n' if include_header else ""
    body_html = "".join(str(c) for c in target.contents) if root is not None else str(soup)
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
        elif not in_fence:
            fixed_ln = _DOUBLE_BULLET_RE.sub(lambda m: m.group(1) + "  - ", ln)
            fixed_lines.append(_DOT_LEADER_RE.sub(" — ", fixed_ln))
        else:
            fixed_lines.append(ln)
    # Convert runs of 2+ un-bulleted Table of Contents lines ("Topic — 49") into a Markdown list
    # so markdown2 doesn't collapse single newlines into one giant wall-of-text paragraph.
    toc_fixed: list[str] = []
    in_fence = False
    i = 0
    n_lines = len(fixed_lines)
    while i < n_lines:
        ln = fixed_lines[i]
        if ln.strip().startswith("```"):
            in_fence = not in_fence
            toc_fixed.append(ln)
            i += 1
            continue
        first_m = None if in_fence else _TOC_LINE_RE.match(ln)
        if first_m is not None:
            run_matches: list[re.Match] = [first_m]
            run_end = i + 1
            while run_end < n_lines and not fixed_lines[run_end].strip().startswith("```"):
                nxt_m = _TOC_LINE_RE.match(fixed_lines[run_end])
                if nxt_m is None:
                    break
                run_matches.append(nxt_m)
                run_end += 1
            if len(run_matches) >= 2:
                if toc_fixed and toc_fixed[-1].strip() != "":
                    toc_fixed.append("")
                min_indent = min(len(m.group(1).expandtabs(2)) for m in run_matches)
                for m in run_matches:
                    indent_len = len(m.group(1).expandtabs(2))
                    prefix = "  - " if indent_len > min_indent else "- "
                    toc_fixed.append(f"{prefix}{m.group(2).strip()} — {m.group(3)}")
                if run_end < n_lines and fixed_lines[run_end].strip() != "":
                    toc_fixed.append("")
                i = run_end
                continue
        toc_fixed.append(ln)
        i += 1
    cleaned_md = "\n".join(toc_fixed)

    img_iter = iter(img_items)

    def _replace_figure(_match: re.Match) -> str:
        nxt = next(img_iter, None)
        if nxt is None:
            return ""
        _kind, media_id = nxt
        return (
            f'\n\n<figure class="reader-figure">'
            f'<img src="/api/media/{html.escape(media_id)}" alt="Document figure" loading="lazy" />'
            f"</figure>\n\n"
        )

    md_with_figs = _FIGURE_MARKER_RE.sub(_replace_figure, cleaned_md)
    leftovers = "".join(
        f'\n\n<figure class="reader-figure">'
        f'<img src="/api/media/{html.escape(mid)}" alt="Document figure" loading="lazy" />'
        f"</figure>\n"
        for _k, mid in img_iter
    )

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
        "- For Tables of Contents or Indexes, format each entry as a Markdown bullet list item (nested for sub-items) with the page number separated by an em dash (e.g. `- Topic Name — 49`), omitting dot leaders.\n"
        "- Omit running page headers, footers (such as section names or roman/arabic page numbers in the top/bottom margin), standalone page numbers, and dot-leaders.\n"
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

    b64_img = base64.b64encode(page_jpg).decode("ascii")
    payload: dict = {
        "messages": [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": user_text},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{b64_img}"},
                    },
                ],
            },
        ],
        "temperature": 0.1,
        "frequency_penalty": 0.2,
        "max_tokens": 4096,
    }
    return await _post_chat_completion_async(llm_url, payload, llm_model=llm_model, llm_api_key=llm_api_key)


async def explain_selection_async(
    selection: str,
    context: str = "",
    llm_url: str = DEFAULT_LLM_URL,
    target_language: str = DEFAULT_LANGUAGE,
    llm_model: str = DEFAULT_LLM_MODEL,
    llm_api_key: str = DEFAULT_LLM_API_KEY,
) -> str:
    """Ask the configured OpenAI-compatible LLM to define a word or explain a selected passage."""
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

    payload: dict = {
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are a concise reading assistant. Output ONLY the final definition or explanation "
                    "in clean Markdown—never show reasoning steps, scratchpad notes, or a 'Thinking Process' section."
                ),
            },
            {"role": "user", "content": user_msg},
        ],
        "temperature": 0.2,
        "max_tokens": 2048,
    }
    raw_md = await _post_chat_completion_async(
        llm_url,
        payload,
        llm_model=llm_model,
        llm_api_key=llm_api_key,
        error_prefix="Lookup failed",
    )
    if not raw_md:
        return "<p>No response returned.</p>"
    return markdown2.markdown(raw_md, extras=["fenced-code-blocks"])


def _extract_pdf_toc(doc: pymupdf.Document) -> list[tuple[int, str, int]]:
    """Extract a clean 2-level (level 1..2, title, 0-based page_idx) outline, deduplicating same-page sub-entries."""
    num_pages = len(doc)
    raw = doc.get_toc(simple=True) or []
    valid = [
        (int(lvl), _normalize_whitespace(str(title)), int(page) - 1)
        for lvl, title, page in raw
        if title and 1 <= int(page) <= num_pages
    ]
    if not valid:
        return []
    min_lvl = min(lvl for lvl, _, _ in valid)
    out: list[tuple[int, str, int]] = []
    last_child_page: int | None = None
    for lvl, title, page_idx in valid:
        if not title:
            continue
        norm_lvl = lvl - min_lvl + 1
        if norm_lvl > 2:
            continue
        if norm_lvl == 1:
            if out and out[-1][0] == 1 and out[-1][1] == title and out[-1][2] == page_idx:
                continue
            out.append((1, title, page_idx))
            last_child_page = None
        else:
            if last_child_page == page_idx:
                continue
            out.append((2, title, page_idx))
            last_child_page = page_idx
    return out


def _build_pdf_chapter_groups(doc: pymupdf.Document, section_size: int | None = None) -> list[Chapter]:
    """Create per-page PDF entries tagged with their parent Chapter (from TOC) or scaled page Section."""
    num_pages = len(doc)
    if num_pages == 0:
        return []
    if section_size is None:
        section_size = 10 if num_pages <= 150 else (20 if num_pages <= 400 else 25)

    toc = doc.get_toc(simple=True) or []
    level1 = [(title.strip(), page - 1) for lvl, title, page in toc if lvl == 1 and 1 <= page <= num_pages]
    entries = level1
    if len(entries) < 2:
        entries = [(title.strip(), page - 1) for lvl, title, page in toc if lvl <= 2 and 1 <= page <= num_pages]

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
    """Open a PDF with chapter grouping; chapters are parsed on demand via llama.cpp."""
    doc = pymupdf.open(stream=data, filetype="pdf")
    try:
        stem = Path(filename).stem
        title = ((doc.metadata or {}).get("title") or stem).strip() or stem
        if not book_id:
            book_id = hashlib.sha256(data).hexdigest()
        chapters = _build_pdf_chapter_groups(doc)
        toc = _extract_pdf_toc(doc)
        return Book(
            book_id=book_id,
            title=title,
            source_format="pdf",
            chapters=chapters,
            toc=toc,
            pdf_bytes=data,
        )
    finally:
        doc.close()


def _extract_page_images(
    doc: pymupdf.Document,
    page: pymupdf.Page,
    book: Book,
    page_idx: int,
) -> tuple[list[tuple[str, str]], list[str], bool]:
    """Extract raster images AND vector diagrams from a PDF page, returning (items, hints, has_content)."""
    positioned: list[tuple[float, float, float, str]] = []
    raster_rects: list[pymupdf.Rect] = []
    seen_xrefs: set[int] = set()
    pic_counter = 0
    pw, ph = page.rect.width, page.rect.height
    page_area = max(1.0, pw * ph)
    page_text_len = len(page.get_text("text").strip())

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
        y0 = img_rect.y0
        y1 = img_rect.y1
        x0 = img_rect.x0
        img_hash = hashlib.sha1(png_bytes).hexdigest()[:8]
        media_id = f"{book.book_id[:12]}-p{page_idx + 1}-img{pic_counter}-{img_hash}"
        pic_counter += 1
        with _cache_write_lock:
            book.media[media_id] = MediaItem(
                media_id=media_id,
                mime_type="image/png",
                data=png_bytes,
                alt=f"Page {page_idx + 1} figure {pic_counter}",
            )
        positioned.append((y0, x0, y1, media_id))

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
        vec_hash = hashlib.sha1(png_bytes).hexdigest()[:8]
        media_id = f"{book.book_id[:12]}-p{page_idx + 1}-vec{pic_counter}-{vec_hash}"
        pic_counter += 1
        with _cache_write_lock:
            book.media[media_id] = MediaItem(
                media_id=media_id,
                mime_type="image/png",
                data=png_bytes,
                alt=f"Page {page_idx + 1} diagram {pic_counter}",
            )
        positioned.append((rect.y0, rect.x0, rect.y1, media_id))

    positioned.sort(key=lambda t: (t[0], t[1]))
    kept_ids = {mid for _y0, _x0, _y1, mid in positioned}
    page_prefix = f"{book.book_id[:12]}-p{page_idx + 1}-"
    with _cache_write_lock:
        for old_id in [k for k in book.media if k.startswith(page_prefix) and k not in kept_ids]:
            old_item = book.media.pop(old_id, None)
            if old_item is not None and old_item.disk_path is not None:
                old_item.disk_path.unlink(missing_ok=True)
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


def _render_and_extract_page(book: Book, page_idx: int) -> tuple[bytes | None, list[tuple[str, str]], list[str]]:
    """Render a PDF page to JPEG (at PDF_RENDER_DPI) and extract its embedded images (runs in worker thread).

    Reuses the cached PyMuPDF Document handle and returns (None, [], []) for completely blank pages.
    """
    with _pdf_doc_lock:
        doc = _get_cached_pdf_doc(book.book_id, pdf_bytes=book.pdf_bytes)
        if doc is None:
            raise RuntimeError("PDF data is missing for on-demand parsing")
        page = doc[page_idx]
        img_items, img_hints, has_content = _extract_page_images(doc, page, book, page_idx)
        if not has_content:
            return None, [], []
        page_jpg = page.get_pixmap(dpi=PDF_RENDER_DPI, alpha=False).tobytes("jpeg", jpg_quality=85)
        return page_jpg, img_items, img_hints


async def parse_pdf_page_async(
    book: Book,
    page_idx: int,
    llm_url: str = DEFAULT_LLM_URL,
    target_language: str = DEFAULT_LANGUAGE,
    llm_model: str = DEFAULT_LLM_MODEL,
    llm_api_key: str = DEFAULT_LLM_API_KEY,
) -> Chapter:
    """Parse a single PDF page asynchronously via httpx.AsyncClient and update the SHA-256 cache."""
    if not (0 <= page_idx < len(book.chapters)):
        raise IndexError(f"Page index {page_idx} out of range")

    async with _get_page_lock(book.book_id, page_idx):
        existing = book.chapters[page_idx]
        if existing.is_parsed:
            return existing

        page_jpg, img_items, img_hints = await asyncio.to_thread(_render_and_extract_page, book, page_idx)
        if page_jpg is None:
            md_text = ""
        else:
            md_text = await _llm_parse_page_async(
                page_jpg,
                llm_url=llm_url,
                target_language=target_language,
                num_images=len(img_items),
                img_hints=img_hints,
                llm_model=llm_model,
                llm_api_key=llm_api_key,
            )
        chapter = await asyncio.to_thread(
            _build_chapter_from_markdown,
            page_idx,
            existing.title,
            md_text,
            img_items,
        )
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
    for idx, img_item in enumerate(eb.get_items_of_type(ebooklib.ITEM_IMAGE)):
        name = img_item.get_name()
        mime, _ = mimetypes.guess_type(name)
        mime = mime or "image/png"
        media_id = f"{book_id[:12]}-epub-img{idx}"
        media[media_id] = MediaItem(
            media_id=media_id,
            mime_type=mime,
            data=img_item.get_content(),
            alt=os.path.basename(name),
        )
        norm_name = posixpath.normpath(name)
        href_to_media_id[norm_name] = media_id
        href_to_media_id[os.path.basename(norm_name)] = media_id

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
