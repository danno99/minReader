"""Document parser: PDF (deterministic TOC/Index + multimodal LLM + PyMuPDF images) and EPUB (ebooklib)."""

from __future__ import annotations

import asyncio
import hashlib
import html
import logging
import mimetypes
import os
import posixpath
import re
import tempfile
import time
from pathlib import Path

import ebooklib
import markdown2
import pymupdf
from bs4 import BeautifulSoup, NavigableString
from ebooklib import epub

from config import (
    DEFAULT_LANGUAGE,
    DEFAULT_LLM_API_KEY,
    DEFAULT_LLM_MODEL,
    DEFAULT_LLM_URL,
    PDF_RENDER_DPI,
    chapter_divider_label,
)
from llm import llm_parse_page_async, llm_parse_structured_page_async
from models import Book, Chapter, MediaItem, Sentence
from storage import (
    atomic_write_bytes,
    book_source_pdf_path,
    cache_write_lock,
    get_cached_pdf_doc,
    get_page_lock,
    load_cached_book,
    pdf_doc_lock,
    save_cached_book,
    save_cover_from_image_bytes,
    schedule_save_cached_book,
)
from structured_pages import (
    PageResolver,
    build_page_resolver,
    build_sidebar_toc,
    classify_pdf_page,
    collect_page_spans,
    extract_index_from_pdf_page,
    extract_toc_from_pdf_page,
    parse_index_llm_output,
    parse_toc_llm_output,
    render_index_chapter,
    render_toc_chapter,
)

logger = logging.getLogger(__name__)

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
_WORD_SLOT_RE = re.compile(r"\x00W(\d+)\x00")
_FENCE_SPLIT_RE = re.compile(r"(```.*?```)", re.DOTALL)
_INLINE_CODE_SPLIT_RE = re.compile(r"(`[^`\n]+`)")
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

        for sub in _SUB_SENTENCE_SPLIT_RE.split(part):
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
    for a in soup.find_all("a"):
        href = str(a.get("href") or "").strip()
        if href.startswith(("http://", "https://")):
            a["target"] = "_blank"
            a["rel"] = "noopener noreferrer"
        else:
            a.unwrap()

    for pre in soup.find_all("pre"):
        code = pre.find("code")
        if code:
            for cls in code.get("class") or []:
                lang = cls[9:] if cls.startswith("language-") else cls
                if lang and lang not in ("codehilite", "highlight") and lang.replace("-", "").replace("+", "").isalnum():
                    pre["data-lang"] = lang.lower()
                    break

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

    segments = _FENCE_SPLIT_RE.split(md)
    out_segments: list[str] = []
    for idx, seg in enumerate(segments):
        if idx % 2 == 1:
            out_segments.append(seg)
            continue
        seg = _DISPLAY_MATH_RE.sub(lambda m: _stash(m.group(1).strip(), True), seg)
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
        Chapter(chapter_id=p, title=f"Page {p + 1}", is_parsed=False, group_title=page_groups[p])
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
    with cache_write_lock:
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
        with cache_write_lock:
            book.media[media_id] = MediaItem(media_id=media_id, mime_type="image/png", data=png_bytes)
        positioned.append((rect.y0, rect.x0, rect.y1, media_id))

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
        overlaps_raster = False
        for r in raster_rects:
            inter = rect & r
            if not inter.is_empty:
                min_area = min(rect.get_area(), r.get_area())
                if min_area > 0 and inter.get_area() / min_area > 0.45:
                    overlaps_raster = True
                    break
        if overlaps_raster:
            continue
        x0, y0, x1, y1 = rect.x0 - 1, rect.y0 - 1, rect.x1 + 1, rect.y1 + 1
        path_count = 0
        for dr in drawing_rects:
            if dr.x1 >= x0 and dr.x0 <= x1 and dr.y1 >= y0 and dr.y0 <= y1:
                path_count += 1
                if path_count >= 6:
                    break
        if path_count < 6:
            continue
        clip_len = len(page.get_text("text", clip=rect).strip())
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
    """Classify a PDF page, run deterministic TOC/Index extraction when possible, or render for LLM."""
    with pdf_doc_lock:
        doc = get_cached_pdf_doc(book.book_id, pdf_bytes=book.pdf_bytes)
        if doc is None:
            raise RuntimeError("PDF data is missing for on-demand parsing")
        page = doc[page_idx]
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
                        return "direct", render_toc_chapter(page_idx, title, group_title, heading, items), None, [], [], None
                else:
                    heading, entries = extract_index_from_pdf_page(doc, page, book.book_id, spans=spans)
                    if entries:
                        return "direct", render_index_chapter(page_idx, title, group_title, heading, entries), None, [], [], None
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

    async with get_page_lock(book.book_id, page_idx):
        existing = book.chapters[page_idx]
        if existing.is_parsed:
            return existing

        t0 = time.perf_counter()
        mode, direct_chapter, page_jpg, img_items, img_hints, resolver = await asyncio.to_thread(
            _prepare_pdf_page,
            book,
            page_idx,
            existing.title,
            existing.group_title,
            target_language,
        )
        parse_kind = mode
        chapter: Chapter | None = direct_chapter if mode == "direct" else None
        if chapter is None and mode in ("toc", "index") and page_jpg is not None:
            parse_kind = f"llm-{mode}"
            raw_structured = await llm_parse_structured_page_async(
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
            parse_kind = "blank" if page_jpg is None else "llm-prose"
            md_text = (
                ""
                if page_jpg is None
                else await llm_parse_page_async(
                    page_jpg,
                    llm_url=llm_url,
                    target_language=target_language,
                    num_images=len(img_items),
                    img_hints=img_hints,
                    llm_model=llm_model,
                    llm_api_key=llm_api_key,
                )
            )
            header_title = chapter_divider_label(existing)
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
        logger.info(
            "Parsed %r p.%d/%d (%s, %.2fs)",
            book.title,
            page_idx + 1,
            len(book.chapters),
            parse_kind,
            time.perf_counter() - t0,
        )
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
            langs = [c for c in (tag.get("class") or []) if c.startswith("language-")]
            tag.attrs = {"class": langs} if langs else {}
            continue
        for attr in list(tag.attrs):
            if attr in _EPUB_STRIP_ATTRS or attr.startswith("on") or attr.startswith("epub:"):
                del tag.attrs[attr]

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
        media[media_id] = MediaItem(media_id=media_id, mime_type=mime, data=img_bytes)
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
        save_cover_from_image_bytes(book_id, chosen_cover[0], chosen_cover[1])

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
        heading_title, soup, body, has_content = _prepare_epub_soup(item.get_content(), item_name, href_to_media_id)
        if not has_content:
            continue

        chap_title = (
            toc_titles.get(item_name)
            or toc_titles.get(os.path.basename(item_name))
            or heading_title
            or f"Chapter {chapter_id + 1}"
        )
        first_h = body.find(["h1", "h2"])
        include_header = not (
            first_h is not None
            and _normalize_whitespace(first_h.get_text(" ", strip=True)).lower() == chap_title.lower()
        )
        chapter = _wrap_soup_to_chapter(chapter_id, chap_title, soup, include_header=include_header, root=body)
        if chapter.sentences or chapter.rendered_html.strip():
            chapters.append(chapter)
            chapter_id += 1

    return Book(book_id=book_id, title=title, source_format="epub", chapters=chapters, media=media)


def parse_book_bytes(
    data: bytes,
    filename: str,
    target_language: str = DEFAULT_LANGUAGE,
) -> tuple[Book, bool]:
    """Load a .pdf or .epub from SHA-256 cache if available, otherwise parse and cache it."""
    suffix = Path(filename).suffix.lower()
    if suffix not in (".pdf", ".epub"):
        raise ValueError(f"Unsupported file format: {suffix}. Please upload a .pdf or .epub file.")

    sha256_hex = hashlib.sha256(data).hexdigest()
    cache_lang = target_language if suffix == ".pdf" else "Original"
    cached = load_cached_book(sha256_hex, target_language=cache_lang)
    if cached is not None:
        logger.info("Loaded %r (%s, %d sections) from cache", cached.title, cached.source_format, len(cached.chapters))
        return cached, True

    if suffix == ".pdf":
        book = open_pdf_lazy(data, filename, book_id=sha256_hex)
        if book.chapters:
            atomic_write_bytes(book_source_pdf_path(sha256_hex), data)
            save_cover_from_image_bytes(sha256_hex, data, "pdf")
            book.pdf_bytes = None
            save_cached_book(book, target_language=cache_lang)
        logger.info("Indexed PDF %r (%d pages, %d TOC items)", book.title, len(book.chapters), len(book.toc))
        return book, False

    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(data)
        tmp_path = Path(tmp.name)

    try:
        book = parse_epub(tmp_path, book_id=sha256_hex)
        if book.title == tmp_path.stem:
            book.title = Path(filename).stem
        save_cached_book(book)
        logger.info("Parsed EPUB %r (%d chapters, %d images)", book.title, len(book.chapters), len(book.media))
        return book, False
    finally:
        tmp_path.unlink(missing_ok=True)
