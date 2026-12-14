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
import numpy as np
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
from llm import llm_parse_page_async, llm_parse_structured_page_async, llm_parse_text_page_async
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
_OUTER_FENCE_RE = re.compile(r"^```(?:markdown|md)\s*\n(.*)\n```\s*$", re.DOTALL | re.IGNORECASE)
_DISPLAY_MATH_RE = re.compile(r"\$\$(.+?)\$\$", re.DOTALL)
_INLINE_MATH_RE = re.compile(r"(?<!\\)(?<!\$)\$(?!\s)([^\n$`]+?)(?<!\s)\$(?!\$|\d)")
_CURRENCY_RE = re.compile(r"^\d[\d,.\s]*(?:[kKmMbB]|USD|EUR|GBP)?$")
_CAPTION_PREFIX_RE = re.compile(r"^(?:figure|fig\.|table|listing|diagram)\s+\d", re.IGNORECASE)
_CALLOUT_PREFIX_RE = re.compile(
    r"^(note|tip|hint|warning|caution|important|try it yourself|exercises?|practice|\d+-\d+\.?)\b",
    re.IGNORECASE,
)
_EXERCISE_HEADING_RE = re.compile(r"^(?:try it yourself|practice\s+exercises?|exercises?)\s*:?$", re.IGNORECASE)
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

_MONO_FONT_KEYWORDS = (
    "mono", "courier", "consola", "menlo", "fira", "jetbrains", "inconsolata",
    "sourcecode", "code", "ocr", "typewriter", "fixed", "hack", "iosevka", "andale",
)
_MATH_FONT_KEYWORDS = (
    "math", "symbol", "cmmi", "cmsy", "cmex", "stix", "asana", "euler", "mtex", "wingdings", "webdings",
)
_MATH_CHAR_RE = re.compile(r"[∑∫∮√∞≈≠≤≥∂∇∈∉∋∪∩⊂⊃⊆⊇∀∃⇒⇔±×÷⋅∙αβγδεζηθικλμνξπρστυφχψωΔΘΛΞΠΣΦΨΩ]")
_GARBLED_CHAR_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\ufffd\ue000-\uf8ff]")
_PAGE_NUM_ONLY_RE = re.compile(r"^(?:[ivxlcdm]+|\d+)$", re.IGNORECASE)
_RUNNING_MARGIN_NUM_RE = re.compile(r"^(?:(?:\d{1,4}|[ivxlcdm]{1,6})\s+\S.*|\S.*\s+(?:\d{1,4}|[ivxlcdm]{1,6}))$", re.IGNORECASE)
_BULLET_PREFIX_RE = re.compile(r"^([•▪▸◦‣●○■□❖➤➢–—\-*✓✔])\s+(.*)$")
_ORDERED_PREFIX_RE = re.compile(r"^(?:\((\d+)\)|(\d+)[.)])\s+(.*)$")
_SECTION_ITEM_RE = re.compile(r"^\d+[.\-]\d+(?:[.\-]\d+)?\.?\s+\S")
_LETTER_LIST_RE = re.compile(r"^(?:\([a-z]\)|[a-z][.)])\s+\S")
_TRAILING_HYPHEN_RE = re.compile(r"([A-Za-z]{2,})-$")
_KEEP_HYPHEN_PREFIXES = frozenset({
    "self", "well", "non", "pre", "post", "multi", "anti", "co", "re", "sub", "cross",
    "high", "low", "real", "long", "short", "open", "full", "half", "one", "two", "three",
    "read", "write", "built", "fine", "zero", "few", "side", "end", "up", "out", "in",
    "on", "off", "auto", "step", "time", "text", "line", "word", "page", "code", "type",
    "run", "user", "client", "server", "single", "double", "first", "second", "third",
    "front", "back", "top", "bottom", "left", "right", "mid", "over", "under", "super",
    "micro", "macro", "mini", "meta", "inter", "intra", "extra", "ultra", "semi", "pseudo",
    "all", "best", "most", "ever", "never", "hard", "soft", "fast", "slow", "deep", "wide",
    "large", "small", "free", "hand", "state", "data", "file", "cloud", "web", "net",
    "app", "api", "ai", "llm", "gpu", "cpu", "cli", "ui", "io", "os", "ip", "tcp", "udp",
    "http", "ssh", "bgp", "dns", "tls", "ssl", "sql", "json", "yaml", "xml", "html", "css",
})
_UNBOXED_CALLOUT_RE = re.compile(r"^(?:note|tip|warning|caution|important)\s*:", re.IGNORECASE)
_GLUED_ALPHA_WORD_RE = re.compile(r"[A-Za-z]{26,}")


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
        extras=["fenced-code-blocks", "tables", "strike", "footnotes", "task_list", "code-friendly"],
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


def _is_mono_font(font: str, flags: int) -> bool:
    if flags & 8:
        return True
    fl = font.lower()
    return any(kw in fl for kw in _MONO_FONT_KEYWORDS)


def _is_bold_font(font: str, flags: int) -> bool:
    if flags & 16:
        return True
    fl = font.lower()
    return any(kw in fl for kw in ("bold", "black", "heavy", "demi", "semibold"))


def _is_italic_font(font: str, flags: int) -> bool:
    if flags & 2:
        return True
    fl = font.lower()
    return any(kw in fl for kw in ("italic", "oblique", "slant"))


def _join_prose_lines(prev_md: str, next_md: str) -> str:
    """Join two wrapped prose lines into one paragraph, de-hyphenating and stitching wrapped URLs safely."""
    prev_clean = prev_md.replace("\u00ad", "")
    next_clean = next_md.replace("\u00ad", "")
    # Stitch URLs wrapped across lines after "://", "/", or "-" (plain or italic)
    if re.search(r"https?://(?:\S*[/-])?\*$", prev_clean) and next_clean.startswith("*"):
        return prev_clean[:-1] + next_clean[1:]
    if re.search(r"https?://(?:\S*[/-])?$", prev_clean):
        return prev_clean + next_clean
    m = _TRAILING_HYPHEN_RE.search(prev_clean)
    if m and next_clean and next_clean[0].islower():
        if m.group(1).lower() in _KEEP_HYPHEN_PREFIXES:
            return prev_clean + next_clean
        return prev_clean[:-1] + next_clean
    return f"{prev_clean} {next_clean}"


def _detect_code_language(code_lines: list[str]) -> str:
    """Lightweight heuristic language tagger for fenced code blocks extracted from digital PDFs."""
    sample = "\n".join(code_lines)
    stripped = sample.strip()
    if not stripped:
        return ""
    first = stripped.splitlines()[0].lstrip()
    if first.startswith(">>> ") or re.search(
        r"(?:^|\n)\s*(?:async\s+def|def|class|from\s+\S+\s+import|import\s+\w|elif\s|except\b|print\()",
        sample,
    ):
        return "python"
    if first.startswith(("$ ", "curl ", "git ", "pip ", "uv ", "docker ", "ollama ", "export ", "sudo ", "python ", "python3 ", "pytest ", "npm ", "npx ", "cd ", "mkdir ", "chmod ")):
        return "bash"
    if stripped[0] in "{[" and re.search(r'"[^"\n]+"\s*:', stripped):
        return "json"
    if re.search(r"\b(?:SELECT|INSERT\s+INTO|CREATE\s+TABLE|UPDATE)\b", sample, re.IGNORECASE) and re.search(
        r"\b(?:FROM|SET|VALUES|WHERE)\b", sample, re.IGNORECASE
    ):
        return "sql"
    if re.search(r"\b(?:const|let|function)\s+\w|=>|console\.log\(", sample):
        return "javascript"
    if re.search(r"<!DOCTYPE|<html\b|</(?:div|span|p|body)\b", sample, re.IGNORECASE):
        return "html"
    yaml_kv = sum(1 for ln in code_lines if re.match(r"^\s*[A-Za-z0-9_.-]+:\s*(?:\S|$)", ln))
    if yaml_kv >= 2 and ";" not in sample and "{" not in sample:
        return "yaml"
    return ""


def _strip_span_prefix(
    sp_list: list[tuple[str, float, bool, bool, bool, float, float]],
    n_chars: int,
) -> list[tuple[str, float, bool, bool, bool, float, float]]:
    """Trim leading n_chars (plus any immediately following spaces) from a span list while keeping styling."""
    out: list[tuple[str, float, bool, bool, bool, float, float]] = []
    rem = n_chars
    trim_ws = True
    for txt, sz, is_mono, is_bold, is_italic, sx0, sx1 in sp_list:
        if rem > 0:
            if len(txt) <= rem:
                rem -= len(txt)
                continue
            txt = txt[rem:]
            rem = 0
        if trim_ws:
            txt = txt.lstrip(" \t")
            if not txt:
                continue
            trim_ws = False
        out.append((txt, sz, is_mono, is_bold, is_italic, sx0, sx1))
    return out


def _get_clean_text_dict(page: pymupdf.Page) -> dict:
    """Prefer TEXT_INHIBIT_SPACES when the PDF has real spaces, avoiding fake kerning/tracking splits."""
    inhibit = page.get_text("dict", sort=True, flags=pymupdf.TEXTFLAGS_DICT | pymupdf.TEXT_INHIBIT_SPACES)
    texts: list[str] = []
    for blk in inhibit.get("blocks") or ():
        if blk.get("type") != 0:
            continue
        for ln in blk.get("lines") or ():
            ln_txt = "".join(str(sp.get("text") or "") for sp in (ln.get("spans") or ()))
            if ln_txt.strip():
                texts.append(ln_txt)
    joined = "\n".join(texts)
    non_ws = sum(1 for ch in joined if not ch.isspace())
    spaces = joined.count(" ")
    if non_ws >= 40 and (spaces / max(1, non_ws)) >= 0.08 and not _GLUED_ALPHA_WORD_RE.search(joined):
        return inhibit
    return page.get_text("dict", sort=True)


def _inspect_prose_page_pixels(
    page: pymupdf.Page,
    prose_boxes: list[tuple[float, float, float, float]],
) -> tuple[bool, bool]:
    """Single 72-DPI pixel pass returning (has_shaded_prose_bg, has_unextracted_left_ink).

    - has_shaded_prose_bg: colored/tinted/gradient callout boxes behind prose (catches PDF shadings & tint images).
    - has_unextracted_left_ink: visible non-bullet ink (>=9px wide on >=2 lines) in the left margin beside prose
      that PyMuPDF get_text missed (e.g. vector-outlined or Type-3 unmapped exercise numbers like 1.1..1.10).
    """
    if not prose_boxes:
        return False, False
    try:
        pix = page.get_pixmap(dpi=72, alpha=False)
    except Exception:
        return False, False
    w, h, n = pix.width, pix.height, pix.n
    if w < 16 or h < 16 or n < 3:
        return False, False
    arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(h, w, n)
    rgb = arr[:, :, :3].astype(np.int16)
    pw, ph = max(1.0, page.rect.width), max(1.0, page.rect.height)

    def _px(x_pt: float, y_pt: float) -> tuple[int, int, int]:
        ix = max(0, min(w - 1, int(round(x_pt))))
        iy = max(0, min(h - 1, int(round(y_pt))))
        return (int(rgb[iy, ix, 0]), int(rgb[iy, ix, 1]), int(rgb[iy, ix, 2]))

    # Median outer-margin page background color (tolerates warm/cream paper without false positives)
    corners = [
        _px(6.0, 6.0),
        _px(pw - 6.0, 6.0),
        _px(6.0, ph - 6.0),
        _px(pw - 6.0, ph - 6.0),
        _px(6.0, ph * 0.35),
        _px(pw - 6.0, ph * 0.35),
        _px(6.0, ph * 0.65),
        _px(pw - 6.0, ph * 0.65),
    ]
    bg = tuple(sorted(c[ch] for c in corners)[len(corners) // 2] for ch in range(3))
    bg_arr = np.array(bg, dtype=np.int16)

    def _diff(a: tuple[int, int, int], b: tuple[int, int, int]) -> int:
        return max(abs(a[0] - b[0]), abs(a[1] - b[1]), abs(a[2] - b[2]))

    shaded_hits = 0
    has_shaded = False
    ink_hits = 0
    has_unextracted_ink = False
    for x0, y0, x1, y1 in prose_boxes:
        if (x1 - x0) < 35.0:
            continue
        if not has_shaded:
            cy = (y0 + y1) * 0.5
            lp1 = _px(max(2.0, x0 - 4.0), cy)
            lp2 = _px(max(2.0, x0 - 8.0), cy)
            rp1 = _px(min(pw - 2.0, x1 + 4.0), cy)
            l_d1, l_d2, r_d1 = _diff(lp1, bg), _diff(lp2, bg), _diff(rp1, bg)
            both_sides_shaded = l_d1 >= 10 and r_d1 >= 10 and _diff(lp1, rp1) <= 22
            left_pad_shaded = l_d1 >= 10 and l_d2 >= 10 and _diff(lp1, lp2) <= 15
            if both_sides_shaded or left_pad_shaded:
                if both_sides_shaded and max(l_d1, r_d1) >= 45:
                    has_shaded = True
                else:
                    shaded_hits += 1
                    if shaded_hits >= 2:
                        has_shaded = True
        if not has_unextracted_ink and (x1 - x0) >= 60.0:
            lx0 = max(0, int(round(x0 - 42.0)))
            lx1 = max(0, int(round(x0 - 5.0)))
            ly0 = max(0, int(round(y0 + 1.0)))
            ly1 = min(h, int(round(y1 - 1.0)))
            if (lx1 - lx0) >= 10 and (ly1 - ly0) >= 4:
                patch = rgb[ly0:ly1, lx0:lx1, :]
                ink = np.max(np.abs(patch - bg_arr), axis=2) >= 55
                if int(ink.sum()) >= 12:
                    xs = np.where(ink)[1]
                    if int(xs.max() - xs.min()) >= 8:
                        ink_hits += 1
                        if ink_hits >= 2:
                            has_unextracted_ink = True
        if has_shaded and has_unextracted_ink:
            break
    return has_shaded, has_unextracted_ink


def _extract_hybrid_markdown(
    page: pymupdf.Page,
    drawings: list[dict],
    *,
    out_callout: list[bool] | None = None,
) -> str | None:
    """Convert a clean single-column digital PDF page directly to Markdown (0 LLM calls), or return None for Vision.

    Falls back to Vision (returns None) on scans, rotated text, math/symbol fonts, tables, shaded/bordered/left-bar
    prose callout boxes, multi-column layouts, or corrupted font encodings.
    """
    pr = page.rect
    pw, ph = max(1.0, pr.width), max(1.0, pr.height)

    raw_dict = _get_clean_text_dict(page)
    # Each raw line: (x0, y0, x1, y1, spans) where span = (text, size, is_mono, is_bold, is_italic, x0, x1)
    raw_lines: list[tuple[float, float, float, float, list[tuple[str, float, bool, bool, bool, float, float]]]] = []
    total_chars = 0
    super_count = 0

    for block in raw_dict.get("blocks") or ():
        if block.get("type") != 0:
            continue
        for ln in block.get("lines") or ():
            ln_dir = ln.get("dir")
            if ln_dir and abs(float(ln_dir[0])) < 0.9:
                return None
            ln_spans: list[tuple[str, float, bool, bool, bool, float, float]] = []
            for sp in ln.get("spans") or ():
                txt = str(sp.get("text") or "")
                if not txt:
                    continue
                font = str(sp.get("font") or "")
                fl = font.lower()
                if any(kw in fl for kw in _MATH_FONT_KEYWORDS):
                    return None
                if _MATH_CHAR_RE.search(txt) or _GARBLED_CHAR_RE.search(txt):
                    return None
                flags = int(sp.get("flags") or 0)
                if flags & 1 and txt.strip():
                    super_count += 1
                sz = float(sp.get("size") or 10.0)
                sb = sp.get("bbox") or (0.0, 0.0, 0.0, 0.0)
                ln_spans.append((
                    txt,
                    sz,
                    _is_mono_font(font, flags),
                    _is_bold_font(font, flags),
                    _is_italic_font(font, flags),
                    float(sb[0]),
                    float(sb[2]),
                ))
                total_chars += len(txt.strip())
            if ln_spans and any(s[0].strip() for s in ln_spans):
                lb = ln.get("bbox") or (0.0, 0.0, 0.0, 0.0)
                raw_lines.append((float(lb[0]), float(lb[1]), float(lb[2]), float(lb[3]), ln_spans))

    if total_chars < 40 or len(raw_lines) < 2 or super_count >= 6:
        return None

    # 1. Table grids, shaded/bordered callouts, and left accent-bar callouts -> Vision
    body_h_rules = 0
    callout_rects: list[pymupdf.Rect] = []
    left_bar_rects: list[pymupdf.Rect] = []
    for d in drawings:
        r = d.get("rect")
        if r is None:
            continue
        cr = r & pr
        if cr.is_empty:
            continue
        if cr.width > pw * 0.90 and cr.height > ph * 0.85:
            continue
        fill = d.get("fill")
        has_shaded_fill = fill is not None and not all(float(c) >= 0.985 for c in fill)
        stroke = d.get("color")
        has_stroke = stroke is not None and not all(float(c) >= 0.985 for c in stroke)
        if 0.10 * ph < cr.y0 < 0.90 * ph and cr.width >= pw * 0.30 and cr.height <= 3.0:
            body_h_rules += 1
        elif 0.08 * ph < cr.y0 < 0.92 * ph and 1.5 <= cr.width <= 14.0 and cr.height >= 28.0 and (has_shaded_fill or has_stroke):
            left_bar_rects.append(cr)
        elif cr.width >= 90 and cr.height >= 12:
            if has_shaded_fill or (has_stroke and cr.width >= 120 and cr.height >= 40):
                callout_rects.append(cr)
    if body_h_rules >= 4:
        return None

    for cr in callout_rects:
        prose_in_box = 0
        for x0, y0, x1, y1, sp_list in raw_lines:
            cx, cy = (x0 + x1) * 0.5, (y0 + y1) * 0.5
            if cr.x0 <= cx <= cr.x1 and cr.y0 <= cy <= cr.y1:
                for txt, _sz, is_mono, *_rest in sp_list:
                    if not is_mono:
                        prose_in_box += len(txt.strip())
        if prose_in_box >= 8:
            if out_callout is not None:
                out_callout.append(True)
            return None

    for cr in left_bar_rects:
        prose_beside = 0
        for x0, y0, _x1, y1, sp_list in raw_lines:
            cy = (y0 + y1) * 0.5
            if (cr.y0 - 6.0) <= cy <= (cr.y1 + 6.0) and (cr.x1 - 2.0) <= x0 <= (cr.x1 + 42.0):
                for txt, _sz, is_mono, *_rest in sp_list:
                    if not is_mono:
                        prose_beside += len(txt.strip())
        if prose_beside >= 20:
            if out_callout is not None:
                out_callout.append(True)
            return None

    try:
        tables = page.find_tables()
        if tables and tables.tables:
            return None
    except Exception:
        pass

    # 2. Multi-column layout detection (side-by-side text columns in body area)
    body_lines = [ln for ln in raw_lines if 0.10 * ph < ln[1] < 0.90 * ph]
    body_lines.sort(key=lambda ln: (ln[1], ln[0]))
    multi_col_rows = 0
    i = 0
    while i + 1 < len(body_lines):
        a, b = body_lines[i], body_lines[i + 1]
        if abs(a[1] - b[1]) <= 4.0 and (b[0] - a[2]) > pw * 0.06:
            a_len = sum(len(s[0].strip()) for s in a[4])
            b_len = sum(len(s[0].strip()) for s in b[4])
            if a_len >= 12 and b_len >= 12:
                multi_col_rows += 1
                if multi_col_rows >= 4:
                    return None
                i += 2
                continue
        i += 1

    # 3. Compute body median font size (weighted by char count) and drop running headers/footers.
    size_weights: dict[float, int] = {}
    for _x0, y0, _x1, y1, sp_list in raw_lines:
        if y1 < ph * 0.085 or y0 > ph * 0.915:
            continue
        for txt, sz, is_mono, *_rest in sp_list:
            w = len(txt.strip())
            if w and not is_mono:
                k = round(sz, 1)
                size_weights[k] = size_weights.get(k, 0) + w
    if not size_weights:
        for _x0, _y0, _x1, _y1, sp_list in raw_lines:
            for txt, sz, *_rest in sp_list:
                w = len(txt.strip())
                if w:
                    k = round(sz, 1)
                    size_weights[k] = size_weights.get(k, 0) + w
    if not size_weights:
        return None
    total_w = sum(size_weights.values())
    acc = 0
    body_size = 10.0
    for sz_val, w in sorted(size_weights.items()):
        acc += w
        if acc * 2 >= total_w:
            body_size = sz_val
            break

    non_empty = [ln for ln in raw_lines if "".join(s[0] for s in ln[4]).strip()]
    if not non_empty:
        return None

    # Group fragments sharing a visual baseline first, then sort left-to-right within each baseline
    # (prevents 0.2pt ascender differences between bold/regular/italic spans from reversing word order).
    non_empty.sort(key=lambda ln: ((ln[1] + ln[3]) * 0.5, ln[0]))
    row_groups: list[list[tuple[float, float, float, float, list[tuple[str, float, bool, bool, bool, float, float]]]]] = []
    for ln in non_empty:
        cy = (ln[1] + ln[3]) * 0.5
        if row_groups:
            prev_row = row_groups[-1]
            row_cy = sum((r[1] + r[3]) * 0.5 for r in prev_row) / len(prev_row)
            min_sz = min(prev_row[-1][4][-1][1], ln[4][0][1])
            if abs(cy - row_cy) <= max(2.5, min_sz * 0.42):
                prev_row.append(ln)
                continue
        row_groups.append([ln])

    merged_all: list[tuple[float, float, float, float, list[tuple[str, float, bool, bool, bool, float, float]]]] = []
    for grp in row_groups:
        grp.sort(key=lambda ln: ln[0])
        px0, py0, px1, py1, p_spans = grp[0]
        join_spans = list(p_spans)
        for ln in grp[1:]:
            min_sz = min(join_spans[-1][1], ln[4][0][1])
            gap = ln[0] - px1
            if gap > min_sz * 0.18 and not join_spans[-1][0][-1:].isspace() and not ln[4][0][0][:1].isspace():
                join_spans.append((" ", min_sz, False, False, False, px1, ln[0]))
            join_spans.extend(ln[4])
            px0, py0, px1, py1 = min(px0, ln[0]), min(py0, ln[1]), max(px1, ln[2]), max(py1, ln[3])
        merged_all.append((px0, py0, px1, py1, join_spans))

    # Strip only genuine running headers/footers in outer margins (never drop Line 1 of tightly-leaded body text).
    merged: list[tuple[float, float, float, float, list[tuple[str, float, bool, bool, bool, float, float]]]] = []
    for row_i, row in enumerate(merged_all):
        _rx0, ry0, _rx1, ry1, r_spans = row
        r_plain = "".join(s[0] for s in r_spans).strip()
        if not r_plain:
            continue
        y_mid = (ry0 + ry1) * 0.5
        in_top = y_mid < ph * (0.12 if row_i == 0 else 0.095)
        in_bot = y_mid > ph * (0.88 if row_i == len(merged_all) - 1 else 0.905)
        if in_top or in_bot:
            if _PAGE_NUM_ONLY_RE.match(r_plain):
                continue
            r_max_sz = max(s[1] for s in r_spans)
            r_all_italic = all(s[4] or not s[0].strip() for s in r_spans)
            gap_to_body = (
                (merged_all[row_i + 1][1] - ry1)
                if in_top and row_i + 1 < len(merged_all)
                else ((ry0 - merged_all[row_i - 1][3]) if in_bot and row_i > 0 else 0.0)
            )
            has_margin_num = bool(_RUNNING_MARGIN_NUM_RE.match(r_plain))
            looks_like_running = (
                has_margin_num
                or r_max_sz <= body_size * 0.94
                or (r_plain == r_plain.upper() and any(ch.isalpha() for ch in r_plain))
                or (r_all_italic and len(r_plain) <= 55)
            )
            max_hdr_sz = body_size * (1.25 if has_margin_num else 1.05)
            if gap_to_body >= body_size * 0.85 and len(r_plain) <= 80 and r_max_sz <= max_hdr_sz and looks_like_running:
                continue
        merged.append(row)
    if not merged:
        return None

    def _is_code_line(sp_list: list[tuple[str, float, bool, bool, bool, float, float]]) -> bool:
        plain_s = "".join(s[0] for s in sp_list).strip()
        if not plain_s:
            return False
        if re.match(r"^[=\-~_*]{10,}$", plain_s) or plain_s.startswith((">>> ", "... ")):
            return True
        mono_c = sum(sum(1 for ch in s[0] if ch.isascii() and not ch.isspace()) for s in sp_list if s[2])
        all_c = sum(sum(1 for ch in s[0] if ch.isascii() and not ch.isspace()) for s in sp_list)
        if all_c == 0:
            return False
        return (mono_c / all_c) >= 0.80

    def _format_prose_line(sp_list: list[tuple[str, float, bool, bool, bool, float, float]]) -> str:
        runs: list[tuple[bool, bool, bool, str]] = []
        prev_sx1: float | None = None
        for txt, sz, is_mono, is_bold, is_italic, sx0, sx1 in sp_list:
            clean_txt = txt.replace("\u00ad", "")
            if (
                prev_sx1 is not None
                and (sx0 - prev_sx1) > max(1.8, sz * 0.18)
                and runs
                and not runs[-1][3][-1:].isspace()
                and not clean_txt[:1].isspace()
            ):
                runs.append((False, False, False, " "))
            style = (is_mono, False if is_mono else is_bold, False if is_mono else is_italic)
            if runs and runs[-1][:3] == style:
                runs[-1] = (*style, runs[-1][3] + clean_txt)
            else:
                runs.append((*style, clean_txt))
            prev_sx1 = sx1
        parts: list[str] = []
        for is_mono, is_bold, is_italic, text in runs:
            core = text.strip()
            lead_sp = " " if text and text[0].isspace() else ""
            trail_sp = " " if text and text[-1].isspace() else ""
            if not core:
                parts.append(" " if text else "")
                continue
            if is_mono:
                core = f"`` {core} ``" if "`" in core else f"`{core}`"
            elif (is_bold or is_italic) and any(ch.isalnum() for ch in core):
                if is_bold and is_italic:
                    core = f"***{core}***"
                elif is_bold:
                    core = f"**{core}**"
                else:
                    core = f"*{core}*"
            parts.append(f"{lead_sp}{core}{trail_sp}")
        return "".join(parts).strip()

    # Single 72-DPI pixel pass for shaded/tinted/gradient prose boxes OR unextracted left-margin ink (outlined numbers).
    prose_boxes = [(ln[0], ln[1], ln[2], ln[3]) for ln in merged if not _is_code_line(ln[4])]
    shaded, unextracted_ink = _inspect_prose_page_pixels(page, prose_boxes)
    if out_callout is not None:
        out_callout.append(shaded)
    if shaded or unextracted_ink:
        return None

    # Estimate body prose left/right bounds and typical line-to-line vertical gap.
    prose_x0s = sorted(ln[0] for ln in merged if not _is_code_line(ln[4]))
    prose_x1s = sorted(ln[2] for ln in merged if not _is_code_line(ln[4]))
    body_left_x = prose_x0s[max(0, int(len(prose_x0s) * 0.15))] if prose_x0s else 72.0
    body_right_x = prose_x1s[min(len(prose_x1s) - 1, int(len(prose_x1s) * 0.90))] if prose_x1s else (pw - 72.0)
    body_col_w = max(120.0, body_right_x - body_left_x)
    line_gaps = sorted(
        merged[k][1] - merged[k - 1][3]
        for k in range(1, len(merged))
        if 0.0 <= (merged[k][1] - merged[k - 1][3]) <= body_size * 0.85
    )
    median_gap = line_gaps[len(line_gaps) // 2] if line_gaps else (body_size * 0.25)

    blocks: list[tuple[str, str]] = []  # (kind, markdown_text) where kind in ("h1","h2","h3","code","list","para","quote")
    idx = 0
    prev_y1: float | None = None
    prev_x0 = body_left_x
    prev_x1 = body_right_x
    prev_plain = ""
    prev_h = body_size * 1.25
    list_item_x0 = body_left_x

    while idx < len(merged):
        if _is_code_line(merged[idx][4]):
            code_group = [merged[idx]]
            j = idx + 1
            while j < len(merged) and _is_code_line(merged[j][4]):
                if merged[j][1] - code_group[-1][3] > body_size * 2.4:
                    break
                code_group.append(merged[j])
                j += 1
            base_x = min(c[0] for c in code_group)
            code_sz = min(c[4][0][1] for c in code_group)
            char_w = max(3.5, code_sz * 0.60)
            code_lines: list[str] = []
            prev_cy1: float | None = None
            for cx0, cy0, _cx1, cy1, c_spans in code_group:
                if prev_cy1 is not None and (cy0 - prev_cy1) > max(6.0, code_sz * 0.9):
                    code_lines.append("")
                indent_spaces = max(0, min(32, round((cx0 - base_x) / char_w)))
                raw_code_ln = "".join(s[0] for s in c_spans).rstrip()
                code_lines.append((" " * indent_spaces) + raw_code_ln.lstrip() if indent_spaces else raw_code_ln)
                prev_cy1 = cy1
            lang = _detect_code_language(code_lines)
            code_body = "\n".join(code_lines)
            fence = "~~~~" if "```" in code_body else "```"
            blocks.append(("code", f"{fence}{lang}\n{code_body}\n{fence}"))
            prev_y1 = code_group[-1][3]
            prev_x0 = code_group[-1][0]
            prev_x1 = code_group[-1][2]
            prev_plain = ""
            prev_h = max(body_size, code_group[-1][3] - code_group[-1][1])
            idx = j
            continue

        x0, y0, x1, y1, sp_list = merged[idx]
        line_h = max(body_size, y1 - y0)
        plain = "".join(s[0] for s in sp_list).strip()
        all_bold = all(s[3] or not s[0].strip() for s in sp_list)
        v_gap = (y0 - prev_y1) if prev_y1 is not None else 0.0

        # Check heading tiers using character-weighted font size (>=75% of chars must meet the threshold)
        # so a slightly larger bold lead-in name or drop-cap never promotes a prose line into a heading.
        non_ws_total = max(1, sum(len(s[0].strip()) for s in sp_list))

        def _size_ratio(min_sz_thresh: float) -> float:
            return sum(len(s[0].strip()) for s in sp_list if s[1] >= min_sz_thresh) / non_ws_total

        heading_kind: str | None = None
        heading_prefix = ""
        if len(plain) <= 120 and _size_ratio(body_size * 1.45) >= 0.75:
            heading_kind, heading_prefix = "h1", "# "
        elif len(plain) <= 120 and _size_ratio(body_size * 1.22) >= 0.75:
            heading_kind, heading_prefix = "h2", "## "
        elif len(plain) <= 95 and _size_ratio(body_size * 1.10) >= 0.75 and not plain.endswith((",", ";")):
            heading_kind, heading_prefix = "h3", "### "
        elif (
            all_bold
            and len(plain) <= 80
            and not plain.endswith((".", ",", ";", ":"))
            and not _BULLET_PREFIX_RE.match(plain)
            and not _ORDERED_PREFIX_RE.match(plain)
        ):
            # Avoid turning a bold opening line of a paragraph into a heading.
            next_is_tight_prose = (
                idx + 1 < len(merged)
                and not _is_code_line(merged[idx + 1][4])
                and (merged[idx + 1][1] - y1) <= max(line_h * 0.50, body_size * 0.55)
                and abs(merged[idx + 1][0] - x0) <= body_size * 1.2
                and not all(s[3] or not s[0].strip() for s in merged[idx + 1][4])
            )
            if not next_is_tight_prose:
                heading_kind, heading_prefix = "h3", "### "

        if heading_kind is not None:
            toks = plain.split()
            tiny_caps = sum(1 for t in toks if len(t) <= 2 and t.isalpha() and t.upper() == t)
            if len(toks) >= 5 and tiny_caps >= 3 and (tiny_caps / len(toks)) >= 0.40:
                return None
            if blocks and blocks[-1][0] == heading_kind and v_gap <= max(prev_h * 0.85, body_size * 1.0):
                blocks[-1] = (heading_kind, _join_prose_lines(blocks[-1][1], plain))
            else:
                blocks.append((heading_kind, f"{heading_prefix}{plain}"))
            prev_y1, prev_x0, prev_x1, prev_plain, prev_h = y1, x0, x1, plain, line_h
            idx += 1
            continue

        # Check bullet / numbered list starts (never treat a mid-sentence wrapped number like "Windows\n95." as a list)
        gap_thresh = min(max(prev_h * 0.52, body_size * 0.62), max(median_gap * 1.65 + 1.5, body_size * 0.45))
        large_gap = prev_y1 is not None and v_gap > gap_thresh
        in_mid_sentence = (
            bool(blocks)
            and blocks[-1][0] in ("para", "quote")
            and not large_gap
            and not prev_plain.endswith((".", "?", "!", ":", "”", '"'))
        )
        bm = _BULLET_PREFIX_RE.match(plain)
        om = None if (bm or in_mid_sentence) else _ORDERED_PREFIX_RE.match(plain)
        if bm or om:
            if bm:
                prefix_len = len(plain) - len(bm.group(2))
                item_spans = _strip_span_prefix(sp_list, prefix_len)
                item_md = f"- {_format_prose_line(item_spans)}"
            else:
                assert om is not None
                num = om.group(1) or om.group(2)
                prefix_len = len(plain) - len(om.group(3))
                item_spans = _strip_span_prefix(sp_list, prefix_len)
                item_md = f"{num}. {_format_prose_line(item_spans)}"
            blocks.append(("list", item_md))
            list_item_x0 = x0
            prev_y1, prev_x0, prev_x1, prev_plain, prev_h = y1, x0, x1, plain, line_h
            idx += 1
            continue

        line_md = _format_prose_line(sp_list)
        if not line_md:
            idx += 1
            continue

        # Continuation of a list item (hanging indent or tight wrap)
        if (
            blocks
            and blocks[-1][0] == "list"
            and v_gap <= max(prev_h * 0.58, body_size * 0.68)
            and x0 >= list_item_x0 - 4.0
        ):
            blocks[-1] = ("list", _join_prose_lines(blocks[-1][1], line_md))
            prev_y1, prev_x0, prev_x1, prev_plain, prev_h = y1, x0, x1, plain, line_h
            idx += 1
            continue

        # Unboxed callout paragraph (e.g. "Note: ...", "Tip: ...", "Warning: ...")
        if _UNBOXED_CALLOUT_RE.match(plain):
            blocks.append(("quote", f"> {line_md}"))
            prev_y1, prev_x0, prev_x1, prev_plain, prev_h = y1, x0, x1, plain, line_h
            idx += 1
            continue

        # Decide whether to continue previous prose/quote paragraph or start a new paragraph
        first_line_indent = (
            prev_y1 is not None
            and (x0 - body_left_x) >= max(8.0, body_size * 0.75)
            and (x0 - body_left_x) <= body_size * 3.5
            and (x0 - prev_x0) >= 4.0
            and (not plain[0].islower() or prev_plain.endswith((".", "?", "!", ":", "”", '"')))
        )
        short_prev_sentence = (
            prev_y1 is not None
            and prev_x1 < (body_right_x - max(40.0, body_col_w * 0.22))
            and prev_plain.endswith((".", "?", "!", ":", "”", '"'))
            and (plain[0].isupper() or plain[0] in '“"\'‘(')
        )
        bold_leadin_item = (
            prev_y1 is not None
            and prev_plain.endswith((".", "?", "!", ":", "”", '"'))
            and sp_list[0][3]
            and any(not s[3] and s[0].strip() for s in sp_list[1:])
            and (
                (x0 - body_left_x) >= max(8.0, body_size * 0.75)
                or (len(sp_list) >= 2 and (sp_list[1][5] - sp_list[0][6]) > max(4.0, body_size * 0.45))
            )
        )
        if blocks and blocks[-1][0] in ("para", "quote") and not (
            large_gap
            or first_line_indent
            or short_prev_sentence
            or bold_leadin_item
            or _SECTION_ITEM_RE.match(plain)
            or _LETTER_LIST_RE.match(plain)
        ):
            blocks[-1] = (blocks[-1][0], _join_prose_lines(blocks[-1][1], line_md))
        else:
            blocks.append(("para", line_md))

        prev_y1, prev_x0, prev_x1, prev_plain, prev_h = y1, x0, x1, plain, line_h
        idx += 1

    # Assemble blocks: consecutive list items join with single "\n"; all other blocks separate with "\n\n".
    out_parts: list[str] = []
    for b_idx, (kind, text) in enumerate(blocks):
        if b_idx > 0:
            prev_kind = blocks[b_idx - 1][0]
            out_parts.append("\n" if (kind == "list" and prev_kind == "list") else "\n\n")
        out_parts.append(text)
    result = "".join(out_parts).strip()
    return result if len(result) >= 40 else None


def _compute_content_clip_rect(
    page: pymupdf.Page,
    spans: list[tuple[float, float, float, float, str, float, int, int]],
    extra_rects: list[pymupdf.Rect] | None = None,
    *,
    pad: float = 16.0,
) -> pymupdf.Rect:
    """Compute a padded content bounding box to crop empty margins before VLM rendering."""
    pr = page.rect
    pw, ph = max(1.0, pr.width), max(1.0, pr.height)
    if not spans:
        return pr
    xs0: list[float] = []
    ys0: list[float] = []
    xs1: list[float] = []
    ys1: list[float] = []
    for x0, y0, x1, y1, txt, *_rest in spans:
        if txt.strip():
            xs0.append(x0)
            ys0.append(y0)
            xs1.append(x1)
            ys1.append(y1)
    for r in extra_rects or ():
        clipped = r & pr
        if clipped.is_empty:
            continue
        if clipped.width > pw * 0.92 and clipped.height > ph * 0.92:
            continue
        xs0.append(clipped.x0)
        ys0.append(clipped.y0)
        xs1.append(clipped.x1)
        ys1.append(clipped.y1)
    if not xs0:
        return pr
    bx0 = max(pr.x0, min(xs0) - pad)
    by0 = max(pr.y0, min(ys0) - pad)
    bx1 = min(pr.x1, max(xs1) + pad)
    by1 = min(pr.y1, max(ys1) + pad)
    min_w, min_h = min(pw, 160.0), min(ph, 120.0)
    if (bx1 - bx0) < min_w:
        cx = (bx0 + bx1) / 2.0
        bx0 = max(pr.x0, cx - min_w / 2.0)
        bx1 = min(pr.x1, bx0 + min_w)
    if (by1 - by0) < min_h:
        cy = (by0 + by1) / 2.0
        by0 = max(pr.y0, cy - min_h / 2.0)
        by1 = min(pr.y1, by0 + min_h)
    box = pymupdf.Rect(bx0, by0, bx1, by1) & pr
    if box.is_empty or box.get_area() >= pr.get_area() * 0.92:
        return pr
    return box


def _trim_pixmap_margins(pix: pymupdf.Pixmap, pad: int = 12) -> bytes:
    """Trim uniform outer background margins from a rendered figure pixmap down to exact ink bounds + padding."""
    w, h, n = pix.width, pix.height, pix.n
    if w < 8 or h < 8 or n < 3:
        return pix.tobytes("png")
    arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(h, w, n)
    rgb = arr[:, :, :3].astype(np.int16)
    # Use the median of the 4 outer corners as the background color
    corners = np.stack([rgb[0, 0], rgb[0, w - 1], rgb[h - 1, 0], rgb[h - 1, w - 1]], axis=0)
    bg = np.median(corners, axis=0)
    mask = np.any(np.abs(rgb - bg) > 10, axis=2)
    ys, xs = np.where(mask)
    if ys.size == 0 or xs.size == 0:
        return pix.tobytes("png")
    x0 = max(0, int(xs.min()) - pad)
    y0 = max(0, int(ys.min()) - pad)
    x1 = min(w, int(xs.max()) + pad + 1)
    y1 = min(h, int(ys.max()) + pad + 1)
    if (x1 - x0) >= 8 and (y1 - y0) >= 8:
        sub = np.ascontiguousarray(arr[y0:y1, x0:x1, :])
        cropped = pymupdf.Pixmap(pix.colorspace, x1 - x0, y1 - y0, sub.tobytes(), pix.alpha)
        return cropped.tobytes("png")
    return pix.tobytes("png")


def _group_spans_into_rows(
    spans: list[tuple[float, float, float, float, str, float, int, int]] | None,
) -> list[tuple[float, float, float, float, str, float, bool]]:
    """Group PDF text spans sharing a visual baseline into coarse (x0, y0, x1, y1, text, max_size, all_bold) rows."""
    rows: list[tuple[float, float, float, float, str, float, bool]] = []
    if not spans:
        return rows
    for sx0, sy0, sx1, sy1, stxt, ssz, sbold, _sital in sorted(spans, key=lambda s: ((s[1] + s[3]) * 0.5, s[0])):
        st = stxt.strip()
        if not st:
            continue
        if rows and abs(((sy0 + sy1) * 0.5) - ((rows[-1][1] + rows[-1][3]) * 0.5)) <= 3.5:
            rx0, ry0, rx1, ry1, rtxt, rsz, rbold = rows[-1]
            rows[-1] = (
                min(rx0, sx0),
                min(ry0, sy0),
                max(rx1, sx1),
                max(ry1, sy1),
                f"{rtxt} {st}",
                max(rsz, float(ssz)),
                rbold and bool(sbold),
            )
        else:
            rows.append((sx0, sy0, sx1, sy1, st, float(ssz), bool(sbold)))
    return rows


def _extract_page_images(
    doc: pymupdf.Document,
    page: pymupdf.Page,
    book: Book,
    page_idx: int,
    *,
    spans: list[tuple[float, float, float, float, str, float, int, int]] | None = None,
    page_text_len: int | None = None,
) -> tuple[list[tuple[str, str]], list[str], bool, pymupdf.Rect, list[dict]]:
    """Extract raster images & vector diagrams, returning (items, hints, has_content, clip_rect, drawings)."""
    positioned: list[tuple[float, float, float, str]] = []
    raster_rects: list[pymupdf.Rect] = []
    raster_entries: list[tuple[pymupdf.Rect, str]] = []
    superseded_ids: set[str] = set()
    seen_xrefs: set[int] = set()
    pic_counter = 0
    pw, ph = page.rect.width, page.rect.height
    page_area = max(1.0, pw * ph)
    if page_text_len is None:
        page_text_len = len(page.get_text("text").strip())

    def _store_image(kind: str, png_bytes: bytes, rect: pymupdf.Rect) -> str:
        nonlocal pic_counter
        img_hash = hashlib.sha1(png_bytes).hexdigest()[:8]
        media_id = f"{book.book_id[:12]}-p{page_idx + 1}-{kind}{pic_counter}-{img_hash}"
        pic_counter += 1
        with cache_write_lock:
            book.media[media_id] = MediaItem(media_id=media_id, mime_type="image/png", data=png_bytes)
        positioned.append((rect.y0, rect.x0, rect.y1, media_id))
        return media_id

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
        mid = _store_image("img", png_bytes, img_rect)
        raster_entries.append((img_rect, mid))

    try:
        drawings = page.get_drawings()
        # Exclude outer-margin running-header/footer rules so top/bottom diagrams never merge with page rules.
        body_drawings = [
            d
            for d in drawings
            if (dr := d.get("rect")) is not None
            and not (dr.width >= pw * 0.50 and dr.height <= 3.0 and (dr.y1 < ph * 0.10 or dr.y0 > ph * 0.90))
        ]
        clusters = (
            [
                pymupdf.Rect(rc)
                for rc in page.cluster_drawings(drawings=body_drawings, x_tolerance=28, y_tolerance=18)
                if not (rc.width > pw * 0.90 and rc.height > ph * 0.85)
            ]
            if body_drawings
            else []
        )
    except Exception:
        drawings = []
        clusters = []

    drawing_rects = [dr for d in drawings if (dr := d.get("rect")) is not None] if clusters else []
    table_rects: list[pymupdf.Rect] | None = None

    # Build coarse visual text rows + prose/heading/caption boundary rows so standalone vector figures
    # capture their entire horizontal band (all floating labels, axes, arrows) and pixel-trim cleanly.
    page_rows = _group_spans_into_rows(spans)
    row_sizes = sorted(r[5] for r in page_rows) if page_rows else [10.0]
    med_row_sz = row_sizes[len(row_sizes) // 2]

    boundary_ys: list[tuple[float, float]] = []
    fig_caption_ys: list[float] = []
    prose_rows: list[tuple[float, float, float, float]] = []
    for r_idx, (rx0, ry0, rx1, ry1, rtxt, rsz, rbold) in enumerate(page_rows):
        in_margin = ry1 < ph * 0.09 or ry0 > ph * 0.91
        is_prose = len(rtxt) >= 38
        is_para_tail = (
            r_idx > 0
            and len(page_rows[r_idx - 1][4]) >= 38
            and (ry0 - page_rows[r_idx - 1][3]) <= 16.0
            and rtxt.endswith((".", "?", "!", ":", "”", '"'))
        )
        is_caption = bool(_CAPTION_PREFIX_RE.match(rtxt))
        is_heading = (rbold or rsz >= med_row_sz * 1.12) and len(rtxt) >= 4
        if is_prose or is_para_tail:
            prose_rows.append((rx0, ry0, rx1, ry1))
        if is_caption and rtxt.lower().startswith(("figure", "fig.", "diagram")):
            fig_caption_ys.append(ry0)
        if in_margin or is_prose or is_para_tail or is_caption or is_heading:
            boundary_ys.append((ry0, ry1))

    # Collect qualifying vector/composite diagram candidates + their prose-bounded crop bands.
    vec_candidates: list[tuple[pymupdf.Rect, list[str]]] = []
    for rect in clusters:
        if rect.width < 55 or rect.height < 20 or (rect.width * rect.height) < 4500:
            continue
        overlapping_rasters = [
            (r, mid)
            for r, mid in raster_entries
            if not (rect & r).is_empty
            and (rect & r).get_area() / max(1.0, min(rect.get_area(), r.get_area())) > 0.45
        ]
        # Skip thin vector borders drawn around a single standalone photograph/screenshot;
        # otherwise absorb embedded gradient/shadow sub-rasters into one composite vector diagram render.
        if len(overlapping_rasters) == 1 and overlapping_rasters[0][0].get_area() >= rect.get_area() * 0.65:
            continue
        for r, _mid in overlapping_rasters:
            rect = rect | r
        has_fig_caption_below = any((rect.y1 - 2.0) <= cy <= (rect.y1 + 36.0) for cy in fig_caption_ys)
        x0, y0, x1, y1 = rect.x0 - 1, rect.y0 - 1, rect.x1 + 1, rect.y1 + 1
        min_paths = 2 if has_fig_caption_below else 4
        path_count = 0
        for dr in drawing_rects:
            if dr.x1 >= x0 and dr.x0 <= x1 and dr.y1 >= y0 and dr.y0 <= y1:
                path_count += 1
                if path_count >= min_paths:
                    break
        if path_count < min_paths:
            continue
        clip_len = len(page.get_text("text", clip=rect).strip())
        rect_area = rect.get_area()
        area_ratio = rect_area / page_area
        if not has_fig_caption_below:
            max_density = 0.0085 if rect.width < pw * 0.45 else 0.006
            if rect_area > 0 and (clip_len / rect_area) > max_density:
                continue
        if area_ratio > 0.55 and clip_len >= 120:
            continue
        if not has_fig_caption_below and page_text_len >= 80 and clip_len >= page_text_len * 0.55:
            continue
        # Do not rasterize genuine wide data tables as vector images (let Vision render them as HTML tables)
        if not has_fig_caption_below and rect.width >= pw * 0.42:
            if table_rects is None:
                try:
                    found_tbls = page.find_tables()
                    table_rects = [pymupdf.Rect(t.bbox) for t in (found_tbls.tables if found_tbls else ())]
                except Exception:
                    table_rects = []
            if any(not (rect & tr).is_empty and (rect & tr).get_area() / max(1.0, min(rect_area, tr.get_area())) > 0.55 for tr in table_rects):
                continue

        # Compute the prose-free band around this diagram so floating labels, axes, and detached arrows never clip.
        above_y1 = max((by1 for _by0, by1 in boundary_ys if by1 <= rect.y0 + 2.0), default=page.rect.y0)
        below_y0 = min((by0 for by0, _by1 in boundary_ys if by0 >= rect.y1 - 2.0), default=page.rect.y1)
        left_prose = [p[2] for p in prose_rows if p[3] > rect.y0 + 4.0 and p[1] < rect.y1 - 4.0 and p[2] <= rect.x0 + 4.0]
        right_prose = [p[0] for p in prose_rows if p[3] > rect.y0 + 4.0 and p[1] < rect.y1 - 4.0 and p[0] >= rect.x1 - 4.0]
        if not left_prose and not right_prose:
            band_y0 = max(above_y1 + 2.0, rect.y0 - 42.0)
            band_y1 = min(below_y0 - 2.0, rect.y1 + 26.0)
            band_rect = pymupdf.Rect(page.rect.x0 + 4.0, band_y0, page.rect.x1 - 4.0, band_y1) & page.rect
        else:
            band_x0 = max(max(left_prose) + 4.0, rect.x0 - 36.0) if left_prose else max(page.rect.x0 + 4.0, rect.x0 - 36.0)
            band_x1 = min(min(right_prose) - 4.0, rect.x1 + 36.0) if right_prose else min(page.rect.x1 - 4.0, rect.x1 + 36.0)
            band_y0 = max(above_y1 + 2.0, rect.y0 - 24.0)
            band_y1 = min(below_y0 - 2.0, rect.y1 + 18.0)
            band_rect = pymupdf.Rect(band_x0, band_y0, band_x1, band_y1) & page.rect
        if band_rect.is_empty or band_rect.width < 40 or band_rect.height < 16:
            band_rect = (rect + (-8, -8, 8, 8)) & page.rect
        vec_candidates.append((band_rect, [sub_mid for _r, sub_mid in overlapping_rasters]))

    # Sort by y0 and merge any overlapping prose-free diagram bands into one unified figure.
    vec_candidates.sort(key=lambda c: c[0].y0)
    unified_vecs: list[tuple[pymupdf.Rect, list[str]]] = []
    for b_rect, sub_mids in vec_candidates:
        if unified_vecs and not (unified_vecs[-1][0] & b_rect).is_empty:
            u_rect, u_mids = unified_vecs[-1]
            unified_vecs[-1] = (u_rect | b_rect, u_mids + sub_mids)
        else:
            unified_vecs.append((b_rect, list(sub_mids)))

    for band_rect, sub_mids in unified_vecs:
        try:
            raw_pix = page.get_pixmap(dpi=150, clip=band_rect, alpha=False)
            png_bytes = _trim_pixmap_margins(raw_pix, pad=12)
        except Exception:
            continue
        superseded_ids.update(sub_mids)
        _store_image("vec", png_bytes, band_rect)

    if superseded_ids:
        positioned = [p for p in positioned if p[3] not in superseded_ids]
    positioned.sort(key=lambda t: (round(t[0] / 12.0), t[1]))
    _purge_page_media(book, page_idx, keep_ids={mid for _y0, _x0, _y1, mid in positioned})
    clip_rect = _compute_content_clip_rect(
        page,
        spans or [],
        extra_rects=raster_rects + drawing_rects,
    )
    hints: list[str] = []
    safe_ch = max(1.0, clip_rect.height)
    for idx, (y0, _x0, y1, _mid) in enumerate(positioned, start=1):
        p0 = max(0, min(100, round((y0 - clip_rect.y0) / safe_ch * 100)))
        p1 = max(p0, min(100, round((y1 - clip_rect.y0) / safe_ch * 100)))
        mid_pct = (p0 + p1) / 2
        band = "top" if mid_pct < 33 else ("bottom" if mid_pct > 66 else "middle")
        hints.append(f"Image {idx}: {band} ({p0}%–{p1}% down)")
    has_content = bool(positioned or page_text_len or drawings)
    return [("image", mid) for _y0, _x0, _y1, mid in positioned], hints, has_content, clip_rect, drawings


def _prepare_pdf_page(
    book: Book,
    page_idx: int,
    title: str,
    group_title: str,
    target_language: str,
    *,
    use_text_layer: bool = True,
) -> tuple[str, Chapter | None, bytes | None, str | None, list[tuple[str, str]], list[str], PageResolver | None]:
    """Classify a PDF page, run deterministic TOC/Index extraction, or prepare hybrid text / Vision payload."""
    with pdf_doc_lock:
        doc = get_cached_pdf_doc(book.book_id, pdf_bytes=book.pdf_bytes)
        if doc is None:
            raise RuntimeError("PDF data is missing for on-demand parsing")
        page = doc[page_idx]
        spans = collect_page_spans(page)
        page_text_len = sum(len(s[4].strip()) for s in spans)
        if not spans and not page.get_images(full=True) and not page.get_drawings():
            _purge_page_media(book, page_idx)
            return "blank", None, None, None, [], [], None
        page_kind = classify_pdf_page(page, group_title, spans=spans)
        if page_kind in ("toc", "index"):
            _purge_page_media(book, page_idx)
            use_original = not target_language or target_language.lower() == "original"
            if use_original and spans:
                if page_kind == "toc":
                    heading, items = extract_toc_from_pdf_page(doc, page, book.book_id, outline_toc=book.toc, spans=spans)
                    if items:
                        return "direct", render_toc_chapter(page_idx, title, group_title, heading, items), None, None, [], [], None
                else:
                    heading, entries = extract_index_from_pdf_page(doc, page, book.book_id, spans=spans)
                    if entries:
                        return "direct", render_index_chapter(page_idx, title, group_title, heading, entries), None, None, [], [], None
                return "blank", None, None, None, [], [], None
            resolver = build_page_resolver(doc, book.book_id)
            toc_clip = _compute_content_clip_rect(page, spans)
            page_jpg = page.get_pixmap(dpi=PDF_RENDER_DPI, clip=toc_clip, alpha=False).tobytes("jpeg", jpg_quality=85)
            return page_kind, None, page_jpg, None, [], [], resolver

        img_items, img_hints, has_content, clip_rect, drawings = _extract_page_images(
            doc, page, book, page_idx, spans=spans, page_text_len=page_text_len
        )
        if not has_content:
            return "blank", None, None, None, [], [], None
        callout_probe: list[bool] = []
        if use_text_layer and not img_items:
            hybrid_md = _extract_hybrid_markdown(page, drawings, out_callout=callout_probe)
            if hybrid_md is not None:
                use_original = not target_language or target_language.lower() == "original"
                return ("direct-text" if use_original else "translate-text"), None, None, hybrid_md, [], [], None
        page_jpg = page.get_pixmap(dpi=PDF_RENDER_DPI, clip=clip_rect, alpha=False).tobytes("jpeg", jpg_quality=85)
        if callout_probe:
            has_callout = callout_probe[0]
        elif spans:
            line_boxes = [(r[0], r[1], r[2], r[3]) for r in _group_spans_into_rows(spans)]
            has_callout, _ = _inspect_prose_page_pixels(page, line_boxes)
        else:
            has_callout = False
        return ("prose-callout" if has_callout else "prose"), None, page_jpg, None, img_items, img_hints, None


async def parse_pdf_page_async(
    book: Book,
    page_idx: int,
    llm_url: str = DEFAULT_LLM_URL,
    target_language: str = DEFAULT_LANGUAGE,
    llm_model: str = DEFAULT_LLM_MODEL,
    llm_api_key: str = DEFAULT_LLM_API_KEY,
    *,
    use_text_layer: bool = True,
) -> Chapter:
    """Parse a single PDF page (deterministic TOC/Index, fast hybrid text LLM, or Vision LLM) and cache it."""
    if not (0 <= page_idx < len(book.chapters)):
        raise IndexError(f"Page index {page_idx} out of range")

    async with get_page_lock(book.book_id, page_idx):
        existing = book.chapters[page_idx]
        if existing.is_parsed:
            return existing

        t0 = time.perf_counter()
        mode, direct_chapter, page_jpg, hybrid_text, img_items, img_hints, resolver = await asyncio.to_thread(
            _prepare_pdf_page,
            book,
            page_idx,
            existing.title,
            existing.group_title,
            target_language,
            use_text_layer=use_text_layer,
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
            if mode == "direct-text" and hybrid_text is not None:
                parse_kind = "direct-text"
                md_text = hybrid_text
            elif mode == "translate-text" and hybrid_text is not None:
                parse_kind = "llm-text"
                md_text = await llm_parse_text_page_async(
                    hybrid_text,
                    llm_url=llm_url,
                    target_language=target_language,
                    llm_model=llm_model,
                    llm_api_key=llm_api_key,
                )
            elif page_jpg is not None:
                parse_kind = "llm-prose"
                md_text = await llm_parse_page_async(
                    page_jpg,
                    llm_url=llm_url,
                    target_language=target_language,
                    num_images=len(img_items),
                    img_hints=img_hints,
                    llm_model=llm_model,
                    llm_api_key=llm_api_key,
                    has_callout=(mode == "prose-callout"),
                )
            else:
                parse_kind = "blank"
                md_text = ""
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
