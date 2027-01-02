"""Document parser: orchestrates BookProfile + PageLayout PDF framework, Markdown/HTML TTS wrapping, and EPUB."""

from __future__ import annotations

import asyncio
import hashlib
import html
import io
import logging
import mimetypes
import os
import posixpath
import re
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path

import ebooklib
import pymupdf
from bs4 import BeautifulSoup, NavigableString
from ebooklib import epub

from config import (
    DEFAULT_LANGUAGE,
    LLMConfig,
    chapter_divider_label,
    is_original_language,
)
from llm import (
    PlainMarkdown,
    llm_format_glossary_page_async,
    llm_parse_page_async,
    llm_parse_structured_page_async,
    llm_parse_table_region_async,
    llm_parse_text_page_async,
    llm_refine_index_entries_async,
    llm_refine_toc_items_async,
)
from models import Book, Chapter, MediaItem, Sentence
from pdf_code import detect_code_language, normalize_lang_alias
from pdf_layout import (
    ANY_FIGURE_BOX_RE,
    CALLOUT_PREFIX_RE,
    CAPTION_PREFIX_RE,
    FIGURE_BOX_RE,
    assemble_regions_markdown,
    crop_vlm_figure_boxes,
    prepare_pdf_page_plan,
    reconcile_vision_callouts,
    strip_vision_margin_lines,
)
from pdf_profile import (
    get_or_build_book_profile,
    load_book_profile,
    maybe_verify_conventions_with_vision_async,
    save_book_profile,
)
from storage import (
    atomic_write_bytes,
    book_cache_dir,
    book_cache_path,
    book_source_pdf_path,
    get_book_generation,
    get_cached_pdf_doc,
    get_page_lock,
    load_cached_book,
    pdf_doc_lock,
    save_cached_book,
    save_cached_book_toc,
    save_cached_chapter,
    save_cover_from_image_bytes,
    save_cover_from_pdf_doc,
)
from structured_pages import (
    TocItem,
    apply_index_llm_refinement,
    apply_toc_llm_refinement,
    build_sidebar_toc,
    build_sidebar_toc_from_toc_pages,
    classify_pdf_page,
    collect_page_spans,
    extract_toc_from_pdf_page,
    parse_index_llm_output,
    parse_toc_llm_output,
    render_index_chapter,
    render_toc_chapter,
)
from structured_pages import (
    norm_ws as _normalize_whitespace,
)

logger = logging.getLogger(__name__)

_ABBREVIATIONS = frozenset({
    "mr.", "mrs.", "ms.", "dr.", "prof.", "sr.", "jr.", "st.", "vs.",
    "etc.", "e.g.", "i.e.", "fig.", "no.", "vol.", "pp.", "ch.",
    "jan.", "feb.", "mar.", "apr.", "jun.", "jul.", "aug.", "sep.",
    "sept.", "oct.", "nov.", "dec.", "u.s.", "u.k.", "a.m.", "p.m.",
})

_SENTENCE_END_RE = re.compile(r'([.!?]["\')\]]*)\s+(?=[A-Z0-9"\'(\[“‘])')
_SUB_SENTENCE_SPLIT_RE = re.compile(r"(?<=[;:—])\s+")
_FIGURE_MARKER_RE = re.compile(r"\[\[\s*(?:FIGURE|IMAGE)(?:[_\s-]*(\d+))?\s*\]\]", re.IGNORECASE)
_WORD_TOKEN_RE = re.compile(r"\S+")
_WORD_SLOT_RE = re.compile(r"\x00W(\d+)\x00")
_FENCE_SPLIT_RE = re.compile(r"((`{3,}).*?\2)", re.DOTALL)
_INLINE_CODE_SPLIT_RE = re.compile(r"(`[^`\n]+`)")
_OUTER_FENCE_RE = re.compile(r"^```(?:markdown|md)\s*\n(.*)\n```\s*$", re.DOTALL | re.IGNORECASE)
_FENCE_LANG_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_+#.-]{0,20}$")
_DISPLAY_MATH_RE = re.compile(r"\$\$(.+?)\$\$", re.DOTALL)
_INLINE_MATH_RE = re.compile(r"(?<!\\)(?<!\$)\$(?!\s)([^\n$`]+?)(?<!\s)\$(?!\$|\d)")
_CURRENCY_RE = re.compile(r"^\d[\d,.\s]*(?:[kKmMbB]|USD|EUR|GBP)?$")
_EXERCISE_HEADING_RE = re.compile(r"^(?:try it yourself|practice\s+exercises?|exercises?)\s*:?$", re.IGNORECASE)
_CODE_TITLE_RE = re.compile(
    r"^(?:(?:listing|example|snippet|file)\s+\d+(?:[.\-]\d+)*(?:[:.\s].*)?|"
    r"[\w./\\-]+\.(?:py|js|ts|jsx|tsx|html|css|json|ya?ml|toml|sh|bash|zsh|sql|rs|go|java|c|cpp|h|hpp|rb|php|md|txt|env|ini|cfg|conf|xml))$",
    re.IGNORECASE,
)
_LETTER_LIST_RE = re.compile(r"^(?:\([a-z]\)|[a-z][.)])\s+\S")
_SUP_FOOTNOTE_SKIP_RE = re.compile(r"^[\d,\s\-–—†‡*]+$")
_GH_ALERT_RE = re.compile(r"^\s*\[!(NOTE|TIP|WARNING|CAUTION|IMPORTANT)\]\s*", re.IGNORECASE)
_BLOCK_TAGS = frozenset({
    "h1", "h2", "h3", "h4", "h5", "h6", "p", "li", "blockquote", "figcaption", "dt", "dd",
})
_EPUB_DIV_BLOCK_TAGS = _BLOCK_TAGS | frozenset({"pre", "figure", "table", "ul", "ol", "div"})
_EPUB_STRIP_ATTRS = frozenset({"style", "class", "id", "width", "height", "bgcolor", "color", "align", "valign"})
_EPUB_DROP_TAGS = ("script", "style", "nav", "noscript", "iframe", "object", "embed", "link", "meta", "title", "head")


_MD_EXTRAS = ["fenced-code-blocks", "tables", "strike", "footnotes", "task_list", "code-friendly"]


@dataclass
class _InflightPageParse:
    task: asyncio.Task[tuple[Chapter, list[tuple[str, MediaItem]]]]
    waiters: int = 0


_inflight_page_parses: dict[tuple[str, int, str, bool, str, str], _InflightPageParse] = {}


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
            parent_sup = a.parent if getattr(a.parent, "name", None) == "sup" else None
            child_sup = a.find("sup") if parent_sup is None else None
            target_sup = parent_sup or child_sup
            if target_sup is not None and _SUP_FOOTNOTE_SKIP_RE.match(target_sup.get_text("", strip=True)):
                cur_cls = list(target_sup.get("class") or ())
                if "fn-ref" not in cur_cls:
                    target_sup["class"] = [*cur_cls, "fn-ref"]
            a.unwrap()

    for fig in list(soup.find_all("figure")):
        if fig.find("figcaption"):
            continue
        sib = fig.find_next_sibling()
        if sib is None or sib.name != "p":
            continue
        non_ws = _non_ws_children(sib)
        sib_text = _normalize_whitespace(sib.get_text(" ", strip=True))
        is_only_em = len(non_ws) == 1 and getattr(non_ws[0], "name", None) in ("em", "i")
        if is_only_em or (sib_text and len(sib_text) <= 260 and CAPTION_PREFIX_RE.match(sib_text)):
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
            and not CAPTION_PREFIX_RE.match(p_text)
        ):
            p.name = "h4"

    for pre in list(soup.find_all("pre")):
        code = pre.find("code")
        if code:
            for cls in code.get("class") or []:
                lang = cls[9:] if cls.startswith("language-") else cls
                if lang and lang.replace("-", "").replace("+", "").isalnum():
                    pre["data-lang"] = normalize_lang_alias(lang) or lang.lower()
                    break
        prev = pre.find_previous_sibling()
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
        wrap.append(pre.extract())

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
        # Normalize GitHub-style alert syntax (> [!TIP], > [!NOTE], > [!WARNING], > [!CAUTION], > [!IMPORTANT])
        bq_children = _non_ws_children(bq)
        if bq_children and getattr(bq_children[0], "name", None) == "p":
            first_p = bq_children[0]
            first_p_txt = first_p.get_text("", strip=False)
            am = _GH_ALERT_RE.match(first_p_txt)
            if am:
                alert_label = am.group(1).title()
                rem_len = am.end()
                for tnode in list(first_p.descendants):
                    if not isinstance(tnode, NavigableString):
                        continue
                    s_val = str(tnode)
                    if rem_len >= len(s_val):
                        rem_len -= len(s_val)
                        tnode.replace_with(NavigableString(""))
                    else:
                        tnode.replace_with(NavigableString(s_val[rem_len:].lstrip()))
                        rem_len = 0
                        break
                for empty_el in list(first_p.find_all(["strong", "b", "em"])):
                    if not empty_el.get_text(strip=True):
                        empty_el.decompose()
                hdr_p = soup.new_tag("p")
                hdr_strong = soup.new_tag("strong")
                hdr_strong.string = alert_label
                hdr_p.append(hdr_strong)
                first_p.insert_before(hdr_p)
                if not first_p.get_text(strip=True) and not first_p.find(["img", "code", "pre"]):
                    first_p.decompose()

        cls: str | None = None
        first_label = bq.find(["h1", "h2", "h3", "h4", "strong", "b"])
        if first_label is not None:
            m = CALLOUT_PREFIX_RE.match(_normalize_whitespace(first_label.get_text(" ", strip=True)))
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

    for table in list(soup.find_all("table")):
        thead = table.find("thead")
        if thead is not None:
            grouped = False
            for tr in thead.find_all("tr", recursive=False):
                ths = tr.find_all("th", recursive=False)
                if len(ths) >= 3:
                    non_empty = sum(1 for th in ths if th.get_text(strip=True))
                    if non_empty >= 1 and (len(ths) - non_empty) >= 2:
                        i = 0
                        while i < len(ths):
                            if ths[i].get_text(strip=True):
                                span = 1
                                j = i + 1
                                while j < len(ths) and not ths[j].get_text(strip=True):
                                    span += 1
                                    j += 1
                                if span > 1:
                                    ths[i]["colspan"] = str(span)
                                    grouped = True
                                    for k in range(i + 1, j):
                                        ths[k].decompose()
                                i = j
                            else:
                                i += 1
            if grouped:
                tbody = table.find("tbody")
                first_tr = tbody.find("tr", recursive=False) if tbody else None
                if first_tr is not None:
                    tds = first_tr.find_all("td", recursive=False)
                    non_empty_texts = [td.get_text(strip=True) for td in tds if td.get_text(strip=True)]
                    if non_empty_texts and all(len(t) <= 6 and not t.isdigit() for t in non_empty_texts):
                        first_tr["class"] = list(first_tr.get("class") or []) + ["table-subheader"]
        parent = table.parent
        if parent is None or "table-wrap" not in (parent.get("class") or ()):
            wrap = soup.new_tag("div", attrs={"class": "table-wrap"})
            table.replace_with(wrap)
            wrap.append(table)


_SUP_FN_CLASS_TOKENS = ("fn-ref", "fnref", "footnote", "endnote", "noteref")
_SUP_PRECEDING_PUNCT = frozenset(".!?,;:”\"’'—–")


def _is_footnote_sup(child, prev_nodes: list[NavigableString]) -> bool:
    """Return True if a <sup> tag is a footnote reference (skip in TTS) rather than a math/unit exponent like 30 m²."""
    txt = child.get_text("", strip=True)
    if not txt or not _SUP_FOOTNOTE_SKIP_RE.match(txt):
        return False
    cls_str = " ".join(child.get("class") or ()).lower()
    if any(tok in cls_str for tok in _SUP_FN_CLASS_TOKENS):
        return True
    if child.get("epub:type") in ("noteref", "footnote") or child.get("role") == "doc-noteref":
        return True
    if child.find("a") is not None:
        return True
    for node in reversed(prev_nodes):
        s = str(node).rstrip()
        if s:
            return s[-1] in _SUP_PRECEDING_PUNCT
    return False


def _direct_text_nodes(tag) -> list[NavigableString]:
    """Return non-skipped direct text nodes of `tag`, pruning nested blocks, code, and math early."""
    out: list[NavigableString] = []

    def _walk(el) -> None:
        for child in el.children:
            if isinstance(child, NavigableString):
                out.append(child)
                continue
            name = getattr(child, "name", None)
            if not name or name in _BLOCK_TAGS or name in ("pre", "table"):
                continue
            if name == "sup" and _is_footnote_sup(child, out):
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
        if tag.find_parent(["pre", "table"]):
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
            wc = len(s_text.split())
            if not wc:
                continue
            sentences.append(Sentence(sentence_id=sentence_id, text=s_text, w0=word_id, word_count=wc))
            word_id += wc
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

    def _sub_inline(m: re.Match) -> str:
        inner = m.group(1)
        if _CURRENCY_RE.match(inner):
            return m.group(0)
        return _stash(inner, False)

    def _protect_prose(seg: str) -> str:
        seg = _DISPLAY_MATH_RE.sub(lambda m: _stash(m.group(1).strip(), True), seg)
        inline_parts = _INLINE_CODE_SPLIT_RE.split(seg)
        for j in range(0, len(inline_parts), 2):
            inline_parts[j] = _INLINE_MATH_RE.sub(_sub_inline, inline_parts[j])
        return "".join(inline_parts)

    out_segments: list[str] = []
    last = 0
    for m in _FENCE_SPLIT_RE.finditer(md):
        if m.start() > last:
            out_segments.append(_protect_prose(md[last : m.start()]))
        out_segments.append(m.group(0))
        last = m.end()
    if last < len(md):
        out_segments.append(_protect_prose(md[last:]))
    return "".join(out_segments), math_slots


def _build_chapter_from_markdown(
    chapter_id: int,
    title: str,
    md_text: str,
    img_items: list[str],
    *,
    book_langs: tuple[str, ...] = (),
    reclassify_fences: bool = True,
) -> Chapter:
    """Convert Markdown to HTML via PlainMarkdown (client-side highlighting), classify code fences, inject figures & math, and wrap TTS words."""
    cleaned_md = (md_text or "").strip()
    outer_fence = _OUTER_FENCE_RE.match(cleaned_md)
    if outer_fence:
        cleaned_md = outer_fence.group(1).strip()

    fixed_lines: list[str] = []
    fence_langs: list[str] = []
    open_fence_len = 0
    open_fence_char = "`"
    open_fence_line_idx = -1
    open_bq_prefix = ""
    open_declared_lang = ""
    open_code_lines: list[str] = []
    prev_letter_ord: int | None = None

    def _finalize_open_fence() -> None:
        nonlocal open_fence_len, open_fence_line_idx, open_declared_lang
        resolved = (
            detect_code_language(open_code_lines, hint=open_declared_lang, book_langs=book_langs)
            if reclassify_fences
            else normalize_lang_alias(open_declared_lang)
        )
        if 0 <= open_fence_line_idx < len(fixed_lines):
            fixed_lines[open_fence_line_idx] = f"{open_bq_prefix}{open_fence_char * open_fence_len}{resolved}"
        if fence_langs:
            fence_langs[-1] = resolved
        open_fence_len = 0
        open_fence_line_idx = -1
        open_declared_lang = ""
        open_code_lines.clear()

    for ln in cleaned_md.splitlines():
        stripped = ln.strip()
        bq_stripped = stripped.lstrip(">").lstrip() if stripped.startswith(">") else stripped
        if bq_stripped.startswith(("```", "~~~")):
            prev_letter_ord = None
            bq_prefix = ln[: len(ln) - len(bq_stripped)]
            fchar = bq_stripped[0]
            tick_len = len(bq_stripped) - len(bq_stripped.lstrip(fchar))
            rest = bq_stripped[tick_len:].strip()
            if open_fence_len == 0:
                if fchar == "`" and rest.endswith("```") and len(rest) > 3:
                    close_ticks = len(rest) - len(rest.rstrip("`"))
                    inner = rest[:-close_ticks].strip()
                    if inner and (close_ticks != tick_len or "`" not in inner):
                        if fixed_lines and fixed_lines[-1].strip() != "" and not stripped.startswith(">"):
                            fixed_lines.append("")
                        inline_lang = detect_code_language([inner], book_langs=book_langs)
                        fence = "````" if "```" in inner else "```"
                        fixed_lines.append(f"{bq_prefix}{fence}{inline_lang}")
                        fixed_lines.append(f"{bq_prefix}{inner}")
                        fixed_lines.append(f"{bq_prefix}{fence}")
                        if not stripped.startswith(">"):
                            fixed_lines.append("")
                        fence_langs.append(inline_lang)
                        continue
                    fixed_lines.append(ln)
                    continue
                if fixed_lines and fixed_lines[-1].strip() != "" and not stripped.startswith(">"):
                    fixed_lines.append("")
                open_fence_len = tick_len
                open_fence_char = fchar
                open_bq_prefix = bq_prefix
                open_code_lines = []
                if rest and not _FENCE_LANG_RE.match(rest):
                    open_declared_lang = ""
                    open_fence_line_idx = len(fixed_lines)
                    fixed_lines.append(f"{bq_prefix}{fchar * tick_len}")
                    fixed_lines.append(f"{bq_prefix}{rest}")
                    open_code_lines.append(rest)
                    fence_langs.append("")
                else:
                    open_declared_lang = rest.lower() if rest else ""
                    open_fence_line_idx = len(fixed_lines)
                    fixed_lines.append(f"{bq_prefix}{fchar * tick_len}{open_declared_lang}")
                    fence_langs.append(open_declared_lang)
            elif fchar == open_fence_char and tick_len >= open_fence_len and not rest:
                _finalize_open_fence()
                fixed_lines.append(ln)
                if not stripped.startswith(">"):
                    fixed_lines.append("")
            else:
                open_code_lines.append(bq_stripped if open_bq_prefix else ln)
                fixed_lines.append(ln)
        elif open_fence_len > 0:
            open_code_lines.append(bq_stripped if open_bq_prefix else ln)
            fixed_lines.append(ln)
        elif ln.lstrip().startswith(">>>"):
            prev_letter_ord = None
            fixed_lines.append("\\" + ln.lstrip())
        else:
            if not bq_stripped:
                prev_letter_ord = None
            elif _LETTER_LIST_RE.match(bq_stripped):
                ch = bq_stripped[1] if bq_stripped.startswith("(") else bq_stripped[0]
                cur_ord = ord(ch)
                if (
                    prev_letter_ord is not None
                    and cur_ord == prev_letter_ord + 1
                    and fixed_lines
                    and fixed_lines[-1].strip() not in ("", ">")
                ):
                    fixed_lines.append(">" if stripped.startswith(">") else "")
                prev_letter_ord = cur_ord
            fixed_lines.append(ln)
    if open_fence_len > 0:
        close_fence = f"{open_bq_prefix}{open_fence_char * open_fence_len}"
        _finalize_open_fence()
        fixed_lines.append(close_fence)
    cleaned_md = "\n".join(fixed_lines)

    def _figure_html(media_id: str) -> str:
        return (
            f'\n\n<figure class="reader-figure">'
            f'<img src="/api/media/{html.escape(media_id)}" alt="Document figure" loading="lazy" />'
            f"</figure>\n\n"
        )

    used_img_indices: set[int] = set()
    seq_cursor = 0

    def _next_unused() -> int | None:
        nonlocal seq_cursor
        while seq_cursor < len(img_items) and seq_cursor in used_img_indices:
            seq_cursor += 1
        if seq_cursor < len(img_items):
            idx = seq_cursor
            seq_cursor += 1
            return idx
        return None

    def _replace_figure(match: re.Match) -> str:
        idx_str = match.group(1)
        chosen: int | None = None
        if idx_str is not None:
            k = int(idx_str) - 1
            if 0 <= k < len(img_items):
                if k in used_img_indices:
                    return ""
                chosen = k
            else:
                chosen = _next_unused()
        else:
            chosen = _next_unused()
        if chosen is None:
            return ""
        used_img_indices.add(chosen)
        return _figure_html(img_items[chosen])

    md_with_figs = ANY_FIGURE_BOX_RE.sub("", _FIGURE_MARKER_RE.sub(_replace_figure, cleaned_md))
    # Strip orphaned empty blockquote marker lines left when [[FIGURE_k]] splits a blockquote.
    md_lines = md_with_figs.splitlines()
    if any(ln.strip() == ">" for ln in md_lines):
        cleaned_lines: list[str] = []
        n_ln = len(md_lines)
        for li, ln in enumerate(md_lines):
            if ln.strip() == ">":
                has_prev_q = li > 0 and md_lines[li - 1].lstrip().startswith(">") and md_lines[li - 1].strip() != ">"
                has_next_q = li + 1 < n_ln and md_lines[li + 1].lstrip().startswith(">") and md_lines[li + 1].strip() != ">"
                if not (has_prev_q and has_next_q):
                    continue
            cleaned_lines.append(ln)
        md_with_figs = "\n".join(cleaned_lines)
    leftovers = "".join(_figure_html(mid) for i, mid in enumerate(img_items) if i not in used_img_indices)

    protected_md, math_slots = _protect_markdown_math(md_with_figs + leftovers)
    raw_html = PlainMarkdown(extras=_MD_EXTRAS).convert(protected_md)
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


def open_pdf_lazy(
    data: bytes,
    filename: str,
    book_id: str | None = None,
    *,
    save_cover: bool = False,
) -> Book:
    """Open a PDF with clean sidebar TOC, BookProfile, and chapter grouping; pages parse on demand."""
    doc = pymupdf.open(stream=data, filetype="pdf")
    try:
        stem = Path(filename).stem
        title = ((doc.metadata or {}).get("title") or stem).strip() or stem
        if not book_id:
            book_id = hashlib.sha256(data).hexdigest()
        raw_toc = doc.get_toc(simple=True) or []
        num_pages = len(doc)
        sidebar_toc = build_sidebar_toc(doc, book_id, raw_toc)
        if save_cover and num_pages > 0:
            save_cover_from_pdf_doc(book_id, doc)
        get_or_build_book_profile(
            doc,
            book_id,
            title=title,
            toc_titles=[t for _lv, t, _p in sidebar_toc[:60]],
            persist=save_cover,
        )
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


_STRUCTURED_GROUP_HINT_RE = re.compile(
    r"^(?:(?:brief\s+|table\s+of\s+)?contents|index|glossary(?:\s+of\s+(?:terms|key\s+terms))?|key\s+terms)\s*$",
    re.IGNORECASE,
)
_REFINED_TOC_CACHE_MAX = 64
_refined_toc_cache: dict[tuple[str, int, str, str], tuple[str | None, list[TocItem]]] = {}


def _cache_refined_toc(book_id: str, page_idx: int, cfg: LLMConfig, heading: str | None, items: list[TocItem]) -> None:
    key = (book_id, page_idx, cfg.url.strip(), cfg.model.strip())
    if len(_refined_toc_cache) >= _REFINED_TOC_CACHE_MAX and key not in _refined_toc_cache:
        _refined_toc_cache.pop(next(iter(_refined_toc_cache)), None)
    _refined_toc_cache[key] = (heading, list(items))


def _build_toc_llm_spec(items: list[TocItem]) -> list[tuple[int, int, str, str]]:
    """Build compact `(idx, level, title, page)` tuples for `llm_refine_toc_items_async`."""
    return [
        (idx, it.level, it.title, str(it.pdf_page_idx + 1) if it.pdf_page_idx is not None else it.page_label)
        for idx, it in enumerate(items)
    ]


_FALLBACK_SECTION_RE = re.compile(r"^Section\s+\d+\s+\(pp\.\s+\d+")


def _has_fallback_toc(toc: list[tuple[int, str, int]]) -> bool:
    """Return True when a book's TOC is missing or consists only of generic Section N (pp. ...) placeholders."""
    return not toc or all(_FALLBACK_SECTION_RE.match(t) for _l, t, _p in toc)


def discover_structured_pdf_pages(book: Book) -> dict[str, list[int]]:
    """Fast cached scan for TOC (front), Index, and Glossary pages in a PDF so they can be parsed first."""
    found: dict[str, list[int]] = {"toc": [], "index": [], "glossary": []}
    if book.source_format != "pdf" or not book.chapters:
        return found

    prof = load_book_profile(book.book_id)
    if prof is not None and prof.structured_pages is not None:
        return {k: list(prof.structured_pages.get(k) or ()) for k in ("toc", "index", "glossary")}

    # Skip scanning completely when the entire book is already parsed and has a real sidebar TOC.
    if not _has_fallback_toc(book.toc) and len(book.toc) >= 3 and all(ch.is_parsed for ch in book.chapters):
        return found

    num_pages = len(book.chapters)
    front_indices = list(range(min(32, num_pages)))
    back_start = max(0, num_pages - 48)
    back_indices = list(range(back_start, num_pages))
    hinted_indices = [
        i
        for i, ch in enumerate(book.chapters)
        if ch.group_title and _STRUCTURED_GROUP_HINT_RE.match(ch.group_title.strip())
    ]
    seen_candidates: list[int] = []
    seen_set: set[int] = set()
    for i in (*front_indices, *hinted_indices, *back_indices):
        if 0 <= i < num_pages and i not in seen_set:
            seen_set.add(i)
            seen_candidates.append(i)

    # Scan in small batches so pdf_doc_lock is released frequently for concurrent rendering/previews.
    toc_seen = False
    batch_size = 8
    for start in range(0, len(seen_candidates), batch_size):
        batch = seen_candidates[start : start + batch_size]
        with pdf_doc_lock:
            doc = get_cached_pdf_doc(book.book_id, pdf_bytes=book.pdf_bytes)
            if doc is None:
                return found
            for p_idx in batch:
                if p_idx >= len(doc):
                    continue
                gt = book.chapters[p_idx].group_title
                page = doc[p_idx]
                spans = collect_page_spans(page)
                kind = classify_pdf_page(
                    page,
                    gt,
                    allow_short_toc_continuation=(toc_seen and p_idx < 32),
                    spans=spans,
                )
                if kind in found:
                    found[kind].append(p_idx)
                    if kind == "toc":
                        toc_seen = True

    for k in found:
        found[k].sort()
    if prof is not None and book_cache_dir(book.book_id).is_dir():
        prof.structured_pages = {k: list(v) for k, v in found.items()}
        save_book_profile(prof)
    return found


async def refine_book_toc_with_llm_async(
    book: Book,
    toc_pages: list[int],
    *,
    llm_config: LLMConfig | None = None,
    target_language: str = DEFAULT_LANGUAGE,
    should_stop: Callable[[], bool] | None = None,
    parse_page_fn: Callable[[Book, int], Awaitable[object]] | None = None,
) -> bool:
    """Parse discovered TOC pages with the text LLM and upgrade a missing/fallback sidebar TOC."""
    if book.source_format != "pdf" or not toc_pages:
        return False
    cfg = llm_config or LLMConfig()
    if not cfg.url:
        return False
    book_gen = get_book_generation(book.book_id)

    # 1. Parse and cache each discovered TOC page first (populates _refined_toc_cache automatically).
    for p_idx in toc_pages:
        if get_book_generation(book.book_id) != book_gen or (should_stop is not None and should_stop()):
            return False
        if 0 <= p_idx < len(book.chapters) and not book.chapters[p_idx].is_parsed:
            try:
                if parse_page_fn is not None:
                    await parse_page_fn(book, p_idx)
                else:
                    await parse_pdf_page_async(
                        book,
                        p_idx,
                        target_language=target_language,
                        llm_config=cfg,
                        use_text_layer=True,
                    )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.info("Priority TOC page %d parse skipped: %s", p_idx + 1, exc)

    if should_stop is not None and should_stop():
        return False

    # 2. Rebuild the sidebar TOC when it is missing/sparse or still on fallback Section N (pp. ...) grouping.
    if not _has_fallback_toc(book.toc) and len(book.toc) >= 3:
        return False

    # Reuse already-refined TocItems from step 1 so we never call the TOC LLM twice for the same page.
    refined_pages: list[tuple[int, list[TocItem]]] = []
    missing_pages: list[int] = []
    first_heading: str | None = None
    for p_idx in toc_pages:
        cached_toc = _refined_toc_cache.get((book.book_id, p_idx, cfg.url.strip(), cfg.model.strip()))
        if cached_toc is not None:
            hd, items = cached_toc
            if first_heading is None and hd:
                first_heading = hd
            if items:
                refined_pages.append((p_idx, items))
        else:
            missing_pages.append(p_idx)

    if missing_pages:
        def _extract_raw_toc_pages() -> tuple[str | None, list[tuple[int, list[TocItem]]]]:
            out: list[tuple[int, list[TocItem]]] = []
            first_hd: str | None = None
            with pdf_doc_lock:
                doc = get_cached_pdf_doc(book.book_id, pdf_bytes=book.pdf_bytes)
                if doc is None:
                    return None, out
                for p_idx in missing_pages:
                    if not (0 <= p_idx < len(doc)):
                        continue
                    hd, items = extract_toc_from_pdf_page(doc, doc[p_idx], book.book_id, outline_toc=book.toc)
                    if items:
                        if first_hd is None and hd:
                            first_hd = hd
                        out.append((p_idx, items))
            return first_hd, out

        ext_hd, raw_pages = await asyncio.to_thread(_extract_raw_toc_pages)
        if first_heading is None and ext_hd:
            first_heading = ext_hd
        for p_idx, items in raw_pages:
            toc_spec = _build_toc_llm_spec(items)
            try:
                decisions = await llm_refine_toc_items_async(toc_spec, page_heading=first_heading, llm_config=cfg)
                refined = apply_toc_llm_refinement(items, decisions) if decisions else items
            except Exception:
                refined = items
            _cache_refined_toc(book.book_id, p_idx, cfg, first_heading, refined)
            refined_pages.append((p_idx, refined))

    if not refined_pages:
        return False
    refined_pages.sort(key=lambda item: item[0])

    new_sidebar = build_sidebar_toc_from_toc_pages(refined_pages, len(book.chapters), first_heading=first_heading)
    if len(new_sidebar) < 3 or get_book_generation(book.book_id) != book_gen:
        return False

    book.toc = new_sidebar
    grouped = _build_pdf_chapter_groups(new_sidebar, len(book.chapters))
    for ch, grp in zip(book.chapters, grouped):
        ch.group_title = grp.group_title
    saved = await asyncio.to_thread(
        save_cached_book_toc,
        book,
        target_language=target_language,
        expected_generation=book_gen,
    )
    if not saved:
        return False
    logger.info(
        "Refined sidebar TOC for %r via LLM (%d entries from %d TOC pages)",
        book.title,
        len(new_sidebar),
        len(toc_pages),
    )
    return True


async def _prepare_page_plan_async(
    book: Book,
    page_idx: int,
    existing: Chapter,
    target_language: str,
    *,
    use_text_layer: bool,
):
    """Prepare a PDF PageLayout plan on a worker thread."""
    return await asyncio.to_thread(
        prepare_pdf_page_plan,
        book,
        page_idx,
        existing.title,
        existing.group_title,
        target_language,
        use_text_layer=use_text_layer,
    )


async def _parse_pdf_page_impl(
    book: Book,
    page_idx: int,
    cfg: LLMConfig,
    target_language: str,
    *,
    use_text_layer: bool,
) -> tuple[Chapter, list[tuple[str, MediaItem]]]:
    """Execute the actual PDF page parse once under the per-page lock and persist with generation guard."""
    async with get_page_lock(book.book_id, page_idx):
        existing = book.chapters[page_idx]
        if existing.is_parsed:
            return existing, book.get_page_media(page_idx)

        book_gen = get_book_generation(book.book_id)
        t0 = time.perf_counter()
        plan = await _prepare_page_plan_async(
            book,
            page_idx,
            existing,
            target_language,
            use_text_layer=use_text_layer,
        )
        if plan.profile is not None and plan.profile.needs_conventions_vision() and cfg.url:
            prev_roles = [(ic.icon_id, ic.role) for ic in plan.profile.icons]
            updated_prof = await maybe_verify_conventions_with_vision_async(
                plan.profile,
                book.pdf_bytes,
                llm_config=cfg,
            )
            if [(ic.icon_id, ic.role) for ic in updated_prof.icons] != prev_roles:
                plan = await _prepare_page_plan_async(
                    book,
                    page_idx,
                    existing,
                    target_language,
                    use_text_layer=use_text_layer,
                )

        parse_kind = plan.mode
        parse_source = ""
        model_tag = cfg.model.strip().rsplit("/", 1)[-1] if cfg.model and cfg.model.strip() else ""
        book_langs = tuple(plan.profile.primary_code_langs) if plan.profile else ()
        chapter: Chapter | None = plan.direct_chapter if plan.mode in ("direct-toc", "direct-index") else None
        if chapter is not None:
            if plan.mode == "direct-toc":
                parse_source = "toc"
                if cfg.url and plan.toc_items:
                    try:
                        toc_spec = _build_toc_llm_spec(plan.toc_items)
                        decisions = await llm_refine_toc_items_async(
                            toc_spec,
                            page_heading=plan.toc_heading,
                            llm_config=cfg,
                        )
                        if decisions:
                            refined_items = apply_toc_llm_refinement(plan.toc_items, decisions)
                            _cache_refined_toc(book.book_id, page_idx, cfg, plan.toc_heading, refined_items)
                            chapter = render_toc_chapter(
                                page_idx,
                                existing.title,
                                existing.group_title,
                                plan.toc_heading,
                                refined_items,
                                trailing_html=plan.toc_trailing_html,
                                trailing_texts=plan.toc_trailing_texts,
                            )
                            parse_kind = "llm-toc"
                            parse_source = f"llm-toc:{model_tag}" if model_tag else "llm-toc"
                        else:
                            _cache_refined_toc(book.book_id, page_idx, cfg, plan.toc_heading, plan.toc_items)
                    except Exception as exc:
                        _cache_refined_toc(book.book_id, page_idx, cfg, plan.toc_heading, plan.toc_items)
                        logger.info("TOC text LLM refinement unavailable on page %d; using deterministic TOC (%s)", page_idx + 1, exc)
            else:
                parse_source = "index"
                if cfg.url and plan.index_entries:
                    try:
                        idx_spec = [
                            (
                                idx,
                                "H" if ent.kind == "header" else "E",
                                ent.level,
                                ent.text,
                                ", ".join(r_txt for r_txt, _p in ent.refs) + (f"; {ent.see_tail}" if ent.see_tail else ""),
                            )
                            for idx, ent in enumerate(plan.index_entries)
                        ]
                        decisions = await llm_refine_index_entries_async(idx_spec, llm_config=cfg)
                        if decisions:
                            refined_entries = apply_index_llm_refinement(plan.index_entries, decisions)
                            chapter = render_index_chapter(
                                page_idx,
                                existing.title,
                                existing.group_title,
                                plan.toc_heading,
                                refined_entries,
                            )
                            parse_kind = "llm-index"
                            parse_source = f"llm-index:{model_tag}" if model_tag else "llm-index"
                    except Exception as exc:
                        logger.info("Index text LLM refinement unavailable on page %d; using deterministic Index (%s)", page_idx + 1, exc)

        if chapter is None and plan.mode in ("vision-toc", "vision-index") and plan.page_jpg is not None:
            kind_tok = "toc" if plan.mode == "vision-toc" else "index"
            parse_kind = f"llm-{kind_tok}"
            raw_structured = await llm_parse_structured_page_async(
                plan.page_jpg,
                kind_tok,
                target_language=target_language,
                llm_config=cfg,
            )
            if kind_tok == "toc":
                heading, items = parse_toc_llm_output(raw_structured, plan.toc_resolver)
                if items:
                    chapter = render_toc_chapter(page_idx, existing.title, existing.group_title, heading, items)
                    parse_source = f"vision-toc:{model_tag}" if model_tag else "vision-toc"
            else:
                heading, entries = parse_index_llm_output(raw_structured, plan.toc_resolver)
                if entries:
                    chapter = render_index_chapter(page_idx, existing.title, existing.group_title, heading, entries)
                    parse_source = f"vision-index:{model_tag}" if model_tag else "vision-index"

        if chapter is None:
            img_items = list(plan.img_items)
            if plan.mode == "direct-glossary":
                md_text = plan.glossary_text
                parse_kind = "direct-glossary"
                parse_source = "glossary"
                need_translation = not is_original_language(target_language)
                if cfg.url and plan.glossary_text:
                    try:
                        formatted = await llm_format_glossary_page_async(
                            plan.glossary_text,
                            target_language=target_language,
                            llm_config=cfg,
                        )
                        if formatted and formatted.strip():
                            md_text = formatted.strip()
                            parse_kind = "llm-glossary"
                            parse_source = f"llm-glossary:{model_tag}" if model_tag else "llm-glossary"
                        elif need_translation:
                            raise RuntimeError("Glossary translation returned empty response")
                    except Exception as exc:
                        if need_translation:
                            raise
                        logger.info("Glossary text LLM formatting unavailable on page %d; using direct glossary (%s)", page_idx + 1, exc)
                elif need_translation:
                    raise RuntimeError("Glossary translation requires a configured LLM endpoint")
            elif plan.mode == "direct-regions":
                parse_kind = "direct-regions"
                parse_source = "text"
                md_text = assemble_regions_markdown(plan.regions)
            elif plan.mode == "translate-regions":
                parse_kind = "llm-text"
                parse_source = f"llm-text:{model_tag}" if model_tag else "llm-text"
                md_text = await llm_parse_text_page_async(
                    assemble_regions_markdown(plan.regions),
                    target_language=target_language,
                    llm_config=cfg,
                )
            elif plan.mode == "hybrid-tables":
                parse_kind = "hybrid-tables"
                parse_source = f"hybrid-table:{model_tag}" if model_tag else "hybrid-table"
                table_results = await asyncio.gather(
                    *(
                        llm_parse_table_region_async(
                            crop_jpg,
                            target_language=target_language,
                            llm_config=cfg,
                        )
                        for _ri, crop_jpg in plan.table_crops
                    )
                )
                table_mds = {ri: md for (ri, _jpg), md in zip(plan.table_crops, table_results)}
                md_text = assemble_regions_markdown(plan.regions, table_mds)
                if not is_original_language(target_language):
                    md_text = await llm_parse_text_page_async(
                        md_text,
                        target_language=target_language,
                        llm_config=cfg,
                    )
            elif plan.page_jpg is not None:
                parse_kind = "llm-prose"
                parse_source = f"vision:{model_tag}" if model_tag else "vision"
                md_text = await llm_parse_page_async(
                    plan.page_jpg,
                    target_language=target_language,
                    num_images=len(img_items),
                    img_hints=plan.img_hints,
                    llm_config=cfg,
                    has_callout=plan.has_callout,
                    admonition_labels=plan.admonition_hints or None,
                )
                if plan.clip_rect is not None and FIGURE_BOX_RE.search(md_text):
                    md_text, img_items = await asyncio.to_thread(
                        crop_vlm_figure_boxes,
                        book,
                        page_idx,
                        md_text,
                        plan.clip_rect,
                        existing_img_items=img_items,
                        existing_rects=plan.img_rects,
                    )
                md_text = strip_vision_margin_lines(md_text, plan.margin_lines or None)
                md_text = reconcile_vision_callouts(
                    md_text,
                    plan.admonition_specs or None,
                    is_original=is_original_language(target_language),
                    page_rows=plan.vision_rows or None,
                )
            else:
                parse_kind = "blank"
                parse_source = "blank"
                md_text = ""

            header_title = chapter_divider_label(existing)

            def _build_and_save() -> tuple[Chapter, list[tuple[str, MediaItem]]]:
                built = _build_chapter_from_markdown(
                    page_idx,
                    header_title,
                    md_text,
                    img_items,
                    book_langs=book_langs,
                    reclassify_fences=(plan.mode != "direct-regions"),
                )
                built.title = existing.title
                built.group_title = existing.group_title
                built.parse_source = parse_source
                if get_book_generation(book.book_id) != book_gen:
                    return built, []
                save_cached_chapter(
                    book,
                    page_idx,
                    target_language,
                    expected_generation=book_gen,
                    chapter=built,
                )
                book.chapters[page_idx] = built
                return built, book.get_page_media(page_idx)

            chapter, page_media = await asyncio.to_thread(_build_and_save)
        else:
            chapter.parse_source = parse_source
            if get_book_generation(book.book_id) == book_gen:
                await asyncio.to_thread(
                    save_cached_chapter,
                    book,
                    page_idx,
                    target_language,
                    expected_generation=book_gen,
                    chapter=chapter,
                )
                book.chapters[page_idx] = chapter
            page_media = book.get_page_media(page_idx)
        logger.info(
            "Parsed %r p.%d/%d (%s, %.2fs)",
            book.title,
            page_idx + 1,
            len(book.chapters),
            parse_kind,
            time.perf_counter() - t0,
        )
        return chapter, page_media


async def parse_pdf_page_async(
    book: Book,
    page_idx: int,
    target_language: str = DEFAULT_LANGUAGE,
    *,
    llm_config: LLMConfig | None = None,
    use_text_layer: bool = True,
) -> Chapter:
    """Parse a single PDF page via the BookProfile + PageLayout framework, deduplicated across tabs."""
    if not (0 <= page_idx < len(book.chapters)):
        raise IndexError(f"Page index {page_idx} out of range")
    if book.chapters[page_idx].is_parsed:
        return book.chapters[page_idx]

    cfg = llm_config or LLMConfig()
    dedup_key = (
        book.book_id,
        page_idx,
        (target_language or DEFAULT_LANGUAGE).strip().lower(),
        bool(use_text_layer),
        cfg.url.strip(),
        cfg.model.strip(),
    )
    entry = _inflight_page_parses.get(dedup_key)
    if entry is None or entry.task.done():
        entry = _InflightPageParse(
            task=asyncio.create_task(
                _parse_pdf_page_impl(
                    book,
                    page_idx,
                    cfg,
                    target_language,
                    use_text_layer=use_text_layer,
                )
            )
        )
        _inflight_page_parses[dedup_key] = entry
    entry.waiters += 1
    cancelled = False
    try:
        chapter, page_media = await asyncio.shield(entry.task)
    except asyncio.CancelledError:
        cancelled = True
        raise
    else:
        if book.chapters[page_idx] is not chapter:
            chapter = Chapter.from_dict(chapter.to_dict())
            book.chapters[page_idx] = chapter
        if page_media:
            for _mid, item in page_media:
                book.add_page_media(page_idx, item)
        return chapter
    finally:
        entry.waiters -= 1
        if cancelled and entry.waiters <= 0 and not entry.task.done():
            entry.task.cancel()
        if entry.waiters <= 0 and _inflight_page_parses.get(dedup_key) is entry:
            _inflight_page_parses.pop(dedup_key, None)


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

    for div in reversed(body.find_all("div")):
        if not div.find(_EPUB_DIV_BLOCK_TAGS):
            if _normalize_whitespace(div.get_text(" ", strip=True)):
                div.name = "p"

    has_content = has_media or bool(_normalize_whitespace(body.get_text(" ", strip=True)))
    return heading_title, soup, body, has_content


def _parse_epub_object(eb: epub.EpubBook, *, book_id: str, fallback_title: str) -> Book:
    """Normalize an already-opened ebooklib.EpubBook into a minReader Book."""
    dc_title = eb.get_metadata("DC", "title")
    title = dc_title[0][0].strip() if dc_title and dc_title[0] else fallback_title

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
        chapter.parse_source = "epub"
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
        if suffix == ".pdf":
            src_path = book_source_pdf_path(sha256_hex)
            if not src_path.exists():
                atomic_write_bytes(src_path, data)
                logger.info("Restored missing source PDF for cached book %r", cached.title)
        logger.info("Loaded %r (%s, %d sections) from cache", cached.title, cached.source_format, len(cached.chapters))
        return cached, True

    if suffix == ".pdf":
        book = open_pdf_lazy(data, filename, book_id=sha256_hex, save_cover=True)
        if book.chapters:
            atomic_write_bytes(book_source_pdf_path(sha256_hex), data)
            book.pdf_bytes = None
            if not is_original_language(cache_lang) and not book_cache_path(sha256_hex, DEFAULT_LANGUAGE).exists():
                # Preserve an unparsed Original skeleton only when one doesn't already exist so we never
                # wipe previously parsed Original pages when reimporting in another language.
                save_cached_book(book.unparsed_skeleton(), target_language=DEFAULT_LANGUAGE)
            save_cached_book(book, target_language=cache_lang)
        logger.info("Indexed PDF %r (%d pages, %d TOC items)", book.title, len(book.chapters), len(book.toc))
        return book, False

    eb = epub.read_epub(io.BytesIO(data), options={"ignore_ncx": True})
    book = _parse_epub_object(eb, book_id=sha256_hex, fallback_title=Path(filename).stem)
    save_cached_book(book)
    logger.info("Parsed EPUB %r (%d chapters, %d images)", book.title, len(book.chapters), len(book.media))
    return book, False
