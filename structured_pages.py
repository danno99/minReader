"""Structured page framework for PDF Table of Contents (TOC) and Back-of-Book Index pages.

Detects TOC and Index pages via PDF outline + layout geometry, extracts hierarchical entries
deterministically from PyMuPDF text/link geometry (~2 ms, 0 LLM calls on digital PDFs) with
structured LLM fallback for scanned/translated pages, resolves printed page numbers to PDF
page indices for clickable jumps, and renders clean dedicated HTML components.
"""

from __future__ import annotations

import bisect
import html
import re
import threading
from collections import Counter, OrderedDict
from dataclasses import dataclass, field

import pymupdf

from config import format_chapter_label
from models import Chapter, Sentence

TEXT_ONLY_DICT_FLAGS = pymupdf.TEXTFLAGS_DICT & ~pymupdf.TEXT_PRESERVE_IMAGES

# --- Shared patterns ---

WS_RE = re.compile(r"\s+")
_ALPHA_ONLY_RE = re.compile(r"[^a-z]+")
_COMMA_SPLIT_RE = re.compile(r"\s*,\s*")
_REF_START_RE = re.compile(r"^([a-z]{1,4}-\d{1,4}|\d{1,4}|[ivxlcdm]{1,7})", re.IGNORECASE)
_REF_RANGE_RE = re.compile(
    r"^([a-z]{1,4}-\d{1,4}|\d{1,4}|[ivxlcdm]{1,7})(?:\s*[-\u2010-\u2015\u2212]\s*([a-z]{1,4}-\d{1,4}|\d{1,4}|[ivxlcdm]{1,7}))?([fn]|ff)?$",
    re.IGNORECASE,
)
_HDR_SECTION_NUM_RE = re.compile(r"\b(?:chapter|part|section)\s+\d+\b", re.IGNORECASE)
_INT_TOKEN_RE = re.compile(r"\b\d{1,4}\b")
_INDEX_REF_ITEM = r"(?:[A-Z]-[1-9]\d{0,2}|[1-9]\d{0,3}|[ivxlcdm]{1,6})(?:\s*[-\u2010-\u2015\u2212]\s*(?:[A-Z]-[1-9]\d{0,2}|[1-9]\d{0,3}|[ivxlcdm]{1,6}))?(?:[fn]|ff)?"
_INDEX_REF_ARABIC = r"(?:[A-Z]-[1-9]\d{0,2}|[1-9]\d{0,3})(?:\s*[-\u2010-\u2015\u2212]\s*(?:[A-Z]-[1-9]\d{0,2}|[1-9]\d{0,3}))?(?:[fn]|ff)?"
_INDEX_REFS_COMMA_RE = re.compile(
    rf",\s*({_INDEX_REF_ITEM}(?:\s*,\s*{_INDEX_REF_ITEM})*)\s*$",
    re.IGNORECASE,
)
_INDEX_REFS_SPACE_RE = re.compile(
    rf"\s+({_INDEX_REF_ARABIC}(?:\s*,\s*{_INDEX_REF_ARABIC})*)\s*$",
    re.IGNORECASE,
)
_INDEX_NON_REF_PREFIX_RE = re.compile(
    r"\b(?:python|chapter|part|section|appendix|figure|fig\.|table|listing|level|stage|phase|step|version|http|tls|ssl|ipv|gpt|llama|qwen|claude|gemini|v)$",
    re.IGNORECASE,
)
_NAMED_SECTION_PREFIX_RE = re.compile(r"^(?:part|chapter|appendix|section)\b", re.IGNORECASE)
_LEADING_BULLET_RE = re.compile(r"^[•◦▪▫▸►‣⁃]\s*")
_TOC_HEADING_RE = re.compile(
    r"^(?:table\s+of\s+contents|brief\s+contents|contents\s+in\s+detail|"
    r"contents\s+at\s+a\s+glance|detailed\s+contents|contents|"
    r"list\s+of\s+(?:figures|tables|listings))\s*$",
    re.IGNORECASE,
)
_INDEX_HEADING_RE = re.compile(
    r"^(?:subject\s+index|author\s+index|general\s+index|index)\s*$",
    re.IGNORECASE,
)
_PAGE_TOKEN_RE = re.compile(
    r"^(?:\d{1,4}|(?=[ivxlc])c{0,3}(?:xc|xl|l?x{0,3})(?:ix|iv|v?i{0,3}))$",
    re.IGNORECASE,
)
_CANONICAL_TOC_HEADINGS = {
    "tableofcontents": "Table of Contents",
    "briefcontents": "Brief Contents",
    "contentsindetail": "Contents in Detail",
    "contentsataglance": "Contents at a Glance",
    "detailedcontents": "Detailed Contents",
    "contents": "Contents",
    "listoffigures": "List of Figures",
    "listoftables": "List of Tables",
    "listoflistings": "List of Listings",
}
_CANONICAL_INDEX_HEADINGS = {
    "index": "Index",
    "subjectindex": "Subject Index",
    "authorindex": "Author Index",
    "generalindex": "General Index",
}
UNMAPPED_GLYPH_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\ufffd\ue000-\uf8ff]+")
_PLAIN_INDEX_NUM_RE = re.compile(r"^\d[\d,\s\-\u2010-\u2015\u2212]*$")
_DOT_LEADER_RUN_RE = re.compile(r"\s*(?:[.\ufffd\ue000-\uf8ff]\s*){3,}")
_LEADER_SPAN_ONLY_RE = re.compile(r"^[\s.•·—–\-\x00-\x1f\x7f\ufffd\ue000-\uf8ff]+$")
_TRAILING_PAGE_SEP_RE = re.compile(
    r"(?:\s*[—–\-•·|]\s*|\s*(?:\.\s*){2,}\s*)(\d{1,4}|[ivxlcdm]{1,7})\s*$",
    re.IGNORECASE,
)
_TRAILING_PAGE_SPACE_RE = re.compile(
    r"\s+(\d{1,4}|[ivxlcdm]{1,7})\s*$",
    re.IGNORECASE,
)
_INDEX_LETTER_RE = re.compile(r"^(?:[A-Z]|Symbols?|Numbers?)$")
_INDEX_LINE_HAS_REFS_RE = re.compile(
    rf"(?:(?:,\s*|\s+){_INDEX_REF_ARABIC}(?:\s*,\s*{_INDEX_REF_ARABIC})*(?:\s*[.;]\s*see(?:\s+also)?\s+\S.*)?\s*$|,\s*[ivxlcdm]{{1,6}}\s*$|\bsee\s+(?:also\s+)?\w)",
    re.IGNORECASE,
)
_INDEX_PURE_REFS_LINE_RE = re.compile(
    rf"^(?:[1-9]\d{{0,3}}(?:\s*[-\u2010-\u2015\u2212]\s*[1-9]\d{{0,3}})?(?:[fn]|ff)?(?:\s*,\s*{_INDEX_REF_ITEM})*|[-\u2010-\u2015\u2212]\s*[1-9]\d{{0,3}}(?:\s*,\s*{_INDEX_REF_ITEM})*)(?:\s*[.;]\s*see(?:\s+also)?\s+\S.*)?\s*$",
    re.IGNORECASE,
)
_INDEX_SEE_CONT_RE = re.compile(r"^see\s+(?:also\s+)?\S", re.IGNORECASE)
_INDEX_TRAILING_SEE_RE = re.compile(r"\s*([.;])\s+(see(?:\s+also)?\s+.+)$", re.IGNORECASE)
_SEE_ALSO_RE = re.compile(r"\b(See\s+also|See)\b", re.IGNORECASE)
_PART_OR_CHAPTER_RE = re.compile(
    r"^(?:part\s+[ivxlcdm\d]+|chapter\s+\d+|appendix\s+[a-z\d]+|\d+\s+[A-Z]{2,})\b",
    re.IGNORECASE,
)
_FRONT_BACK_HEADING_RE = re.compile(
    r"^(?:cover|title\s+page|copyright|dedication|praise(?:\s+for\b.*)?|about\s+the\s+authors?(?:.*)?|contributors|"
    r"preface(?:\s+to\b.*)?|foreword|acknowledgments?|introduction|prologue|epilogue|afterword|"
    r"brief\s+contents|contents(?:\s+in\s+detail)?|table\s+of\s+contents|"
    r"other\s+books(?:\s+you\s+may\s+enjoy)?|credits|glossary|bibliography|references|colophon|index)$",
    re.IGNORECASE,
)
_BRIEF_TOC_HEADING_RE = re.compile(
    r"^(?:brief\s+contents|contents\s+at\s+a\s+glance|short\s+contents)\s*$",
    re.IGNORECASE,
)
_GLOSSARY_HEADING_RE = re.compile(
    r"^(?:glossary(?:\s+of\s+(?:terms|key\s+terms))?|key\s+terms)\s*$",
    re.IGNORECASE,
)
_BARE_SECTION_NUM_RE = re.compile(
    r"^(?:\d{1,3}|[ivxlcdm]{1,5}|(?:part|chapter|appendix|section)\s+[\divxlcdmA-Z]{1,5})\.?$",
    re.IGNORECASE,
)
_CHAPTER_LIKE_RE = re.compile(
    r"^(?:part\s+[ivxlcdm\d]+|chapter\s+\d+|appendix\s+[a-z\d]+|\d{1,2}[.:]\s+\S|\d{1,2}\s+[A-Z])",
    re.IGNORECASE,
)
_PROMO_NOISE_RE = re.compile(r"\bjoin\s+[\d,]+\+?\s+subscribers\b", re.IGNORECASE)
_ROMAN_VALS = {"i": 1, "v": 5, "x": 10, "l": 50, "c": 100, "d": 500, "m": 1000}

TOC_LLM_SYSTEM_PROMPT = (
    "You extract Table of Contents pages into strict pipe-delimited lines.\n"
    "- If the page starts with a heading like 'Table of Contents' or 'Brief Contents', output: H|<heading>\n"
    "- For every entry, output one line: LEVEL|TITLE|PAGE\n"
    "  where LEVEL is 0 for parts/chapters, 1 for main sections, 2 for subsections, 3 for deeper items.\n"
    "- Omit dot leaders, bullets, and running headers/footers. Leave PAGE empty if an entry has no page number.\n"
    "- If the page is blank or has no Table of Contents entries, output an empty string.\n"
    "- Output ONLY those lines—no Markdown, no fences, no commentary."
)

INDEX_LLM_SYSTEM_PROMPT = (
    "You extract Back-of-Book Index pages in strict column-by-column alphabetical order.\n"
    "- For an alphabetical letter header (e.g. A, B, Symbols), output: H|<letter>\n"
    "- For each entry, output one line: LEVEL|TERM|REFS\n"
    "  where LEVEL is 0 for main terms, 1 for indented sub-entries, 2 for sub-sub-entries,\n"
    "  TERM is the indexed term (including any 'See' / 'See also' cross-reference), and REFS is the comma-separated page numbers/ranges (or empty).\n"
    "- Merge wrapped continuation lines into one entry. Omit running page headers/footers.\n"
    "- If the page is blank or has no Index entries, output an empty string.\n"
    "- Output ONLY those lines—no Markdown, no fences, no commentary."
)


def norm_ws(text: str) -> str:
    return WS_RE.sub(" ", text).strip()


def is_visible_drawing(d: dict, pw: float, ph: float) -> bool:
    """Return True if a PyMuPDF drawing dict paints visible ink (skips invisible paths and huge white backdrops)."""
    dr = d.get("rect")
    if dr is None:
        return False
    fill = d.get("fill")
    stroke = d.get("color")
    fill_op = d.get("fill_opacity")
    stroke_op = d.get("stroke_opacity")
    has_fill = fill is not None and (fill_op is None or float(fill_op) > 0.02)
    has_stroke = stroke is not None and (stroke_op is None or float(stroke_op) > 0.02)
    if not has_fill and not has_stroke:
        return False
    if not has_stroke and has_fill:
        if all(float(c) >= 0.985 for c in fill):
            return False
        if dr.width >= pw * 0.90 and dr.height >= ph * 0.90 and all(float(c) >= 0.85 for c in fill):
            return False
    return True


def iter_horizontal_rule_rects(
    drawings: list[dict],
    pw: float,
    ph: float,
    *,
    max_height: float = 3.0,
) -> list[tuple[float, float, float, float]]:
    """Yield (x0, y0, x1, y1) for visible horizontal rules, unpacking batched multi-line PyMuPDF drawings."""
    out: list[tuple[float, float, float, float]] = []
    for d in drawings:
        dr = d.get("rect")
        if dr is None or not is_visible_drawing(d, pw, ph):
            continue
        if dr.height <= max_height:
            out.append((dr.x0, dr.y0, dr.x1, dr.y1))
            continue
        for it in d.get("items") or ():
            op = it[0] if it else ""
            if op == "l" and len(it) >= 3:
                p1, p2 = it[1], it[2]
                if abs(p1.y - p2.y) <= 1.5:
                    out.append((min(p1.x, p2.x), min(p1.y, p2.y), max(p1.x, p2.x), max(p1.y, p2.y)))
            elif op == "re" and len(it) >= 2:
                rr = it[1]
                if rr.height <= max_height:
                    out.append((rr.x0, rr.y0, rr.x1, rr.y1))
    return out


def _match_canonical_heading(text: str, table: dict[str, str]) -> str | None:
    """Match a possibly letter-spaced display heading (e.g. 'CON T E N T S IN DE TA IL') to its canonical title."""
    return table.get(_ALPHA_ONLY_RE.sub("", text.lower()))


def _is_valid_page_token(tok: str) -> bool:
    return _parse_page_token(tok) is not None


def _parse_page_token(tok: str) -> int | None:
    t = tok.strip()
    if not t:
        return None
    if t.isdigit():
        val = int(t)
        return val if 1 <= val <= 4000 else None
    s = t.lower()
    if not _PAGE_TOKEN_RE.match(s):
        return None
    total = 0
    prev = 0
    for ch in reversed(s):
        v = _ROMAN_VALS[ch]
        total = total - v if v < prev else total + v
        prev = v
    return total if 1 <= total <= 250 else None


# --- Data Models ---


@dataclass(slots=True)
class TocItem:
    level: int
    title: str
    page_label: str = ""
    pdf_page_idx: int | None = None
    is_heading: bool = False
    is_bold: bool = False
    is_italic: bool = False


@dataclass(slots=True)
class IndexEntry:
    kind: str  # "header" or "entry"
    text: str
    level: int = 0
    refs: list[tuple[str, int | None]] = field(default_factory=list)
    see_tail: str = ""


@dataclass(slots=True)
class _VisualRow:
    x0: float
    y0: float
    x1: float
    y1: float
    text: str
    size: float
    is_bold: bool
    is_italic: bool
    spans: list[tuple[float, float, str, float, bool, bool]]


# --- Printed-Page to PDF-Page Resolver ---


_TOC_NON_PAGE_PREFIX_RE = re.compile(
    r"\b(?:chapter|part|section|figure|table|listing|exercise|version|"
    r"windows|python|ios|android|linux|macos|os|http|tls)$",
    re.IGNORECASE,
)
_OUTLINE_NORM_RE = re.compile(r"[^\w.]+")
_APPENDIX_HEADING_RE = re.compile(r"^(?:[Cc]hapter|[Aa]ppendix|CHAPTER|APPENDIX)\s+([A-Z])(?:\b|[\s:.\-–—])")
_APPENDIX_SUBSEC_RE = re.compile(r"^([A-Z])\.(\d+(?:\.\d+)*)\b")
_NUM_SUBSEC_RE = re.compile(r"^(\d+\.\d+(?:\.\d+)*)\b")
_MAIN_CHAPTER_RE = re.compile(r"^chapter\s+(\d+)\b", re.IGNORECASE)
_PART_NUM_RE = re.compile(r"^part\s+([ivxlcdm]+|\d+|one|two|three|four|five|six|seven|eight|nine|ten)\b", re.IGNORECASE)


def _norm_outline_title(text: str) -> str:
    return WS_RE.sub(" ", _OUTLINE_NORM_RE.sub(" ", (text or "").lower())).strip()


def _outline_code_key(text: str) -> str:
    t = norm_ws(text)
    m = _APPENDIX_SUBSEC_RE.match(t)
    if m:
        return f"{m.group(1).lower()}.{m.group(2)}"
    m = _NUM_SUBSEC_RE.match(t)
    if m:
        return m.group(1)
    m = _APPENDIX_HEADING_RE.match(t)
    if m and (m.group(1) != "I" or t.lower().startswith("appendix")):
        return f"app:{m.group(1).lower()}"
    m = _MAIN_CHAPTER_RE.match(t)
    if m:
        return f"chap:{m.group(1)}"
    m = _PART_NUM_RE.match(t)
    if m:
        return f"part:{m.group(1).lower()}"
    return ""


class PageResolver:
    """Resolves printed page numbers (arabic, roman, or section-prefixed) & outline titles to 0-based PDF indices."""

    def __init__(
        self,
        num_pages: int,
        label_map: dict[str, int] | None = None,
        arabic_offset: int | None = None,
        outline_by_title: dict[str, list[int]] | None = None,
        outline_by_code: dict[str, list[int]] | None = None,
    ) -> None:
        self.num_pages = num_pages
        self.label_map: dict[str, int] = label_map or {}
        self.arabic_offset: int | None = arabic_offset
        self.outline_by_title: dict[str, list[int]] = outline_by_title or {}
        self.outline_by_code: dict[str, list[int]] = outline_by_code or {}

    def _pick_outline_page(self, candidates: list[int] | None, min_idx: int, *, allow_backward: bool = False) -> int | None:
        if not candidates:
            return None
        for p in candidates:
            if p >= min_idx:
                return p
        return candidates[0] if (allow_backward and len(candidates) == 1) else None

    def match_outline(self, title: str, *, min_idx: int = 0) -> int | None:
        """Correlate a printed TOC title with the PDF's embedded outline (exact title or section code)."""
        if not title or (not self.outline_by_title and not self.outline_by_code):
            return None
        nt = _norm_outline_title(title)
        if nt in self.outline_by_title:
            hit = self._pick_outline_page(self.outline_by_title[nt], min_idx)
            if hit is not None:
                return hit
        code = _outline_code_key(title)
        if code and code in self.outline_by_code:
            return self._pick_outline_page(self.outline_by_code[code], min_idx, allow_backward=True)
        return None

    def resolve_toc_sequence(self, entries: list[tuple[str, str, int | None]]) -> list[int | None]:
        """Resolve an ordered list of (title, page_label, link_dest) correlating outline, /PageLabels, and local appendix offsets."""
        out: list[int | None] = []
        active_prefix = ""
        section_anchor: int | None = None
        last_pdf_idx = 0

        for title, page_lbl, link_dest in entries:
            m_app = _APPENDIX_HEADING_RE.match(title)
            if m_app and (
                m_app.group(1) != "I"
                or title.lower().startswith("appendix")
                or f"app:{m_app.group(1).lower()}" in self.outline_by_code
                or f"{m_app.group(1).lower()}-1" in self.label_map
            ):
                letter = m_app.group(1).lower()
                active_prefix = f"{letter}-"
                section_anchor = self._pick_outline_page(self.outline_by_code.get(f"app:{letter}"), 0)
                if section_anchor is None:
                    section_anchor = self.label_map.get(f"{letter}-1")
            else:
                m_sub = _APPENDIX_SUBSEC_RE.match(title)
                if m_sub:
                    letter = m_sub.group(1).lower()
                    if active_prefix != f"{letter}-":
                        active_prefix = f"{letter}-"
                        section_anchor = self._pick_outline_page(self.outline_by_code.get(f"app:{letter}"), 0)
                        if section_anchor is None:
                            section_anchor = self.label_map.get(f"{letter}-1")
                elif (
                    _FRONT_BACK_HEADING_RE.match(title)
                    or _MAIN_CHAPTER_RE.match(title)
                    or (
                        active_prefix
                        and page_lbl.isdigit()
                        and int(page_lbl) >= 150
                        and f"{active_prefix}{page_lbl}" not in self.label_map
                    )
                ):
                    active_prefix = ""
                    section_anchor = None

            min_idx = max(0, max(section_anchor if section_anchor is not None else 0, last_pdf_idx) - 2)
            pdf_idx = link_dest
            if pdf_idx is None:
                pdf_idx = self.match_outline(title, min_idx=min_idx)
            if pdf_idx is None and active_prefix and page_lbl:
                pdf_idx = self.resolve(f"{active_prefix}{page_lbl}")
            if (
                pdf_idx is None
                and active_prefix
                and section_anchor is not None
                and page_lbl.isdigit()
                and int(page_lbl) <= 120
            ):
                cand = section_anchor + int(page_lbl) - 1
                if 0 <= cand < self.num_pages:
                    pdf_idx = cand
            if pdf_idx is None and page_lbl:
                pdf_idx = self.resolve(page_lbl)

            if pdf_idx is not None:
                if m_app and section_anchor is None:
                    section_anchor = pdf_idx
                if pdf_idx >= last_pdf_idx or active_prefix:
                    last_pdf_idx = pdf_idx
            out.append(pdf_idx)
        return out

    def resolve(self, page_label: str) -> int | None:
        raw = page_label.strip()
        if not raw:
            return None
        # For ranges like "33–45" or "14f", jump to the starting page number.
        m = _REF_START_RE.match(raw)
        if not m:
            return None
        tok = m.group(1)
        low = tok.lower()
        if low in self.label_map:
            idx = self.label_map[low]
            return idx if 0 <= idx < self.num_pages else None
        if tok.isdigit() and self.arabic_offset is not None:
            idx = int(tok) + self.arabic_offset
            return idx if 0 <= idx < self.num_pages else None
        return None

    def resolve_ref(self, ref_token: str) -> tuple[str, int | None]:
        """Resolve a single page or range (e.g. '3–5') to (PDF display label, start 0-based pdf_idx)."""
        raw = ref_token.strip()
        if not raw:
            return "", None
        m = _REF_RANGE_RE.match(raw)
        if not m:
            idx = self.resolve(raw)
            return (str(idx + 1) if idx is not None else raw), idx
        start_idx = self.resolve(m.group(1))
        if start_idx is None:
            return raw, None
        suffix = m.group(3) or ""
        if m.group(2):
            end_idx = self.resolve(m.group(2))
            if end_idx is not None and end_idx >= start_idx:
                return f"{start_idx + 1}–{end_idx + 1}{suffix}", start_idx
        return f"{start_idx + 1}{suffix}", start_idx


_RESOLVER_CACHE_MAX = 64
_resolver_lock = threading.Lock()
_resolver_cache: OrderedDict[str, PageResolver] = OrderedDict()


def evict_page_resolver(book_id: str | None = None) -> None:
    with _resolver_lock:
        if book_id is None:
            _resolver_cache.clear()
        else:
            _resolver_cache.pop(book_id, None)


def _probe_margin_offset(doc: pymupdf.Document) -> int | None:
    """Estimate pdf_idx - printed_page by sampling header/footer page numbers on body pages."""
    n = len(doc)
    if n < 4:
        return None
    sample_indices = sorted({max(0, min(n - 1, int(n * frac))) for frac in (0.22, 0.34, 0.46, 0.58, 0.70, 0.80, 0.88)})
    deltas: Counter[int] = Counter()
    for p_idx in sample_indices:
        page = doc[p_idx]
        ph = max(1.0, page.rect.height)
        for blk in page.get_text("dict", flags=TEXT_ONLY_DICT_FLAGS).get("blocks", ()):
            if blk.get("type") != 0:
                continue
            for ln in blk.get("lines", ()):
                bbox = ln.get("bbox")
                if not bbox:
                    continue
                y_mid = (bbox[1] + bbox[3]) / 2.0
                if 0.10 * ph < y_mid < 0.90 * ph:
                    continue
                txt = norm_ws("".join(sp.get("text", "") for sp in ln.get("spans", ())))
                cleaned_hdr = _HDR_SECTION_NUM_RE.sub("", txt)
                nums = [int(tok) for tok in _INT_TOKEN_RE.findall(cleaned_hdr) if 1 <= int(tok) <= n + 50]
                if len(nums) == 1:
                    delta = p_idx - nums[0]
                    if -20 <= delta <= n:
                        deltas[delta] += 1
    if not deltas:
        return None
    best_delta, count = deltas.most_common(1)[0]
    return best_delta if count >= 2 else None


def _to_roman(n: int) -> str:
    if n <= 0 or n >= 4000:
        return str(n)
    out: list[str] = []
    for val, sym in (
        (1000, "m"), (900, "cm"), (500, "d"), (400, "cd"),
        (100, "c"), (90, "xc"), (50, "l"), (40, "xl"),
        (10, "x"), (9, "ix"), (5, "v"), (4, "iv"), (1, "i"),
    ):
        while n >= val:
            out.append(sym)
            n -= val
    return "".join(out)


def _format_page_label(style: str, num: int, prefix: str) -> str:
    if style == "D":
        body = str(num)
    elif style in ("r", "R"):
        body = _to_roman(num)
    elif style in ("a", "A") and num >= 1:
        letter = chr(ord("a") + ((num - 1) % 26))
        body = letter * (((num - 1) // 26) + 1)
    else:
        body = ""
    return f"{prefix}{body}".strip().lower()


def build_page_resolver(doc: pymupdf.Document, book_id: str) -> PageResolver:
    """Build or retrieve a cached PageResolver using PDF /PageLabels rules (O(rules), no full-doc page load) and margin probing."""
    with _resolver_lock:
        cached = _resolver_cache.get(book_id)
        if cached is not None:
            _resolver_cache.move_to_end(book_id)
            return cached

    num_pages = len(doc)
    label_map: dict[str, int] = {}
    raw_rules = doc.get_page_labels() or []
    # Treat a single trivial default rule (1-based decimal from page 0 with no prefix) as uncustom.
    is_trivial_default = (
        len(raw_rules) == 1
        and int(raw_rules[0].get("startpage", 0)) == 0
        and str(raw_rules[0].get("style") or "") == "D"
        and int(raw_rules[0].get("firstpagenum", 1)) == 1
        and not str(raw_rules[0].get("prefix") or "")
    )
    has_custom_labels = bool(raw_rules) and not is_trivial_default
    if has_custom_labels:
        sorted_rules = sorted(raw_rules, key=lambda r: int(r.get("startpage", 0)))
        for idx, rule in enumerate(sorted_rules):
            start_p = max(0, int(rule.get("startpage", 0)))
            end_p = (
                min(num_pages, int(sorted_rules[idx + 1].get("startpage", num_pages)))
                if idx + 1 < len(sorted_rules)
                else num_pages
            )
            style = str(rule.get("style") or "")
            first_num = int(rule.get("firstpagenum", 1))
            prefix = str(rule.get("prefix") or "")
            for p_i in range(start_p, end_p):
                lbl = _format_page_label(style, first_num + (p_i - start_p), prefix)
                if lbl and lbl not in label_map:
                    label_map[lbl] = p_i

    arabic_offset = None if has_custom_labels else _probe_margin_offset(doc)
    outline_by_title: dict[str, list[int]] = {}
    outline_by_code: dict[str, list[int]] = {}
    try:
        for _lvl, raw_t, p1 in doc.get_toc(simple=True) or ():
            p0 = int(p1) - 1
            if not raw_t or not (0 <= p0 < num_pages):
                continue
            nt = _norm_outline_title(str(raw_t))
            if nt:
                outline_by_title.setdefault(nt, []).append(p0)
            code = _outline_code_key(str(raw_t))
            if code:
                outline_by_code.setdefault(code, []).append(p0)
    except Exception:
        pass
    resolver = PageResolver(
        num_pages=num_pages,
        label_map=label_map,
        arabic_offset=arabic_offset,
        outline_by_title=outline_by_title,
        outline_by_code=outline_by_code,
    )
    with _resolver_lock:
        _resolver_cache[book_id] = resolver
        _resolver_cache.move_to_end(book_id)
        while len(_resolver_cache) > _RESOLVER_CACHE_MAX:
            _resolver_cache.popitem(last=False)
    return resolver


# --- Low-level PyMuPDF Geometry Helpers ---


PageSpan = tuple[float, float, float, float, str, float, bool, bool]

_BOLD_FONT_KEYWORDS = ("bold", "heavy", "black", "demi", "semibold")
_ITALIC_FONT_KEYWORDS = ("italic", "oblique", "slant")


def is_bold_font(font: str, flags: int) -> bool:
    if flags & 16:
        return True
    fl = font.lower()
    return any(kw in fl for kw in _BOLD_FONT_KEYWORDS)


def is_italic_font(font: str, flags: int) -> bool:
    if flags & 2:
        return True
    fl = font.lower()
    return any(kw in fl for kw in _ITALIC_FONT_KEYWORDS)


def collect_page_spans(page: pymupdf.Page, *, text_dict: dict | None = None) -> list[PageSpan]:
    """Return raw text spans (x0, y0, x1, y1, text, size, is_bold, is_italic) on `page`."""
    out: list[PageSpan] = []
    raw_dict = page.get_text("dict", flags=TEXT_ONLY_DICT_FLAGS) if text_dict is None else text_dict
    for blk in raw_dict.get("blocks", ()):
        if blk.get("type") != 0:
            continue
        for ln in blk.get("lines", ()):
            for sp in ln.get("spans", ()):
                txt = sp.get("text", "")
                if not txt or not txt.strip():
                    continue
                bbox = sp.get("bbox")
                if not bbox:
                    continue
                flags = int(sp.get("flags", 0))
                font_name = str(sp.get("font", ""))
                out.append(
                    (
                        bbox[0],
                        bbox[1],
                        bbox[2],
                        bbox[3],
                        txt,
                        float(sp.get("size", 10.0)),
                        is_bold_font(font_name, flags),
                        is_italic_font(font_name, flags),
                    )
                )
    return out


_RUNNING_HDR_LEFT_NUM_RE = re.compile(r"^(?:[A-Z]{1,3}-\d{1,4}|\d{1,4}|[ivxlcdm]{1,7})\s+(.+)$", re.IGNORECASE)
_RUNNING_HDR_RIGHT_NUM_RE = re.compile(r"^(.+?)\s+(?:[A-Z]{1,3}-\d{1,4}|\d{1,4}|[ivxlcdm]{1,7})$", re.IGNORECASE)
_RUNNING_PIPE_LEFT_RE = re.compile(r"^(?:[A-Z]{1,3}-\d{1,4}|\d{1,5}|[ivxlcdm]{1,7})\s*[|│¦/]\s*\S", re.IGNORECASE)
_RUNNING_PIPE_RIGHT_RE = re.compile(r"\S\s*[|│¦/]\s*(?:[A-Z]{1,3}-\d{1,4}|\d{1,5}|[ivxlcdm]{1,7})$", re.IGNORECASE)
_PAGE_FRAC_RE = re.compile(r"^\d{1,4}\s*/\s*\d{1,4}$")
_ISO_DATE_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
_URL_SCHEME_RE = re.compile(r"\b(?:https?|file)://", re.IGNORECASE)


def _detect_margin_rules(
    page: pymupdf.Page,
    rows: list[_VisualRow],
    pw: float,
    ph: float,
    median_size: float,
    *,
    drawings: list[dict] | None = None,
) -> tuple[float | None, float | None]:
    """Detect wide running header/footer horizontal rules in the outer top/bottom margins of a TOC/Index page."""
    try:
        src_draws = page.get_drawings() if drawings is None else drawings
    except Exception:
        return None, None
    top_cand: float | None = None
    bot_cand: float | None = None
    for rx0, ry0, rx1, ry1 in iter_horizontal_rule_rects(src_draws, pw, ph, max_height=3.0):
        if (rx1 - rx0) < pw * 0.45:
            continue
        ry = (ry0 + ry1) * 0.5
        if 0.03 * ph <= ry <= 0.14 * ph:
            above = [r for r in rows if r.y1 <= ry + 2.0]
            if 1 <= len(above) <= 2 and all(
                r.size <= median_size * 1.15 and not _DOT_LEADER_RUN_RE.search(r.text) for r in above
            ):
                if top_cand is None or ry > top_cand:
                    top_cand = ry
        elif 0.80 * ph <= ry <= 0.96 * ph:
            below = [r for r in rows if r.y0 >= ry - 2.0]
            if 1 <= len(below) <= 2 and all(
                r.size <= median_size * 1.15
                and not _DOT_LEADER_RUN_RE.search(r.text)
                and not (_INDEX_REFS_COMMA_RE.search(r.text) and len(r.text) > 22)
                for r in below
            ):
                if bot_cand is None or ry < bot_cand:
                    bot_cand = ry
    return top_cand, bot_cand


def _is_margin_artifact(
    row: _VisualRow,
    ph: float,
    median_size: float,
    *,
    top_rule_y: float | None = None,
    bottom_rule_y: float | None = None,
) -> bool:
    """Return True if a row in the top/bottom margin looks like a running header, footer, or page number."""
    if top_rule_y is not None and row.y1 <= top_rule_y + 2.0:
        return True
    if bottom_rule_y is not None and row.y0 >= bottom_rule_y - 2.0:
        return True
    y_mid = (row.y0 + row.y1) / 2.0
    in_top = y_mid < 0.135 * ph
    in_bottom = y_mid > 0.835 * ph
    if not (in_top or in_bottom):
        return False
    txt = row.text.strip()
    if not txt:
        return True
    if _PAGE_TOKEN_RE.match(txt) and (y_mid < 0.11 * ph or y_mid > 0.86 * ph):
        return True
    # Catch short single-token footer/header page numbers even with shifted/corrupted small-caps CMaps (e.g. xxi -> YYJ)
    if (y_mid > 0.90 * ph or y_mid < 0.065 * ph) and " " not in txt and len(txt) <= 6 and row.size <= median_size * 1.15:
        return True
    # Browser/Chrome print-to-PDF running headers (filename + YYYY-MM-DD / URL) and footers ("3 / 157")
    if row.size <= median_size * 1.05:
        if (y_mid > 0.90 * ph or y_mid < 0.065 * ph) and _PAGE_FRAC_RE.match(txt):
            return True
        if (y_mid < 0.065 * ph or y_mid > 0.935 * ph) and (
            _ISO_DATE_RE.search(txt) or _URL_SCHEME_RE.search(txt)
        ):
            return True
    if row.size <= median_size * 1.15 and len(txt) <= 84:
        # Pipe/bar-delimited running headers/footers (e.g. O'Reilly "x | Table of Contents", "412 | Index", "Index | 413")
        if _RUNNING_PIPE_LEFT_RE.match(txt) or _RUNNING_PIPE_RIGHT_RE.search(txt):
            return True
        has_dots = bool(_DOT_LEADER_RUN_RE.search(txt))
        # Running TOC/Index header or footer paired with a page token (including CMap-shifted tokens like "YYJJ Contents")
        parts = txt.split(None, 1)
        if len(parts) == 2 and len(parts[0]) <= 7:
            label = parts[1].strip(" .•·—–-|│¦/")
            if _TOC_HEADING_RE.match(label) or _INDEX_HEADING_RE.match(label):
                return True
        rparts = txt.rsplit(None, 1)
        if len(rparts) == 2 and len(rparts[1]) <= 7:
            label = rparts[0].strip(" .•·—–-|│¦/")
            if _TOC_HEADING_RE.match(label):
                return True
            if _INDEX_HEADING_RE.match(label) and not has_dots and (
                in_top or row.size <= median_size * 0.96 or y_mid > 0.895 * ph
            ):
                return True
        # Bare running header/footer like "Contents", "Table of Contents", or "Index" (keep larger bold page titles)
        if _TOC_HEADING_RE.match(txt) or _INDEX_HEADING_RE.match(txt):
            if in_top and (row.is_italic or y_mid < 0.08 * ph):
                return True
            if in_bottom and not has_dots and (
                _TOC_HEADING_RE.match(txt) or row.size <= median_size * 0.96 or y_mid > 0.895 * ph
            ):
                return True
        # General small running header/footer with page number in outer margin (e.g. "viii  Book Title", "Book Title  ix")
        if not has_dots and row.size <= median_size * 0.96:
            if y_mid < 0.09 * ph and (_RUNNING_HDR_LEFT_NUM_RE.match(txt) or _RUNNING_HDR_RIGHT_NUM_RE.match(txt)):
                return True
            if y_mid > 0.86 * ph and _RUNNING_HDR_LEFT_NUM_RE.match(txt):
                return True
            if y_mid > 0.895 * ph and row.size <= median_size * 0.94 and _RUNNING_HDR_RIGHT_NUM_RE.match(txt):
                return True
    return False


def _merge_spans_into_rows(
    spans: list[PageSpan],
    y_tol: float = 3.5,
) -> list[_VisualRow]:
    """Group horizontally aligned spans sharing a baseline into sorted visual rows (O(N log N))."""
    if not spans:
        return []
    ordered = sorted(spans, key=lambda s: ((s[1] + s[3]) * 0.5, s[0]))
    groups: list[list[PageSpan]] = []
    g_ysum = 0.0
    g_cnt = 0
    for sp in ordered:
        y_mid = (sp[1] + sp[3]) * 0.5
        if groups and abs(y_mid - (g_ysum / g_cnt)) <= y_tol:
            groups[-1].append(sp)
            g_ysum += y_mid
            g_cnt += 1
        else:
            groups.append([sp])
            g_ysum = y_mid
            g_cnt = 1

    rows: list[_VisualRow] = []
    for grp in groups:
        grp.sort(key=lambda s: s[0])
        parts: list[str] = []
        prev_x1: float | None = None
        prev_sz = 10.0
        for x0, _y0, x1, _y1, txt, sz, _b, _it in grp:
            space_thresh = max(1.6, min(prev_sz, sz) * 0.22)
            if prev_x1 is not None and x0 - prev_x1 > space_thresh and parts and not parts[-1].endswith(" ") and not txt.startswith(" "):
                parts.append(" ")
            parts.append(txt)
            prev_x1 = max(prev_x1, x1) if prev_x1 is not None else x1
            prev_sz = sz
        merged_text = norm_ws("".join(parts))
        if not merged_text:
            continue
        non_dot = [s for s in grp if not _DOT_LEADER_RUN_RE.fullmatch(s[4].strip()) and s[4].strip() != "."]
        ref_spans = non_dot or grp
        total_chars = sum(len(s[4].strip()) for s in ref_spans) or 1
        bold_chars = sum(len(s[4].strip()) for s in ref_spans if s[6])
        italic_chars = sum(len(s[4].strip()) for s in ref_spans if s[7])
        max_size = max(s[5] for s in ref_spans)
        rows.append(
            _VisualRow(
                x0=min(s[0] for s in grp),
                y0=min(s[1] for s in grp),
                x1=max(s[2] for s in grp),
                y1=max(s[3] for s in grp),
                text=merged_text,
                size=max_size,
                is_bold=bold_chars >= total_chars * 0.55,
                is_italic=italic_chars >= total_chars * 0.65,
                spans=[(s[0], s[2], s[4], s[5], s[6], s[7]) for s in grp],
            )
        )
    return rows


def _extract_goto_links(page: pymupdf.Page) -> list[tuple[pymupdf.Rect, int]]:
    """Return internal LINK_GOTO / LINK_NAMED (rect, 0-based dest page) annotations on `page`."""
    links: list[tuple[pymupdf.Rect, int]] = []
    named_map: dict | None = None
    doc = getattr(page, "parent", None)
    num_pages = len(doc) if doc is not None else 0

    def _resolve_name(name: str) -> int | None:
        nonlocal named_map
        if not name:
            return None
        if named_map is None:
            named_map = doc.resolve_names() if doc is not None and hasattr(doc, "resolve_names") else {}
        if not isinstance(named_map, dict):
            return None
        dest = named_map.get(name) or named_map.get(name.lstrip("#"))
        if isinstance(dest, dict) and isinstance(dest.get("page"), int):
            p = int(dest["page"])
            if 0 <= p < (num_pages or p + 1):
                return p
        return None

    try:
        for lk in page.get_links() or ():
            rect = lk.get("from")
            if rect is None:
                continue
            kind = lk.get("kind")
            if kind == pymupdf.LINK_GOTO:
                pg = lk.get("page")
                if isinstance(pg, int) and 0 <= pg < (num_pages or pg + 1):
                    links.append((pymupdf.Rect(rect), int(pg)))
                else:
                    dest_p = _resolve_name(str(lk.get("nameddest") or lk.get("name") or ""))
                    if dest_p is not None:
                        links.append((pymupdf.Rect(rect), dest_p))
            elif kind == pymupdf.LINK_NAMED:
                dest_p = _resolve_name(str(lk.get("name") or lk.get("nameddest") or ""))
                if dest_p is not None:
                    links.append((pymupdf.Rect(rect), dest_p))
            elif kind == pymupdf.LINK_URI:
                uri = str(lk.get("uri") or "")
                if "#" in uri:
                    dest_p = _resolve_name(uri.rsplit("#", 1)[1])
                    if dest_p is not None:
                        links.append((pymupdf.Rect(rect), dest_p))
    except Exception:
        pass
    links.sort(key=lambda item: item[0].y0)
    return links


def _find_link_for_rect(rect: pymupdf.Rect, links: list[tuple[pymupdf.Rect, int]]) -> int | None:
    best_page: int | None = None
    best_area = 0.0
    for lrect, dest in links:
        if lrect.y0 >= rect.y1:
            break
        if lrect.y1 <= rect.y0:
            continue
        inter = rect & lrect
        if not inter.is_empty:
            area = inter.get_area()
            if area > best_area:
                best_area = area
                best_page = dest
    return best_page


def _find_best_gutter_in_band(
    by_x0: list[PageSpan],
    x0s: list[float],
    x1s: list[float],
    is_plain_num: list[bool],
    alpha_suffix: list[int],
    band_lo: float,
    band_hi: float,
    target_mid: float,
    pw: float,
    max_cross: int,
    *,
    min_side: int = 6,
) -> tuple[float, int, float] | None:
    """Find the cleanest vertical gutter inside [band_lo, band_hi], returning (x, cross_count, width) or None."""
    n_probe = len(by_x0)
    step_dx = max(1.5, pw / 200.0)
    near_w = pw * 0.10
    valid: list[tuple[float, int, int]] = []
    cx = band_lo
    while cx <= band_hi + 0.01:
        lo_x = cx - 2.0
        hi_x = cx + 2.0
        l_cnt = bisect.bisect_right(x1s, hi_x)
        r_start = bisect.bisect_left(x0s, lo_x)
        r_cnt = n_probe - r_start
        if l_cnt >= min_side and r_cnt >= min_side and alpha_suffix[r_start] >= max(3, min_side // 2):
            narrow_end = bisect.bisect_right(x0s, hi_x, r_start)
            both_lr = sum(1 for idx_s in range(r_start, narrow_end) if by_x0[idx_s][2] <= hi_x)
            cross = n_probe - l_cnt - r_cnt + both_lr
            if cross <= max_cross:
                near_end = bisect.bisect_right(x0s, cx + near_w, r_start)
                near_len = near_end - r_start
                if near_len:
                    plain_num_right = sum(1 for idx_s in range(r_start, near_end) if is_plain_num[idx_s])
                    num_penalty = 1 if (plain_num_right / near_len) >= 0.45 else 0
                else:
                    num_penalty = 1
                valid.append((cx, cross, num_penalty))
        cx += step_dx
    if not valid:
        return None

    intervals: list[list[tuple[float, int, int]]] = []
    for cand in valid:
        if (
            intervals
            and abs(cand[0] - intervals[-1][-1][0]) <= step_dx * 1.35
            and cand[1] == intervals[-1][-1][1]
            and cand[2] == intervals[-1][-1][2]
        ):
            intervals[-1].append(cand)
        else:
            intervals.append([cand])

    best_score: tuple[int, int, float, float] | None = None
    best_res: tuple[float, int, float] | None = None
    for grp in intervals:
        g_mid = (grp[0][0] + grp[-1][0]) / 2.0
        g_width = grp[-1][0] - grp[0][0]
        cross = grp[0][1]
        num_penalty = grp[0][2]
        score = (cross, num_penalty, -round(g_width, 1), abs(g_mid - target_mid))
        if best_score is None or score < best_score:
            best_score = score
            best_res = (g_mid, cross, g_width)
    return best_res


def _detect_column_splits(
    spans: list[PageSpan],
    pw: float,
    ph: float,
    *,
    allow_three: bool = False,
) -> list[float]:
    """Detect clean vertical column gutters (supports 2-column and optional 3-column layouts + bold entries + asymmetric margins)."""
    body = [s for s in spans if 0.10 * ph <= (s[1] + s[3]) / 2.0 <= 0.93 * ph]
    if len(body) < 14:
        return []
    sizes = sorted(s[5] for s in body)
    med_sz = sizes[len(sizes) // 2]
    size_body = [s for s in body if s[5] <= med_sz * 1.08]
    # Only drop bold spans when non-bold spans are the clear majority (>= 50%); preserves bold-entry indexes!
    non_bold = [s for s in size_body if not s[6]]
    probe = non_bold if len(non_bold) >= max(16, int(len(size_body) * 0.50)) else (size_body if len(size_body) >= 14 else body)
    n_probe = len(probe)

    by_x0 = sorted(probe, key=lambda s: s[0])
    x0s = [s[0] for s in by_x0]
    x1s = sorted(s[2] for s in probe)
    is_plain_num = [bool(_PLAIN_INDEX_NUM_RE.match(s[4].strip())) for s in by_x0]
    is_alpha = [any(ch.isalpha() for ch in s[4]) for s in by_x0]
    # Suffix counts of alphabetic spans from index i..n so we reject 1-column TOCs whose right side is only page numbers.
    alpha_suffix = [0] * (n_probe + 1)
    for k in range(n_probe - 1, -1, -1):
        alpha_suffix[k] = alpha_suffix[k + 1] + (1 if is_alpha[k] else 0)

    min_x0 = x0s[0]
    max_x1 = x1s[-1]
    span_w = max_x1 - min_x0
    if span_w < pw * 0.40:
        return []
    mid_x = (min_x0 + max_x1) / 2.0
    max_cross = max(1, int(n_probe * 0.03))

    if allow_three and n_probe >= 24:
        g1 = _find_best_gutter_in_band(
            by_x0, x0s, x1s, is_plain_num, alpha_suffix,
            min_x0 + span_w * 0.25, min_x0 + span_w * 0.42, min_x0 + span_w / 3.0,
            pw, max_cross, min_side=5,
        )
        g2 = _find_best_gutter_in_band(
            by_x0, x0s, x1s, is_plain_num, alpha_suffix,
            min_x0 + span_w * 0.58, min_x0 + span_w * 0.75, min_x0 + 2.0 * span_w / 3.0,
            pw, max_cross, min_side=5,
        )
        if g1 is not None and g2 is not None and (g2[0] - g1[0]) >= span_w * 0.22:
            mid_cnt = sum(1 for s in probe if s[0] >= g1[0] - 2.0 and s[2] <= g2[0] + 2.0 and any(ch.isalpha() for ch in s[4]))
            if mid_cnt >= 5:
                return [g1[0], g2[0]]

    g_mid = _find_best_gutter_in_band(
        by_x0, x0s, x1s, is_plain_num, alpha_suffix,
        min_x0 + span_w * 0.34, min_x0 + span_w * 0.66, mid_x,
        pw, max_cross, min_side=6,
    )
    return [g_mid[0]] if g_mid is not None else []


def _detect_column_split(
    spans: list[PageSpan],
    pw: float,
    ph: float,
) -> float | None:
    """Detect a clean 2-column vertical gutter near the center of the page (returns split_x or None)."""
    splits = _detect_column_splits(spans, pw, ph, allow_three=False)
    return splits[0] if splits else None


def _partition_spans_by_splits(spans: list[PageSpan], splits: list[float]) -> list[list[PageSpan]]:
    """Slice spans left-to-right into 1, 2, or 3 column buckets using detected vertical gutters."""
    if not splits:
        return [spans]
    bounds = [float("-inf"), *splits, float("inf")]
    cols: list[list[PageSpan]] = []
    for lo, hi in zip(bounds, bounds[1:]):
        col = [s for s in spans if (lo == float("-inf") or s[0] >= lo - 4.0) and (hi == float("inf") or s[2] <= hi + 4.0)]
        cols.append(col)
    return cols


# --- Page Classifier ---


def _split_toc_row_parts(row: _VisualRow) -> tuple[str, str]:
    """Split a visual TOC row into (clean_title, page_label) using span geometry + separator regex."""
    def _clean_title(raw: str) -> str:
        t = UNMAPPED_GLYPH_RE.sub(" ", _DOT_LEADER_RUN_RE.sub(" ", raw))
        return _LEADING_BULLET_RE.sub("", norm_ws(t)).rstrip(" .•·—–-")

    spans = list(row.spans)
    while spans and not UNMAPPED_GLYPH_RE.sub("", spans[-1][2]).strip():
        spans.pop()
    if len(spans) >= 2:
        rx0, _rx1, rtxt, _rsz, _rb, _rit = spans[-1]
        rtok = UNMAPPED_GLYPH_RE.sub("", rtxt).strip()
        if _is_valid_page_token(rtok):
            # Look at the span immediately before the page number (skipping dot-leader / tab-glyph spans)
            left_spans = list(spans[:-1])
            has_dots = False
            while left_spans and (
                _DOT_LEADER_RUN_RE.fullmatch(left_spans[-1][2].strip())
                or _LEADER_SPAN_ONLY_RE.fullmatch(left_spans[-1][2])
            ):
                has_dots = True
                left_spans.pop()
            if left_spans:
                gap = rx0 - left_spans[-1][1]
                if has_dots or gap >= max(7.0, _rsz * 0.72):
                    title = _clean_title(" ".join(s[2].strip() for s in left_spans))
                    if title:
                        return title, rtok

    cleaned = UNMAPPED_GLYPH_RE.sub(" — ", _DOT_LEADER_RUN_RE.sub(" — ", row.text))
    m = _TRAILING_PAGE_SEP_RE.search(cleaned)
    if m and m.start() > 0 and _is_valid_page_token(m.group(1)):
        title = _clean_title(cleaned[: m.start()])
        if title:
            return title, m.group(1)
    m2 = _TRAILING_PAGE_SPACE_RE.search(cleaned)
    if m2 and m2.start() > 0 and _is_valid_page_token(m2.group(1)):
        tok = m2.group(1)
        # Without a dot leader or wide column gap, ignore uppercase Roman letters (often split uppercase words).
        if tok.isdigit() or tok.islower():
            title = _clean_title(cleaned[: m2.start()])
            if title and not _TOC_NON_PAGE_PREFIX_RE.search(title):
                return title, tok
    return _clean_title(row.text), ""


@dataclass(slots=True)
class PageGeometry:
    """Pre-computed layout geometry shared between page classification and TOC/Index extraction."""

    spans: list[PageSpan]
    pw: float
    ph: float
    median_size: float
    all_rows: list[_VisualRow]
    top_rule_y: float | None
    bot_rule_y: float | None
    filtered_rows: list[_VisualRow]
    col_splits: list[float] | None = None


def _filtered_col_rows(bucket: list[PageSpan], geom: PageGeometry) -> list[_VisualRow]:
    return [
        r
        for r in _merge_spans_into_rows(bucket)
        if not _is_margin_artifact(
            r,
            geom.ph,
            geom.median_size,
            top_rule_y=geom.top_rule_y,
            bottom_rule_y=geom.bot_rule_y,
        )
    ]


def _column_rows_from_spans(
    spans: list[PageSpan],
    splits: list[float],
    geom: PageGeometry,
) -> list[_VisualRow]:
    return [
        r
        for bucket in _partition_spans_by_splits(spans, splits)
        for r in _filtered_col_rows(bucket, geom)
    ]


def _calibrate_arabic_offset(
    pairs: list[tuple[str, int | None]],
    resolver: PageResolver,
) -> None:
    if resolver.arabic_offset is not None:
        return
    deltas: Counter[int] = Counter()
    for p_lbl, dest in pairs:
        if p_lbl.isdigit() and dest is not None:
            deltas[dest - int(p_lbl)] += 1
    if deltas:
        best_d, cnt = deltas.most_common(1)[0]
        if cnt >= 2:
            resolver.arabic_offset = best_d


def analyze_page_geometry(
    page: pymupdf.Page,
    *,
    spans: list[PageSpan] | None = None,
    drawings: list[dict] | None = None,
) -> PageGeometry | None:
    """Compute rows, median font size, and margin rules once for classification and extraction."""
    page_spans = collect_page_spans(page) if spans is None else spans
    if not page_spans:
        return None
    pw, ph = max(1.0, page.rect.width), max(1.0, page.rect.height)
    sizes = sorted(s[5] for s in page_spans)
    median_size = sizes[len(sizes) // 2]
    all_rows = _merge_spans_into_rows(page_spans)
    top_rule_y, bot_rule_y = _detect_margin_rules(page, all_rows, pw, ph, median_size, drawings=drawings)
    filtered_rows = [
        r
        for r in all_rows
        if not _is_margin_artifact(r, ph, median_size, top_rule_y=top_rule_y, bottom_rule_y=bot_rule_y)
    ]
    return PageGeometry(
        spans=page_spans,
        pw=pw,
        ph=ph,
        median_size=median_size,
        all_rows=all_rows,
        top_rule_y=top_rule_y,
        bot_rule_y=bot_rule_y,
        filtered_rows=filtered_rows,
    )


def classify_pdf_page(
    page: pymupdf.Page,
    group_title: str = "",
    *,
    allow_short_toc_continuation: bool = False,
    spans: list[PageSpan] | None = None,
    drawings: list[dict] | None = None,
    geometry: PageGeometry | None = None,
) -> str:
    """Classify a PDF page as 'toc', 'index', or 'prose' using outline + native layout geometry."""
    gt = norm_ws(group_title)
    gt_is_toc = bool(_TOC_HEADING_RE.match(gt))
    gt_is_index = bool(_INDEX_HEADING_RE.match(gt))

    geom = geometry if geometry is not None else analyze_page_geometry(page, spans=spans, drawings=drawings)
    if geom is None:
        # Only route a textless page to scanned TOC/Index LLM prompts if it actually contains a scan image (not a blank page).
        if not page.get_images(full=True):
            return "prose"
        if gt_is_toc:
            return "toc"
        if gt_is_index:
            return "index"
        return "prose"
    page_spans = geom.spans
    pw, ph = geom.pw, geom.ph
    top_rule_y, bot_rule_y = geom.top_rule_y, geom.bot_rule_y

    # Check column splits first (strong signal for 2- and 3-column indexes)
    split_spans = [
        s
        for s in page_spans
        if (top_rule_y is None or s[3] > top_rule_y + 2.0) and (bot_rule_y is None or s[1] < bot_rule_y - 2.0)
    ]
    col_splits = _detect_column_splits(split_spans, pw, ph, allow_three=True)
    geom.col_splits = col_splits
    if col_splits:
        col_rows = _column_rows_from_spans(
            [s for s in split_spans if (s[1] + s[3]) / 2.0 >= 0.08 * ph],
            col_splits,
            geom,
        )
    else:
        col_rows = []

    full_rows = geom.filtered_rows
    if not full_rows:
        return "prose"

    top_heading_toc = any(
        _TOC_HEADING_RE.match(r.text) or _match_canonical_heading(r.text, _CANONICAL_TOC_HEADINGS)
        for r in full_rows[:3]
    )
    top_heading_index = any(
        _INDEX_HEADING_RE.match(r.text) or _match_canonical_heading(r.text, _CANONICAL_INDEX_HEADINGS)
        for r in full_rows[:3]
    )

    # --- Index detection ---
    idx_rows = col_rows if col_rows else full_rows
    idx_ref_lines = sum(1 for r in idx_rows if _INDEX_LINE_HAS_REFS_RE.search(r.text))
    idx_letter_headers = sum(1 for r in idx_rows if _INDEX_LETTER_RE.match(r.text.strip()))
    idx_ratio = idx_ref_lines / max(1, len(idx_rows))
    avg_words_idx = sum(len(r.text.split()) for r in idx_rows) / max(1, len(idx_rows))

    if (gt_is_index or top_heading_index) and (
        idx_ref_lines >= 2 or (idx_ref_lines >= 1 and idx_ratio >= 0.40 and avg_words_idx <= 10.0)
    ):
        return "index"
    if not (gt_is_toc or top_heading_toc):
        if col_splits and idx_ref_lines >= 12 and idx_ratio >= 0.45 and avg_words_idx <= 9.5:
            return "index"
        if idx_letter_headers >= 2 and idx_ref_lines >= 10 and idx_ratio >= 0.45 and avg_words_idx <= 9.5:
            return "index"

    # --- TOC detection ---
    toc_rows = col_rows if (col_splits and col_rows and (gt_is_toc or top_heading_toc)) else full_rows
    # Guard against normal prose pages with long multi-sentence paragraphs
    long_prose_rows = sum(1 for r in full_rows if len(r.text) > 105 and not _DOT_LEADER_RUN_RE.search(r.text))
    if long_prose_rows >= 4 and not (gt_is_toc or top_heading_toc):
        return "prose"

    toc_hits = 0
    non_heading_cnt = 0
    toc_nums: list[int] = []
    for r in toc_rows:
        if _TOC_HEADING_RE.match(r.text):
            continue
        non_heading_cnt += 1
        _t, p_lbl = _split_toc_row_parts(r)
        if p_lbl:
            val = _parse_page_token(p_lbl)
            if val is not None:
                toc_hits += 1
                if p_lbl.isdigit():
                    toc_nums.append(val)

    non_heading_rows = max(1, non_heading_cnt)
    toc_ratio = toc_hits / non_heading_rows
    avg_words = sum(len(r.text.split()) for r in toc_rows) / max(1, len(toc_rows))

    if (gt_is_toc or top_heading_toc) and (toc_hits >= 2 or toc_ratio >= 0.35):
        return "toc"

    if allow_short_toc_continuation and long_prose_rows == 0 and toc_hits >= 2 and toc_ratio >= 0.65 and avg_words <= 14.0:
        if len(toc_nums) < 2 or all(a <= b for a, b in zip(toc_nums, toc_nums[1:])):
            return "toc"

    if toc_hits >= 5 and toc_ratio >= 0.55 and avg_words <= 15.0:
        if len(toc_nums) >= 3:
            non_dec = sum(1 for a, b in zip(toc_nums, toc_nums[1:]) if a <= b)
            if non_dec >= (len(toc_nums) - 1) * 0.75 and max(toc_nums) > min(toc_nums):
                return "toc"
        else:
            return "toc"

    # Hyperlinked Markdown/HTML-to-PDF TOCs (no printed page numbers, but clickable LINK_GOTO entries).
    # Continuation pages (e.g. pp. 2–3 of a multi-page hyperlinked TOC) have no repeated "Table of Contents"
    # heading, so pages dominated by >= 6 internal goto links to >= 4 distinct target pages also qualify directly.
    if long_prose_rows == 0:
        goto_links = _extract_goto_links(page)
        min_links = 4 if (gt_is_toc or top_heading_toc or allow_short_toc_continuation) else 6
        min_distinct = 3 if (gt_is_toc or top_heading_toc or allow_short_toc_continuation) else 4
        min_ratio = 0.45 if (gt_is_toc or top_heading_toc or allow_short_toc_continuation) else 0.55
        if len(goto_links) >= min_links:
            linked_dests: list[int] = []
            for r in full_rows:
                if _TOC_HEADING_RE.match(r.text):
                    continue
                dest = _find_link_for_rect(pymupdf.Rect(r.x0, r.y0, r.x1, r.y1), goto_links)
                if dest is not None:
                    linked_dests.append(dest)
            if (
                len(linked_dests) >= min_links
                and len(set(linked_dests)) >= min_distinct
                and (len(linked_dests) / max(1, len(full_rows))) >= min_ratio
            ):
                return "toc"

    # --- Glossary detection ---
    gt_is_glossary = bool(_GLOSSARY_HEADING_RE.match(gt))
    top_heading_glossary = any(_GLOSSARY_HEADING_RE.match(r.text) for r in full_rows[:3])
    if (gt_is_glossary or top_heading_glossary) and len(full_rows) >= 4:
        return "glossary"

    return "prose"


# --- Deterministic TOC Extractor ---


_TOC_DOTTED_CODE_RE = re.compile(r"^([A-Z]|\d+)((?:\.\d+)+)(?:\b|[\s:.\-–—])")
_TOC_TOP_CODE_RE = re.compile(
    r"^(?:(?:chapter|appendix)\s+([A-Z]|\d+)|(\d+)\.)(?:\b|[\s:.\-–—])",
    re.IGNORECASE,
)


def _toc_section_code(title: str) -> tuple[str, ...] | None:
    """Extract normalized hierarchical section tuple (e.g. 'A.9.1' -> ('a', '9', '1'), 'Chapter 3' -> ('3',))."""
    t = norm_ws(title)
    m = _TOC_DOTTED_CODE_RE.match(t)
    if m:
        head = m.group(1).lower()
        rest = [seg for seg in m.group(2).split(".") if seg]
        if rest:
            return (head, *rest)
    m2 = _TOC_TOP_CODE_RE.match(t)
    if m2:
        tok = (m2.group(1) or m2.group(2) or "").lower()
        if tok:
            return (tok,)
    return None


def _cluster_indents(x_values: list[float], tol: float = 7.0) -> list[float]:
    """Cluster x0 values into sorted distinct indent stops (within ±tol pt)."""
    if not x_values:
        return [0.0]
    stops: list[float] = []
    for x in sorted(x_values):
        if not stops or x - stops[-1] > tol:
            stops.append(x)
    return stops[:4]


def _indent_level(x0: float, stops: list[float]) -> int:
    best_i = 0
    best_d = abs(x0 - stops[0])
    for i, sx in enumerate(stops[1:], start=1):
        d = abs(x0 - sx)
        if d < best_d:
            best_d = d
            best_i = i
    return min(3, best_i)


_INLINE_TOC_SEP_RE = re.compile(r"(?:\s*[■▪◾]\s*|(?<=\d)\s*[•·]\s*)")
_INLINE_TOC_SEG_RE = re.compile(r"^(.+?)\s+(\d{1,4}|[ivxlcdm]{1,7})$", re.IGNORECASE)


def _split_inline_toc_entries(
    r: _VisualRow,
    title: str,
    page_lbl: str,
    dest: int | None,
) -> list[tuple[_VisualRow, str, str, int | None]]:
    """Split Manning-style inline square-bullet sub-entries ('Foo 12 ■ Bar 14') into separate TOC rows."""
    combined = f"{title} {page_lbl}".strip() if (title and page_lbl) else (title or page_lbl)
    if not _INLINE_TOC_SEP_RE.search(combined):
        return [(r, title, page_lbl, dest)]
    segs = [s.strip() for s in _INLINE_TOC_SEP_RE.split(combined) if s.strip()]
    if len(segs) < 2:
        return [(r, title, page_lbl, dest)]
    out: list[tuple[_VisualRow, str, str, int | None]] = []
    for seg in segs:
        m = _INLINE_TOC_SEG_RE.match(seg)
        if m:
            sub_title = m.group(1).strip()
            sub_pg = m.group(2).strip()
            if sub_title and any(ch.isalpha() for ch in sub_title):
                out.append((r, sub_title, sub_pg, None))
                continue
        if seg and any(ch.isalpha() for ch in seg):
            out.append((r, seg, "", None))
    return out if len(out) >= 2 else [(r, title, page_lbl, dest)]


def extract_toc_from_pdf_page(
    doc: pymupdf.Document,
    page: pymupdf.Page,
    book_id: str,
    outline_toc: list[tuple[int, str, int]] | None = None,
    *,
    spans: list[PageSpan] | None = None,
    drawings: list[dict] | None = None,
    geometry: PageGeometry | None = None,
    out_trailing: list[tuple[str, list[str]]] | None = None,
) -> tuple[str | None, list[TocItem]]:
    """Extract hierarchical TOC items + resolved PDF link destinations directly from PDF geometry."""
    geom = geometry if geometry is not None else analyze_page_geometry(page, spans=spans, drawings=drawings)
    if geom is None or not geom.filtered_rows:
        return None, []
    page_spans = geom.spans
    pw, ph = geom.pw, geom.ph
    median_size = geom.median_size
    top_rule_y, bot_rule_y = geom.top_rule_y, geom.bot_rule_y
    rows = geom.filtered_rows

    page_heading: str | None = None
    start_idx = 0
    canon_hd = _match_canonical_heading(rows[0].text, _CANONICAL_TOC_HEADINGS)
    if _TOC_HEADING_RE.match(rows[0].text):
        page_heading = rows[0].text
        start_idx = 1
    elif canon_hd is not None:
        page_heading = canon_hd
        start_idx = 1
    elif len(rows) >= 2 and _TOC_HEADING_RE.match(rows[1].text):
        page_heading = rows[1].text
        start_idx = 2

    body_rows = rows[start_idx:]
    if not body_rows:
        return page_heading, []

    # Support 2-column TOCs (including band-wise chapter layouts where each chapter has 2 side-by-side columns).
    col_shift_by_id: dict[int, float] = {}
    body_min_y = (rows[0].y1 + 2.0) if start_idx == 1 else (top_rule_y + 2.0 if top_rule_y is not None else 0.0)
    body_spans = [
        s
        for s in page_spans
        if s[1] >= body_min_y and (bot_rule_y is None or s[1] < bot_rule_y - 2.0)
    ]
    split_x = geom.col_splits[0] if (geom.col_splits and len(geom.col_splits) == 1) else _detect_column_split(body_spans, pw, ph)
    if split_x is not None:
        l_rows = _filtered_col_rows([s for s in body_spans if s[2] <= split_x + 4.0], geom)
        r_rows = _filtered_col_rows([s for s in body_spans if s[0] >= split_x - 4.0], geom)
        l_hits = sum(1 for r in l_rows if _split_toc_row_parts(r)[1])
        r_hits = sum(1 for r in r_rows if _split_toc_row_parts(r)[1])
        r_alpha = sum(1 for r in r_rows if any(ch.isalpha() for ch in r.text))
        if l_hits >= 4 and r_hits >= 4 and r_alpha >= 3:
            # Identify full-width / standalone Part & Chapter banners that restart the 2 columns below them.
            banners: list[_VisualRow] = []
            for r in body_rows:
                _t, p_lbl = _split_toc_row_parts(r)
                is_part_or_ch = bool(_PART_OR_CHAPTER_RE.match(r.text)) or bool(_FRONT_BACK_HEADING_RE.match(_t))
                if p_lbl and not is_part_or_ch:
                    continue
                if not (r.is_bold or r.size >= median_size * 1.08 or is_part_or_ch):
                    continue
                r_cy = (r.y0 + r.y1) * 0.5
                has_right_twin = any(abs(((rr.y0 + rr.y1) * 0.5) - r_cy) <= 4.0 for rr in r_rows)
                if (r.x0 < split_x < r.x1) or not has_right_twin:
                    banners.append(r)

            l_col_x0 = min(r.x0 for r in l_rows)
            r_col_x0 = min(r.x0 for r in r_rows)
            r_shift = max(0.0, r_col_x0 - l_col_x0)

            def _in_band(r: _VisualRow, y_lo: float, y_hi: float) -> bool:
                cy = (r.y0 + r.y1) * 0.5
                return y_lo <= cy < y_hi

            ordered_rows: list[_VisualRow] = []
            banner_ys = [b.y0 for b in banners]
            # Any entries before the first banner
            first_y = banner_ys[0] if banner_ys else float("inf")
            for lr in l_rows:
                if _in_band(lr, 0.0, first_y):
                    ordered_rows.append(lr)
            for rr in r_rows:
                if _in_band(rr, 0.0, first_y):
                    col_shift_by_id[id(rr)] = r_shift
                    ordered_rows.append(rr)
            # Each banner followed by its left column then right column
            for b_idx, banner in enumerate(banners):
                ordered_rows.append(banner)
                y_lo = banner.y1 + 1.0
                y_hi = banner_ys[b_idx + 1] if b_idx + 1 < len(banner_ys) else float("inf")
                for lr in l_rows:
                    if _in_band(lr, y_lo, y_hi):
                        ordered_rows.append(lr)
                for rr in r_rows:
                    if _in_band(rr, y_lo, y_hi):
                        col_shift_by_id[id(rr)] = r_shift
                        ordered_rows.append(rr)
            if ordered_rows:
                body_rows = ordered_rows

    def _norm_x0(r: _VisualRow) -> float:
        return r.x0 - col_shift_by_id.get(id(r), 0.0)

    links = _extract_goto_links(page)
    resolver = build_page_resolver(doc, book_id)

    # Pre-split every row and resolve its link destination once (reused for calibration and row merging)
    row_parts = [_split_toc_row_parts(r) for r in body_rows]
    row_links: list[int | None] = (
        [_find_link_for_rect(pymupdf.Rect(r.x0, r.y0, r.x1, r.y1), links) for r in body_rows]
        if links
        else [None] * len(body_rows)
    )

    # Calibrate local arabic offset from any LINK_GOTO annotations on this TOC page
    if links:
        _calibrate_arabic_offset([(p_lbl, dest) for (_t, p_lbl), dest in zip(row_parts, row_links)], resolver)

    # Fallback calibration: match extracted TOC titles against PDF outline (Book.toc) when offset is unknown
    if resolver.arabic_offset is None and not resolver.label_map and outline_toc:
        outline_by_title = {norm_ws(t).lower(): p_idx for _lvl, t, p_idx in outline_toc if t}
        _calibrate_arabic_offset(
            [(p_lbl, outline_by_title.get(norm_ws(t_str).lower())) for t_str, p_lbl in row_parts],
            resolver,
        )

    # Merge multi-line wrapped TOC titles (unnumbered row immediately followed by indented/same-style numbered row)
    merged: list[tuple[_VisualRow, str, str, int | None]] = []
    i = 0
    while i < len(body_rows):
        r = body_rows[i]
        title, page_lbl = row_parts[i]
        dest = row_links[i]
        if not page_lbl and i + 1 < len(body_rows):
            nxt = body_rows[i + 1]
            dy = nxt.y0 - r.y1
            line_h = max(8.0, r.y1 - r.y0)
            nxt_title, nxt_lbl = row_parts[i + 1]
            max_dy = line_h * (0.75 if _PART_OR_CHAPTER_RE.match(title) else 1.15)
            if (
                nxt_lbl
                and nxt.is_bold == r.is_bold
                and abs(nxt.size - r.size) <= 1.2
                and -2.0 <= dy < max_dy
                and _norm_x0(nxt) >= _norm_x0(r) - 3.0
                and not _PART_OR_CHAPTER_RE.match(nxt_title)
            ):
                comb_title = f"{title} {nxt_title}".strip()
                comb_dest = dest if dest is not None else row_links[i + 1]
                merged.append((r, comb_title, nxt_lbl, comb_dest))
                i += 2
                continue
        merged.append((r, title, page_lbl, dest))
        i += 1

    # Merge Manning-style orphaned drop-cap chapter numbers sitting to the left of (and just below) a chapter title row
    # (e.g. "Writing ARM templates  35" followed by bare "3" on its own left-shifted row).
    collapsed: list[tuple[_VisualRow, str, str, int | None]] = []
    mi = 0
    while mi < len(merged):
        r, title, page_lbl, dest = merged[mi]
        if (
            title
            and not title[0].isdigit()
            and mi + 1 < len(merged)
        ):
            nr, nt, npg, ndest = merged[mi + 1]
            # Check for bare 1-2 digit drop-cap number left of the title row
            cand_num = nt.strip() if nt.strip().isdigit() and len(nt.strip()) <= 2 else (
                npg.strip() if (not nt.strip() and npg.strip().isdigit() and len(npg.strip()) <= 2) else ""
            )
            if (
                cand_num
                and _norm_x0(nr) < _norm_x0(r) - 6.0
                and abs(nr.y0 - r.y0) <= max(28.0, (nr.y1 - nr.y0) * 1.4)
            ):
                collapsed.append((r, f"{cand_num} {title}", page_lbl, dest if dest is not None else ndest))
                mi += 2
                continue
        # Also handle the reverse order where the bare drop-cap chapter number appeared right before the title.
        if (
            ((title.isdigit() and len(title) <= 2) or (not title and page_lbl.isdigit() and len(page_lbl) <= 2))
            and mi + 1 < len(merged)
        ):
            nr, nt, npg, ndest = merged[mi + 1]
            cand_num = title if title.isdigit() else page_lbl
            if (
                nt
                and not nt[0].isdigit()
                and _norm_x0(r) < _norm_x0(nr) - 6.0
                and abs(nr.y0 - r.y0) <= max(28.0, (r.y1 - r.y0) * 1.4)
            ):
                collapsed.append((nr, f"{cand_num} {nt}", npg, ndest if ndest is not None else dest))
                mi += 2
                continue
        collapsed.append((r, title, page_lbl, dest))
        mi += 1

    # Expand wrapped Manning-style inline square-bullet ('■') sub-entries into separate TOC items.
    expanded: list[tuple[_VisualRow, str, str, int | None]] = []
    for r, title, page_lbl, dest in collapsed:
        if (
            expanded
            and r.is_italic == expanded[-1][0].is_italic
            and (
                _INLINE_TOC_SEP_RE.search(f"{expanded[-1][1]} {expanded[-1][2]}")
                or _INLINE_TOC_SEP_RE.search(f"{title} {page_lbl}")
            )
            and (r.y0 - expanded[-1][0].y1) <= max(10.0, (r.y1 - r.y0) * 0.9)
            and abs(_norm_x0(r) - _norm_x0(expanded[-1][0])) <= 12.0
        ):
            pr, pt, ppg, pdest = expanded[-1]
            prev_full = f"{pt} {ppg}".strip() if (pt and ppg) else (pt or ppg)
            cur_full = f"{title} {page_lbl}".strip() if (title and page_lbl) else (title or page_lbl)
            m_end_pg = re.match(r"^(.*?)\s+(\d{1,4})$", prev_full)
            joiner = (
                " ■ "
                if (
                    m_end_pg
                    and not _TOC_NON_PAGE_PREFIX_RE.search(m_end_pg.group(1).strip())
                    and cur_full
                    and cur_full[0].isalpha()
                )
                else " "
            )
            expanded[-1] = (pr, f"{prev_full}{joiner}{cur_full}".strip(), "", pdest)
        else:
            expanded.append((r, title, page_lbl, dest))

    final_merged: list[tuple[_VisualRow, str, str, int | None]] = []
    for r, title, page_lbl, dest in expanded:
        final_merged.extend(_split_inline_toc_entries(r, title, page_lbl, dest))
    merged = final_merged

    # On mixed final TOC pages (e.g. Markdown-to-PDF where Chapter 1 starts right below the last TOC link
    # on the same page), split off the trailing unlinked/unnumbered body block so it is rendered below the TOC
    # rather than lost or misclassified as TOC entries.
    last_toc_idx = -1
    for mi, (_r, _t, p_lbl, l_dest) in enumerate(merged):
        if p_lbl or l_dest is not None:
            last_toc_idx = mi
    if last_toc_idx >= 0 and last_toc_idx + 1 < len(merged):
        tail = merged[last_toc_idx + 1 :]
        starts_with_heading = tail[0][0].size >= median_size * 1.15
        if starts_with_heading or len(tail) >= 3:
            merged = merged[: last_toc_idx + 1]
            if out_trailing is not None:
                t_html_parts: list[str] = []
                t_texts: list[str] = []
                for tr, _tt, _tp, _td in tail:
                    txt = norm_ws(UNMAPPED_GLYPH_RE.sub(" ", tr.text))
                    if not txt:
                        continue
                    t_texts.append(txt)
                    if tr.size >= median_size * 1.25:
                        t_html_parts.append(f"<h2>{html.escape(txt)}</h2>")
                    elif tr.size >= median_size * 1.10 or tr.is_bold:
                        t_html_parts.append(f"<h3>{html.escape(txt)}</h3>")
                    else:
                        t_html_parts.append(f"<p>{html.escape(txt)}</p>")
                if t_html_parts:
                    out_trailing.append(("\n".join(t_html_parts), t_texts))

    # Cluster non-centered x0 indent positions from actual TOC rows so stray unlinked/unnumbered text
    # (e.g. body prose starting at the bottom of a final TOC page) never steals indent stops.
    toc_like = [r for r, _t, p_lbl, l_dest in merged if p_lbl or l_dest is not None] or [r for r, *_ in merged]
    left_xs = [_norm_x0(r) for r in toc_like if _norm_x0(r) < pw * 0.42] or [_norm_x0(r) for r in toc_like]
    indent_tol = max(4.0, min(7.0, median_size * 0.65))
    stops = _cluster_indents(left_xs, tol=indent_tol)

    has_larger = any(r.size >= median_size * 1.12 for r, *_ in merged)
    has_explicit_headings = any(
        (not p_lbl and l_dest is None) or _PART_OR_CHAPTER_RE.match(t) for _r, t, p_lbl, l_dest in merged
    )
    bold_stop0 = sum(1 for r, *_ in merged if r.is_bold and _indent_level(_norm_x0(r), stops) == 0)
    sparse_bold_chapters = (
        not has_larger
        and not has_explicit_headings
        and bold_stop0 > 0
        and bold_stop0 <= max(2, int(len(merged) * 0.35))
    )

    prelim: list[tuple[_VisualRow, str, str, int | None, int, bool]] = []
    for r, title, page_lbl, link_dest in merged:
        if not title:
            continue
        base_lvl = _indent_level(_norm_x0(r), stops)
        is_heading = (
            r.size >= median_size * 1.12
            or (not page_lbl and link_dest is None and bool(_PART_OR_CHAPTER_RE.match(title) or r.is_bold))
            or (base_lvl == 0 and bool(_PART_OR_CHAPTER_RE.match(title)))
            or (base_lvl == 0 and bool(_FRONT_BACK_HEADING_RE.match(title)))
            or (sparse_bold_chapters and base_lvl == 0 and r.is_bold)
        )
        prelim.append((r, title, page_lbl, link_dest, base_lvl, is_heading))

    # Only shift non-heading indent levels by +1 when prominent unindented headings (larger font,
    # printed-page chapter headings, or unnumbered dividers) share indent stop 0 with regular entries.
    has_prominent_headers = any(
        is_h and (r.size >= median_size * 1.12 or bool(p_lbl) or l_dest is None)
        for r, _t, p_lbl, l_dest, _bl, is_h in prelim
    )
    shift = 1 if (has_prominent_headers and any(not is_h and bl == 0 for *_, bl, is_h in prelim)) else 0

    resolved_pages = resolver.resolve_toc_sequence([(t, p_lbl, l_dest) for _r, t, p_lbl, l_dest, _bl, _ih in prelim])
    items: list[TocItem] = []
    code_levels: dict[tuple[str, ...], int] = {}
    for (r, title, page_lbl, _link_dest, base_lvl, is_heading), pdf_idx in zip(prelim, resolved_pages):
        lvl = 0 if is_heading else min(3, base_lvl + shift)
        # Refine depth from dotted section numbering (e.g. 2.1 -> 2.1.3, A.9 -> A.9.1) relative to any seen ancestor.
        sec_code = _toc_section_code(title)
        if sec_code is not None:
            if not is_heading and len(sec_code) >= 2:
                for cut in range(len(sec_code) - 1, 0, -1):
                    anc = sec_code[:cut]
                    if anc in code_levels:
                        lvl = max(lvl, min(3, code_levels[anc] + (len(sec_code) - cut)))
                        break
            code_levels[sec_code] = lvl
        # Safety belt: drop any self-referential running header like "Table of Contents  7" on page 7 itself.
        if _TOC_HEADING_RE.match(title) and pdf_idx == page.number:
            continue
        disp_lbl = page_lbl or (str(pdf_idx + 1) if pdf_idx is not None else "")
        items.append(
            TocItem(
                level=lvl,
                title=title,
                page_label=disp_lbl,
                pdf_page_idx=pdf_idx,
                is_heading=is_heading,
                is_bold=r.is_bold and not is_heading,
                is_italic=r.is_italic and not is_heading,
            )
        )
    return page_heading, items


# --- Deterministic Index Extractor ---


def _parse_index_refs_in_text(
    text: str,
    row_rect: pymupdf.Rect | None,
    links: list[tuple[pymupdf.Rect, int]],
    resolver: PageResolver | None,
) -> tuple[str, list[tuple[str, int | None]], str]:
    """Split an index entry into (term_text, [(ref_str, pdf_idx), ...], see_tail)."""
    # Preserve trailing cross-references after page numbers (e.g. "API, 63-66. See also specific types").
    see_tail = ""
    core_text = text
    m_see = _INDEX_TRAILING_SEE_RE.search(text)
    if m_see is not None:
        before_see = text[: m_see.start()].strip()
        if _INDEX_REFS_COMMA_RE.search(before_see) or _INDEX_REFS_SPACE_RE.search(before_see):
            core_text = before_see
            see_tail = f"{m_see.group(1)} {norm_ws(UNMAPPED_GLYPH_RE.sub(' ', m_see.group(2)))}"

    # Support both classic comma-separated ("lists, 33–45, 71") and Packt space/tab-separated ("preparing 168, 169")
    m_comma = _INDEX_REFS_COMMA_RE.search(core_text)
    m_space = _INDEX_REFS_SPACE_RE.search(core_text)
    if m_space is not None:
        prefix = core_text[: m_space.start()].strip()
        if not prefix or _INDEX_NON_REF_PREFIX_RE.search(prefix):
            m_space = None
    m: re.Match | None
    if m_comma is not None and m_space is not None:
        m = m_space if m_space.start() < m_comma.start() else m_comma
    else:
        m = m_comma or m_space
    if not m:
        return norm_ws(UNMAPPED_GLYPH_RE.sub(" ", text)), [], ""
    term = norm_ws(UNMAPPED_GLYPH_RE.sub(" ", core_text[: m.start()]))
    ref_chunk = m.group(1)
    raw_parts = [p.strip() for p in _COMMA_SPLIT_RE.split(ref_chunk) if p.strip()]
    refs: list[tuple[str, int | None]] = []
    for tok in raw_parts:
        if resolver is not None:
            disp, pdf_idx = resolver.resolve_ref(tok)
        else:
            disp, pdf_idx = tok, None
        if pdf_idx is None and len(raw_parts) == 1 and row_rect is not None and links:
            pdf_idx = _find_link_for_rect(row_rect, links)
            if pdf_idx is not None:
                disp = str(pdf_idx + 1)
        refs.append((disp, pdf_idx))
    return term, refs, see_tail


def extract_index_from_pdf_page(
    doc: pymupdf.Document,
    page: pymupdf.Page,
    book_id: str,
    *,
    spans: list[PageSpan] | None = None,
    drawings: list[dict] | None = None,
    geometry: PageGeometry | None = None,
) -> tuple[str | None, list[IndexEntry]]:
    """Extract column-ordered alphabetical Index entries with adaptive indents, wrap merging & clickable page refs."""
    geom = geometry if geometry is not None else analyze_page_geometry(page, spans=spans, drawings=drawings)
    if geom is None:
        return None, []
    page_spans = geom.spans
    pw, ph = geom.pw, geom.ph
    median_size = geom.median_size
    all_rows = geom.all_rows
    top_rule_y, bot_rule_y = geom.top_rule_y, geom.bot_rule_y

    # Check for a full-width top "Index" heading before column splitting (allows chapter-opener drop margins)
    top_rows = [r for r in all_rows if (r.y0 + r.y1) / 2.0 < 0.30 * ph]
    page_heading: str | None = None
    body_min_y = top_rule_y + 2.0 if top_rule_y is not None else 0.0
    for tr in top_rows:
        if not _is_margin_artifact(tr, ph, median_size, top_rule_y=top_rule_y, bottom_rule_y=bot_rule_y):
            canon_idx = _match_canonical_heading(tr.text, _CANONICAL_INDEX_HEADINGS)
            if _INDEX_HEADING_RE.match(tr.text):
                page_heading = tr.text
                body_min_y = tr.y1 + 2.0
                break
            if canon_idx is not None:
                page_heading = canon_idx
                body_min_y = tr.y1 + 2.0
                break

    body_spans = [
        s
        for s in page_spans
        if s[1] >= body_min_y and (bot_rule_y is None or s[1] < bot_rule_y - 2.0)
    ]
    col_splits = geom.col_splits if geom.col_splits is not None else _detect_column_splits(body_spans, pw, ph, allow_three=True)
    columns = _partition_spans_by_splits(body_spans, col_splits)

    links = _extract_goto_links(page)
    resolver = build_page_resolver(doc, book_id)

    # Calibrate arabic offset from LINK_GOTO spans on this Index page when not already resolved
    if resolver.arabic_offset is None and not resolver.label_map and links:
        _calibrate_arabic_offset(
            [
                (sp[4].strip().rstrip(",;"), _find_link_for_rect(pymupdf.Rect(sp[0], sp[1], sp[2], sp[3]), links))
                for sp in body_spans
                if sp[4].strip().rstrip(",;").isdigit()
            ],
            resolver,
        )

    entries: list[IndexEntry] = []
    max_wrap_dy = max(14.0, median_size * 1.8)
    for col_spans in columns:
        rows = _filtered_col_rows(col_spans, geom)
        if not rows:
            continue

        # Estimate typical single-level indent step for this column (adapts to 8pt, 9pt, 12pt, 16pt publisher grids).
        raw_entry_xs = [
            r.x0
            for r in rows
            if not _INDEX_LETTER_RE.match(r.text.strip()) and any(ch.isalpha() for ch in r.text)
        ]
        raw_stops = _cluster_indents(raw_entry_xs, tol=4.0) if raw_entry_xs else []
        indent_step = (raw_stops[1] - raw_stops[0]) if len(raw_stops) >= 2 else 10.0
        col_left = min(r.x0 for r in rows)
        col_right = max(r.x1 for r in rows)
        col_w = max(80.0, col_right - col_left)

        # Pass 1: Classify letter headers and merge wrapped continuation lines at ANY indent level (L0, L1, L2).
        col_raw: list[tuple[str, float, str, pymupdf.Rect]] = []
        for r_idx, r in enumerate(rows):
            txt = r.text.strip()
            rect = pymupdf.Rect(r.x0, r.y0, r.x1, r.y1)
            if _INDEX_LETTER_RE.match(txt) and (r.is_bold or r.size >= median_size * 1.1 or len(txt) == 1):
                col_raw.append(("header", r.x0, txt, rect))
                continue

            if col_raw and col_raw[-1][0] == "entry":
                prev_kind, prev_x0, prev_txt, prev_rect = col_raw[-1]
                dy = r.y0 - prev_rect.y1
                if dy <= max_wrap_dy:
                    r_has_refs = bool(_INDEX_LINE_HAS_REFS_RE.search(txt))
                    next_row = rows[r_idx + 1] if (r_idx + 1 < len(rows)) else None
                    next_is_entry = (
                        next_row is not None
                        and not _INDEX_LETTER_RE.match(next_row.text.strip())
                        and (next_row.y0 - r.y1) <= max_wrap_dy
                    )
                    next_is_deeper = next_is_entry and next_row is not None and next_row.x0 > r.x0 + 3.0
                    next_is_sibling_or_deeper = next_is_entry and next_row is not None and next_row.x0 >= r.x0 - 3.0
                    prev_has_refs = bool(_INDEX_LINE_HAS_REFS_RE.search(prev_txt))
                    prev_unclosed_paren = prev_txt.count("(") > prev_txt.count(")")
                    prev_fills_col = (prev_rect.x1 - col_left) >= col_w * 0.68
                    is_wrap = (
                        _INDEX_PURE_REFS_LINE_RE.match(txt) is not None
                        or (not prev_txt.endswith(":") and prev_txt.endswith((",", "–", "-", "—", ";", "(", "see", "also")))
                        or (
                            _INDEX_SEE_CONT_RE.match(txt) is not None
                            and (r.x0 > prev_x0 + 3.0 or not prev_has_refs)
                        )
                        or (
                            not prev_txt.endswith(":")
                            and r.x0 > prev_x0 + 4.0
                            and not r_has_refs
                            and not txt.endswith(":")
                            and not next_is_deeper
                        )
                        or (
                            not prev_txt.endswith(":")
                            and not prev_has_refs
                            and r.x0 > prev_x0 + 4.0
                            and (
                                prev_unclosed_paren
                                or r.x0 >= prev_x0 + max(16.0, indent_step * 1.55)
                                or (prev_fills_col and not next_is_sibling_or_deeper)
                            )
                        )
                    )
                    if is_wrap:
                        sep = "" if prev_txt.endswith(("-", "–", "—")) else " "
                        col_raw[-1] = (prev_kind, prev_x0, f"{prev_txt}{sep}{txt}", prev_rect | rect)
                        continue
            col_raw.append(("entry", r.x0, txt, rect))

        # Pass 2: Assign adaptive L0/L1/L2 hierarchy from the true start-x0 stops of merged entries (wrapping noise removed).
        merged_xs = [x0 for kind, x0, _t, _rc in col_raw if kind == "entry"]
        entry_stops = _cluster_indents(merged_xs, tol=4.5) if merged_xs else []
        for kind, start_x0, txt, rect in col_raw:
            if kind == "header":
                entries.append(IndexEntry(kind="header", text=txt, level=0))
            else:
                level = min(2, _indent_level(start_x0, entry_stops)) if entry_stops else 0
                term, refs, see_tail = _parse_index_refs_in_text(txt, rect, links, resolver)
                entries.append(IndexEntry(kind="entry", text=term, level=level, refs=refs, see_tail=see_tail))

    return page_heading, entries


# --- Structured LLM Output Parsers (Scanned / Translated Fallback) ---


def parse_toc_llm_output(
    raw_text: str,
    resolver: PageResolver | None = None,
) -> tuple[str | None, list[TocItem]]:
    """Parse structured LEVEL|TITLE|PAGE lines from the TOC LLM fallback."""
    page_heading: str | None = None
    items: list[TocItem] = []
    raw_items: list[tuple[int, str, str]] = []
    for raw_ln in (raw_text or "").splitlines():
        ln = raw_ln.strip()
        if not ln or ln.startswith("```"):
            continue
        parts = [p.strip() for p in ln.split("|")]
        if len(parts) >= 2 and parts[0].upper() == "H":
            if page_heading is None and parts[1]:
                page_heading = parts[1]
            continue
        if len(parts) >= 2 and parts[0].isdigit():
            lvl = max(0, min(3, int(parts[0])))
            title = _DOT_LEADER_RUN_RE.sub("", parts[1]).rstrip(" .•·—–-")
            page_lbl = parts[2] if len(parts) >= 3 else ""
            if not title:
                continue
            raw_items.append((lvl, title, page_lbl))
    resolved = (
        resolver.resolve_toc_sequence([(t, p_lbl, None) for _lvl, t, p_lbl in raw_items])
        if resolver
        else [None] * len(raw_items)
    )
    for (lvl, title, page_lbl), pdf_idx in zip(raw_items, resolved):
        items.append(
            TocItem(
                level=lvl,
                title=title,
                page_label=page_lbl,
                pdf_page_idx=pdf_idx,
                is_heading=(lvl == 0),
            )
        )
    return page_heading, items


def parse_index_llm_output(
    raw_text: str,
    resolver: PageResolver | None = None,
) -> tuple[str | None, list[IndexEntry]]:
    """Parse structured H|Letter and LEVEL|TERM|REFS lines from the Index LLM fallback."""
    page_heading: str | None = None
    entries: list[IndexEntry] = []
    for raw_ln in (raw_text or "").splitlines():
        ln = raw_ln.strip()
        if not ln or ln.startswith("```"):
            continue
        parts = [p.strip() for p in ln.split("|")]
        if len(parts) >= 2 and parts[0].upper() == "H":
            if _INDEX_HEADING_RE.match(parts[1]):
                page_heading = parts[1]
            elif parts[1]:
                entries.append(IndexEntry(kind="header", text=parts[1], level=0))
            continue
        if len(parts) >= 2 and parts[0].isdigit():
            lvl = max(0, min(2, int(parts[0])))
            term = parts[1]
            ref_str = parts[2] if len(parts) >= 3 else ""
            refs: list[tuple[str, int | None]] = []
            if ref_str:
                for tok in _COMMA_SPLIT_RE.split(ref_str):
                    t = tok.strip()
                    if t:
                        refs.append(resolver.resolve_ref(t) if resolver else (t, None))
            if term:
                entries.append(IndexEntry(kind="entry", text=term, level=lvl, refs=refs))
    return page_heading, entries


def apply_toc_llm_refinement(
    items: list[TocItem],
    decisions: dict[int, tuple[int, str]],
) -> list[TocItem]:
    """Losslessly apply text-LLM (level, H|N|S) decisions onto deterministic TocItems."""
    if not items or not decisions:
        return items
    refined: list[TocItem] = []
    skipped = 0
    for idx, it in enumerate(items):
        dec = decisions.get(idx)
        if dec is None:
            refined.append(it)
            continue
        lvl, tag = dec
        if tag == "S":
            skipped += 1
            continue
        is_h = tag == "H"
        refined.append(
            TocItem(
                level=0 if is_h else max(0, min(3, lvl)),
                title=it.title,
                page_label=it.page_label,
                pdf_page_idx=it.pdf_page_idx,
                is_heading=is_h,
                is_bold=it.is_bold and not is_h,
                is_italic=it.is_italic,
            )
        )
    if not refined or skipped > len(items) * 0.60:
        return items
    return refined


def apply_index_llm_refinement(
    entries: list[IndexEntry],
    decisions: dict[int, tuple[int, str]],
) -> list[IndexEntry]:
    """Losslessly apply text-LLM (level, H|E|M|S) decisions onto deterministic IndexEntries."""
    if not entries or not decisions:
        return entries
    refined: list[IndexEntry] = []
    skipped = 0
    for idx, ent in enumerate(entries):
        dec = decisions.get(idx)
        if dec is None:
            refined.append(ent)
            continue
        lvl, tag = dec
        if tag == "S":
            skipped += 1
            continue
        if tag == "M" and refined and refined[-1].kind == "entry":
            prev = refined[-1]
            sep = "" if prev.text.endswith(("-", "–", "—")) else " "
            merged_text = f"{prev.text}{sep}{ent.text}".strip() if ent.text else prev.text
            merged_refs = list(prev.refs) + list(ent.refs)
            merged_see = ent.see_tail or prev.see_tail
            refined[-1] = IndexEntry(
                kind="entry",
                text=merged_text,
                level=prev.level,
                refs=merged_refs,
                see_tail=merged_see,
            )
            continue
        if tag == "H":
            refined.append(IndexEntry(kind="header", text=ent.text, level=0))
        else:
            refined.append(
                IndexEntry(
                    kind="entry",
                    text=ent.text,
                    level=max(0, min(2, lvl)),
                    refs=list(ent.refs),
                    see_tail=ent.see_tail,
                )
            )
    if not refined or skipped > len(entries) * 0.60:
        return entries
    return refined


def extract_glossary_text_from_pdf_page(
    page: pymupdf.Page,
    *,
    spans: list[PageSpan] | None = None,
    drawings: list[dict] | None = None,
    geometry: PageGeometry | None = None,
) -> tuple[str | None, str]:
    """Extract clean reading-order text (preserving bold terms and 2-column order) from a Glossary page."""
    geom = geometry if geometry is not None else analyze_page_geometry(page, spans=spans, drawings=drawings)
    if geom is None or not geom.filtered_rows:
        return None, ""
    pw, ph = geom.pw, geom.ph
    top_rule_y, bot_rule_y = geom.top_rule_y, geom.bot_rule_y
    rows = geom.filtered_rows

    page_heading: str | None = None
    body_min_y = top_rule_y + 2.0 if top_rule_y is not None else 0.0
    if _GLOSSARY_HEADING_RE.match(rows[0].text):
        page_heading = rows[0].text
        body_min_y = max(body_min_y, rows[0].y1 + 2.0)

    body_spans = [
        s
        for s in geom.spans
        if s[1] >= body_min_y and (bot_rule_y is None or s[1] < bot_rule_y - 2.0)
    ]
    split_x = geom.col_splits[0] if (geom.col_splits and len(geom.col_splits) == 1) else _detect_column_split(body_spans, pw, ph)
    if split_x is not None:
        left_rows = _filtered_col_rows([s for s in body_spans if s[2] <= split_x + 4.0], geom)
        right_rows = _filtered_col_rows([s for s in body_spans if s[0] >= split_x - 4.0], geom)
        ordered = left_rows + right_rows
    else:
        ordered = [r for r in rows if r.y0 >= body_min_y - 1.0]

    def _fmt_row(r: _VisualRow) -> str:
        parts: list[str] = []
        prev_x1: float | None = None
        for sx0, sx1, stxt, ssz, sbold, _sit in r.spans:
            t = UNMAPPED_GLYPH_RE.sub("", stxt)
            if not t.strip():
                continue
            if prev_x1 is not None and (sx0 - prev_x1) > max(1.6, ssz * 0.20) and parts and not parts[-1].endswith(" "):
                parts.append(" ")
            clean = t.strip()
            parts.append(f"**{clean}**" if sbold and not r.is_bold else clean)
            prev_x1 = max(prev_x1, sx1) if prev_x1 is not None else sx1
        line = norm_ws("".join(parts))
        return f"**{line}**" if (r.is_bold and line and not line.startswith("**")) else line

    out_lines: list[str] = []
    if page_heading:
        out_lines.append(f"## {page_heading}")
        out_lines.append("")
    for r in ordered:
        txt = _fmt_row(r)
        if txt:
            out_lines.append(txt)
    return page_heading, "\n".join(out_lines).strip()


# --- Canonical HTML Renderers ---


def _chapter_header_html(title: str, group_title: str) -> str:
    return f'<h1 class="reader-chapter-title">{html.escape(format_chapter_label(title, group_title))}</h1>\n'


def _build_searchable_sentences(texts: list[str]) -> list[Sentence]:
    """Pack clean display strings into searchable Sentence objects with contiguous word ranges."""
    sentences: list[Sentence] = []
    word_id = 0
    for raw in texts:
        clean = norm_ws(raw)
        if not clean:
            continue
        wc = len(clean.split())
        sentences.append(Sentence(sentence_id=len(sentences), text=clean, w0=word_id, word_count=wc))
        word_id += wc
    return sentences


def _build_structured_chapter(
    chapter_id: int,
    title: str,
    group_title: str,
    parts: list[str],
    searchable: list[str],
) -> Chapter:
    return Chapter(
        chapter_id=chapter_id,
        title=title,
        group_title=group_title,
        sentences=_build_searchable_sentences(searchable),
        is_parsed=True,
        rendered_html="".join(parts),
    )


def render_toc_chapter(
    chapter_id: int,
    title: str,
    group_title: str,
    page_heading: str | None,
    items: list[TocItem],
    *,
    trailing_html: str = "",
    trailing_texts: list[str] | None = None,
) -> Chapter:
    """Render structured TocItems into a clean, clickable print-style TOC Chapter."""
    parts: list[str] = [_chapter_header_html(title, group_title)]
    searchable: list[str] = []

    if page_heading:
        parts.append(f'<h2 class="toc-page-title">{html.escape(page_heading)}</h2>\n')
        searchable.append(page_heading)

    parts.append('<div class="reader-toc-page">\n')
    for it in items:
        cls = f"toc-row-item toc-lvl-{it.level}"
        if it.is_heading:
            cls += " is-heading"
        elif it.is_bold:
            cls += " is-bold"
        if it.is_italic:
            cls += " is-italic"
        jump_attr = ""
        if it.pdf_page_idx is not None:
            cls += " is-clickable"
            jump_attr = f' data-jump-page="{it.pdf_page_idx}" title="Jump to PDF page {it.pdf_page_idx + 1}"'
        title_html = html.escape(it.title)
        display_page = str(it.pdf_page_idx + 1) if it.pdf_page_idx is not None else it.page_label
        if display_page:
            leader = "" if it.is_heading else '<span class="toc-leader" aria-hidden="true"></span>'
            parts.append(
                f'<div class="{cls}"{jump_attr}>'
                f'<span class="toc-label">{title_html}</span>'
                f"{leader}"
                f'<span class="toc-page">{html.escape(display_page)}</span>'
                f"</div>\n"
            )
            searchable.append(f"{it.title} {display_page}")
        else:
            parts.append(f'<div class="{cls}"{jump_attr}><span class="toc-label">{title_html}</span></div>\n')
            searchable.append(it.title)
    parts.append("</div>\n")
    if trailing_html:
        parts.append(f'<hr class="toc-trailing-sep" />\n<div class="toc-trailing-body">\n{trailing_html}\n</div>\n')
        if trailing_texts:
            searchable.extend(trailing_texts)

    return _build_structured_chapter(chapter_id, title, group_title, parts, searchable)


def _format_index_term(term: str) -> str:
    """Escape an index term and italicize cross-references ('See', 'See also')."""
    esc = html.escape(term)
    return _SEE_ALSO_RE.sub(lambda m: f"<em>{m.group(1)}</em>", esc)


def render_index_chapter(
    chapter_id: int,
    title: str,
    group_title: str,
    page_heading: str | None,
    entries: list[IndexEntry],
) -> Chapter:
    """Render structured IndexEntries into a responsive 2-column Index with clickable page links."""
    parts: list[str] = [_chapter_header_html(title, group_title)]
    searchable: list[str] = []

    if page_heading:
        parts.append(f'<h2 class="index-page-title">{html.escape(page_heading)}</h2>\n')
        searchable.append(page_heading)

    parts.append('<div class="reader-index">\n')
    for ent in entries:
        if ent.kind == "header":
            parts.append(f'<div class="idx-letter">{html.escape(ent.text)}</div>\n')
            continue
        term_html = _format_index_term(ent.text)
        if ent.refs:
            ref_parts: list[str] = []
            for r_txt, pdf_idx in ent.refs:
                if pdf_idx is not None:
                    ref_parts.append(
                        f'<a class="idx-page-link" data-jump-page="{pdf_idx}" '
                        f'title="Jump to PDF page {pdf_idx + 1}">{html.escape(r_txt)}</a>'
                    )
                else:
                    ref_parts.append(f'<span class="idx-page-num">{html.escape(r_txt)}</span>')
            refs_html = f'<span class="idx-sep">, </span><span class="idx-refs">{", ".join(ref_parts)}</span>'
            if ent.see_tail:
                refs_html += f'<span class="idx-see">{_format_index_term(ent.see_tail)}</span>'
            searchable.append(f"{ent.text} {' '.join(r for r, _ in ent.refs)} {ent.see_tail}".strip())
        else:
            refs_html = ""
            searchable.append(ent.text)
        parts.append(f'<div class="idx-entry idx-lvl-{ent.level}"><span class="idx-term">{term_html}</span>{refs_html}</div>\n')
    parts.append("</div>\n")

    return _build_structured_chapter(chapter_id, title, group_title, parts, searchable)


# --- Unified Sidebar Navigation TOC Builder ---


def _finalize_sidebar_toc(
    entries: list[tuple[int, str, int]],
    num_pages: int,
) -> list[tuple[int, str, int]]:
    """Normalize a 2-level (lvl 1..2, title, 0-based page_idx) TOC for clean sidebar display.

    - Merges split bare chapter/part numbers ("1" + "Understanding..." on same page)
    - Drops duplicate same-page level-1 noise & ad/promo clutter
    - Enforces monotonic page order so active-row tracking & group ranges never glitch
    - Flattens pointless 1-child accordions into crisp flat rows
    """
    cleaned: list[tuple[int, str, int]] = []
    for lvl, raw_title, page_idx in entries:
        if not (0 <= page_idx < num_pages):
            continue
        title = norm_ws(str(raw_title))
        if not title or _PROMO_NOISE_RE.search(title):
            continue
        cleaned.append((1 if lvl <= 1 else 2, title, page_idx))

    if not cleaned:
        return []

    # Merge split bare number/label + title pairs pointing to the exact same page (e.g. "1" + "Getting Started")
    merged: list[tuple[int, str, int]] = []
    i = 0
    while i < len(cleaned):
        lvl, title, p_idx = cleaned[i]
        if i + 1 < len(cleaned):
            n_lvl, n_title, n_idx = cleaned[i + 1]
            if (
                p_idx == n_idx
                and n_lvl == lvl
                and _BARE_SECTION_NUM_RE.match(title)
                and not _BARE_SECTION_NUM_RE.match(n_title)
            ):
                base = title.rstrip(".:")
                if _NAMED_SECTION_PREFIX_RE.match(base):
                    comb = f"{base}: {n_title}"
                else:
                    comb = f"{base}. {n_title}"
                merged.append((lvl, comb, p_idx))
                i += 2
                continue
        merged.append((lvl, title, p_idx))
        i += 1

    # Group into level-1 parents + deduplicated monotonic level-2 children
    groups: list[tuple[str, int, list[tuple[str, int]]]] = []
    max_l1_page = -1
    for lvl, title, p_idx in merged:
        if lvl == 1 or not groups:
            if p_idx < max_l1_page:
                continue
            if groups and groups[-1][1] == p_idx:
                # Two level-1 entries on the exact same page (e.g. title + subtitle, Preface + blurb): keep the first
                continue
            groups.append((title, p_idx, []))
            max_l1_page = p_idx
        else:
            g_title, g_page, children = groups[-1]
            if p_idx < g_page:
                continue
            if title.lower() == g_title.lower():
                continue
            if children and p_idx <= children[-1][1]:
                continue
            children.append((title, p_idx))

    # Emit final flat/2-level list; flatten trivial 1-child groups so no random 1-item accordions appear
    out: list[tuple[int, str, int]] = []
    for g_title, g_page, children in groups:
        out.append((1, g_title, g_page))
        if len(children) >= 2:
            for c_title, c_page in children:
                out.append((2, c_title, c_page))
    return out


def _clean_raw_outline(raw_toc: list, num_pages: int) -> tuple[list[tuple[int, str, int]], dict[str, float]]:
    """Clean a raw PyMuPDF doc.get_toc() list and measure structural noise metrics."""
    valid = [
        (int(lvl), norm_ws(str(title)), int(page) - 1)
        for lvl, title, page in raw_toc
        if title and 1 <= int(page) <= num_pages
    ]
    if not valid:
        return [], {"bare_nums": 0.0, "same_page_l1_ratio": 0.0}

    # Unwrap single root wrapper node (e.g. whole book nested under one top-level Book Title bookmark)
    while len(valid) >= 3:
        min_lvl = min(lvl for lvl, _, _ in valid)
        top_indices = [idx for idx, (lvl, _, _) in enumerate(valid) if lvl == min_lvl]
        if len(top_indices) == 1 and top_indices[0] == 0:
            valid = valid[1:]
        else:
            break

    min_lvl = min(lvl for lvl, _, _ in valid)
    normed = [(lvl - min_lvl + 1, title, p_idx) for lvl, title, p_idx in valid if title and (lvl - min_lvl + 1) <= 2]

    bare_nums = sum(1 for _lvl, t, _p in normed if _BARE_SECTION_NUM_RE.match(t))
    l1_pages = [p for lvl, _t, p in normed if lvl == 1]
    same_page_l1 = sum(1 for a, b in zip(l1_pages, l1_pages[1:]) if a == b)
    same_page_l1_ratio = same_page_l1 / max(1, len(l1_pages))

    cleaned = _finalize_sidebar_toc(normed, num_pages)
    return cleaned, {"bare_nums": float(bare_nums), "same_page_l1_ratio": same_page_l1_ratio}


def extract_book_toc_from_pages(
    doc: pymupdf.Document,
    book_id: str,
    outline_toc: list[tuple[int, str, int]] | None = None,
) -> list[tuple[int, str, int]]:
    """Scan front pages of a digital PDF for printed Table of Contents pages and build a sidebar TOC."""
    num_pages = len(doc)
    if num_pages < 3:
        return []

    hint_by_page: dict[int, str] = {}
    if outline_toc:
        for _lvl, title, p_idx in outline_toc:
            if p_idx not in hint_by_page:
                hint_by_page[p_idx] = title

    scan_limit = min(32, num_pages)
    toc_pages: list[tuple[int, list[TocItem]]] = []
    first_heading: str | None = None
    found_brief = False
    gap_after_toc = 0

    for p_idx in range(scan_limit):
        hint = hint_by_page.get(p_idx, "")
        page = doc[p_idx]
        page_spans = collect_page_spans(page)
        page_geom = analyze_page_geometry(page, spans=page_spans)
        kind = classify_pdf_page(
            page,
            hint,
            allow_short_toc_continuation=bool(toc_pages),
            spans=page_spans,
            geometry=page_geom,
        )
        if kind == "toc":
            page_hd, items = extract_toc_from_pdf_page(
                doc,
                page,
                book_id,
                outline_toc=outline_toc,
                spans=page_spans,
                geometry=page_geom,
            )
            if not items:
                continue
            is_brief = bool(page_hd and _BRIEF_TOC_HEADING_RE.match(page_hd)) or bool(
                hint and _BRIEF_TOC_HEADING_RE.match(hint)
            )
            if is_brief:
                toc_pages = [(p_idx, items)]
                first_heading = page_hd or "Brief Contents"
                found_brief = True
                gap_after_toc = 0
                continue
            if found_brief:
                # Stop once Brief Contents finishes rather than merging into a 15-page Contents in Detail
                if page_hd and _TOC_HEADING_RE.match(page_hd):
                    break
                if len(toc_pages) < 4:
                    toc_pages.append((p_idx, items))
                    gap_after_toc = 0
                    continue
                break
            if not toc_pages:
                first_heading = page_hd or "Table of Contents"
            toc_pages.append((p_idx, items))
            gap_after_toc = 0
            if len(toc_pages) >= 12:
                break
        elif toc_pages:
            gap_after_toc += 1
            if gap_after_toc >= 2:
                break

    if not toc_pages:
        return []

    return build_sidebar_toc_from_toc_pages(toc_pages, num_pages, first_heading=first_heading)


def build_sidebar_toc_from_toc_pages(
    toc_pages: list[tuple[int, list[TocItem]]],
    num_pages: int,
    *,
    first_heading: str | None = None,
) -> list[tuple[int, str, int]]:
    """Convert extracted (page_idx, TocItems) pages into a clean 2-level sidebar TOC."""
    if not toc_pages or num_pages <= 0:
        return []

    per_page_items: list[tuple[bool, list[TocItem]]] = []
    first_toc_page = toc_pages[0][0]
    for p_idx, items in toc_pages:
        resolved = [it for it in items if it.pdf_page_idx is not None and 0 <= it.pdf_page_idx < num_pages]
        if not resolved:
            continue
        # Unwrap a single root book-title wrapper on the first TOC page (e.g. Chrome/Markdown-to-PDF
        # where the whole TOC is nested under "• Book Title" pointing to page 1).
        if (
            p_idx == first_toc_page
            and len(resolved) >= 4
            and resolved[0].pdf_page_idx == first_toc_page
            and sum(1 for it in resolved if it.level == resolved[0].level) == 1
        ):
            root_lvl = resolved[0].level
            resolved = [
                TocItem(
                    level=max(0, it.level - 1),
                    title=it.title,
                    page_label=it.page_label,
                    pdf_page_idx=it.pdf_page_idx,
                    is_heading=(it.is_heading or it.level - 1 == root_lvl),
                    is_bold=it.is_bold,
                    is_italic=it.is_italic,
                )
                for it in resolved[1:]
                if it.pdf_page_idx != first_toc_page or not _TOC_HEADING_RE.match(it.title)
            ]
        page_has_h = any(it.is_heading for it in resolved)
        per_page_items.append((page_has_h, resolved))

    if not per_page_items:
        return []

    raw_entries: list[tuple[int, str, int]] = []
    for page_has_h, items in per_page_items:
        for it in items:
            if it.pdf_page_idx is None:
                continue
            if page_has_h:
                if it.is_heading:
                    raw_entries.append((1, it.title, it.pdf_page_idx))
                else:
                    if it.level <= 1:
                        raw_entries.append((2, it.title, it.pdf_page_idx))
            else:
                if it.level <= 1:
                    raw_entries.append((it.level + 1, it.title, it.pdf_page_idx))

    if not raw_entries:
        return []

    # Include a convenient top-level jump back to the book's clickable Table of Contents page
    if all(p != first_toc_page for _l, _t, p in raw_entries) and first_toc_page < raw_entries[0][2]:
        raw_entries.insert(0, (1, first_heading or "Table of Contents", first_toc_page))

    return _finalize_sidebar_toc(raw_entries, num_pages)


def build_sidebar_toc(
    doc: pymupdf.Document,
    book_id: str,
    raw_toc: list,
) -> list[tuple[int, str, int]]:
    """Build a clean, predictable 2-level sidebar TOC from embedded outline and/or printed TOC pages."""
    num_pages = len(doc)
    if num_pages == 0:
        return []

    outline_toc, stats = _clean_raw_outline(raw_toc, num_pages)
    l1_count = sum(1 for lvl, _, _ in outline_toc if lvl == 1)
    max_page = max((p for _, _, p in outline_toc), default=0)
    coverage = (max_page + 1) / max(1, num_pages)

    is_noisy = (
        stats["bare_nums"] >= 2
        or stats["same_page_l1_ratio"] > 0.18
        or l1_count > max(35, int(num_pages * 0.22))
    )
    is_sparse = len(outline_toc) < 3 or coverage < 0.40

    if not is_noisy and not is_sparse:
        return outline_toc

    printed_toc = extract_book_toc_from_pages(doc, book_id, outline_toc=outline_toc)
    if not printed_toc:
        return outline_toc

    p_l1 = sum(1 for lvl, _, _ in printed_toc if lvl == 1)
    p_max = max((p for _, _, p in printed_toc), default=0)
    p_cov = (p_max + 1) / max(1, num_pages)
    p_chapters = sum(1 for lvl, t, _ in printed_toc if lvl == 1 and _CHAPTER_LIKE_RE.match(t))

    if len(outline_toc) < 3 and len(printed_toc) >= 3:
        return printed_toc
    if is_sparse and len(printed_toc) >= 3 and p_cov >= 0.45:
        return printed_toc
    if is_noisy and p_l1 >= 3 and p_cov >= 0.50 and (p_chapters >= 2 or p_l1 <= l1_count):
        return printed_toc
    return outline_toc
