"""Typed PDF page layout analyzer, 3-tier figure extractor, and region-level hybrid renderer."""

from __future__ import annotations

import bisect
import hashlib
import logging
import re
from dataclasses import dataclass, field

import numpy as np
import pymupdf

from config import PDF_RENDER_DPI, is_original_language
from models import Book, Chapter, MediaItem
from pdf_code import CODE_RULE_LINE_RE, YAML_KV_RE, detect_code_language
from pdf_profile import (
    ADMONITION_BADGE_LABELS,
    PAGE_NUM_ONLY_RE,
    PIPE_RUNNING_MARGIN_RE,
    BookProfile,
    detect_pdf_margin_rules,
    effective_dark_pill_rect,
    extract_badge_label_from_spans,
    get_clean_text_dict,
    get_or_build_book_profile,
    group_spans_into_rows,
    is_left_of_icon,
    is_mono_font,
    is_right_of_icon,
    is_running_margin_row,
    is_small_icon_rect,
    iter_page_image_rects,
)
from storage import cache_write_lock, get_cached_pdf_doc, pdf_doc_lock
from structured_pages import (
    UNMAPPED_GLYPH_RE,
    IndexEntry,
    PageResolver,
    PageSpan,
    TocItem,
    analyze_page_geometry,
    build_page_resolver,
    classify_pdf_page,
    collect_page_spans,
    extract_glossary_text_from_pdf_page,
    extract_index_from_pdf_page,
    extract_toc_from_pdf_page,
    is_bold_font,
    is_italic_font,
    is_visible_drawing,
    iter_horizontal_rule_rects,
    norm_ws,
    render_index_chapter,
    render_toc_chapter,
)

logger = logging.getLogger(__name__)

CAPTION_PREFIX_RE = re.compile(
    r"^(?:fig(?:ure)?|table|listing|diagram|chart|exhibit|image|photo|illustration)\s+\d+(?:[.\-]\d+)*(?:[:.\s—–\-]|$)",
    re.IGNORECASE,
)
FIG_CAPTION_RE = re.compile(
    r"^(?:fig(?:ure)?|diagram|chart|exhibit|image|photo|illustration)\s+\d+(?:[.\-]\d+)*(?:[:.\s—–\-]|$)",
    re.IGNORECASE,
)
FIG_PROSE_REF_RE = re.compile(
    r"^(?:fig(?:ure)?|table|listing|diagram|chart|exhibit|image)\s+\d+(?:[.\-]\d+)*\s+"
    r"(?:shows?|illustrates?|depicts?|presents?|displays?|demonstrates?|summarizes?|lists?|compares?|"
    r"contains?|provides?|gives?|is|are|was|were|can|may|will|has|have|had|below|above)\b",
    re.IGNORECASE,
)
CALLOUT_PREFIX_RE = re.compile(
    r"^(note|tip|hint|warning|caution|important|try it yourself|exercises?|practice|\d+-\d+\.?)\b",
    re.IGNORECASE,
)
CALLOUT_BOX_TITLE_RE = re.compile(
    r"^(?:note|tip|pro\s+tip|hint|warning|caution|important|info|danger|attention|remember|"
    r"summary|key\s+takeaways?|takeaways?|best\s+practices?|pitfall|watch\s+out|sidebar|aside|"
    r"try\s+it(?:\s+yourself)?|exercises?|examples?|definition|remark|question)\b",
    re.IGNORECASE,
)
UNBOXED_CALLOUT_RE = re.compile(r"^(?:note|tip|warning|caution|important)\s*:", re.IGNORECASE)
FIGURE_BOX_RE = re.compile(
    r"\[\[\s*FIGURE_BOX\s*:\s*(\d{1,4})\s*,\s*(\d{1,4})\s*,\s*(\d{1,4})\s*,\s*(\d{1,4})\s*\]\]",
    re.IGNORECASE,
)
ANY_FIGURE_BOX_RE = re.compile(r"\[\[\s*FIGURE_BOX\b[^\]]*\]\]", re.IGNORECASE)

_STRICT_MATH_FONT_KEYWORDS = (
    "symbol", "cmmi", "cmsy", "cmex", "mtex", "msam", "msbm", "esint", "wasy", "wingdings", "webdings",
)
_DINGBAT_FONT_MAPS: tuple[tuple[str, dict[str, str]], ...] = (
    ("webdings", {"4": "▸", "3": "◂", "5": "▴", "6": "▾", "a": "✓", "r": "×", "=": "●"}),
    ("wingdings3", {"4": "▸", "u": "▸", "p": "▸", "t": "◂", "q": "◂"}),
    ("wingdings", {"l": "●", "n": "■", "u": "◆", "ü": "✓", "û": "✗", "à": "→", "è": "→", "ð": "→", "Ø": "→"}),
    ("dingbat", {"4": "▸", "l": "●", "n": "■", "u": "◆"}),
)


def _remap_dingbat_span(font: str, txt: str) -> tuple[str, bool, bool]:
    """Remap known Webdings/Wingdings/Dingbat ASCII glyphs to Unicode. Returns (text, is_dingbat_font, all_mapped)."""
    fl = font.lower().replace(" ", "").replace("-", "")
    for key, table in _DINGBAT_FONT_MAPS:
        if key in fl:
            out: list[str] = []
            all_ok = True
            for ch in txt:
                if ch.isspace() or ord(ch) > 0x7F and ch not in table:
                    out.append(ch)
                elif ch in table:
                    out.append(table[ch])
                else:
                    out.append(ch)
                    all_ok = False
            return "".join(out), True, all_ok
    return txt, False, True
_SOFT_MATH_FONT_KEYWORDS = (
    "math", "stix", "asana", "euler",
)
_MATH_OP_RE = re.compile(r"[=<>±×÷∑∫∮√∞≈≠≤≥∂∇∈∉∋∪∩⊂⊃⊆⊇∀∃⇒⇔^_]")
_MATH_CHAR_RE = re.compile(r"[∑∫∮√∞≈≠≤≥∂∇∈∉∋∪∩⊂⊃⊆⊇∀∃⇒⇔±×÷⋅∙αβγδεζηθικλμνξπρστυφχψωΔΘΛΞΠΣΦΨΩ]")
_BULLET_PREFIX_RE = re.compile(r"^([•▪▸◦‣●○■□❖➤➢✓✔]\s*|[–—\-*]\s+)(.+)$")
_ORDERED_PREFIX_RE = re.compile(r"^(?:\((\d+)\)|(\d+)[.)])\s+(.*)$")
_SUP_FOOTNOTE_RE = re.compile(r"^[\d,\s\-–—†‡*]+$")
_TRAILING_FN_SUP_RE = re.compile(r'(?:\s*<sup class="fn-ref">[^<]*</sup>)+$')
_FOOTNOTE_ITEM_RE = re.compile(r"^(\d{1,3}|[†‡*])\s+(.+)$")
_MATH_FUNC_NAMES = frozenset({
    "sin", "cos", "tan", "csc", "sec", "cot",
    "sinh", "cosh", "tanh", "arcsin", "arccos", "arctan",
    "log", "exp", "det", "lim", "min", "max", "arg", "sup", "inf",
    "mod", "deg", "dim", "ker", "gcd", "lcm", "rms", "var", "cov", "std",
})
_TRAILING_HYPHEN_RE = re.compile(r"([A-Za-z]{2,})[-\u2010\u2011]$")
_LINE_BREAK_HYPHENS = ("-", "\u2010", "\u2011")
_URL_WRAP_ITALIC_RE = re.compile(r"https?://(?:\S*[/-])?\*$")
_URL_WRAP_PLAIN_RE = re.compile(r"https?://(?:\S*[/-])?$")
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
    "of", "to", "by", "at", "as", "or", "and", "per", "for",
})


def _escape_md_angles(text: str) -> str:
    """Escape literal angle brackets in PDF text so Markdown does not strip <BOS>/<EOS>-style tokens as HTML tags."""
    return text.replace("<", "&lt;").replace(">", "&gt;")

_MD_FENCE_OPEN_RE = re.compile(r"^\s*(`{3,}|~{3,})")
_MD_HEADING_RE = re.compile(r"^\s*#{1,6}\s+(.+?)\s*#*\s*$")
_STANDALONE_ADMON_LINE_RE = re.compile(
    r"^\s*(?:#{1,6}\s+)?(?:\*{1,3}|_{1,3})?\s*(?:note|tip|hint|warning|caution|important)\s*:?\s*(?:\*{1,3}|_{1,3})?\s*$",
    re.IGNORECASE,
)
_PREFIXED_ADMON_LINE_RE = re.compile(
    r"^\s*(?:#{1,6}\s+)?(?:\*{1,3}|_{1,3})?\s*(?:note|tip|hint|warning|caution|important)\s*:\s*",
    re.IGNORECASE,
)
_ALPHA_WORD_RE = re.compile(r"[a-z0-9]+")
_BQ_PREFIX_RE = re.compile(r"^\s*>\s?")
_MD_LEAD_PUNCT_RE = re.compile(r"^[#*_`\s]+")
_MD_TRIM_PUNCT_RE = re.compile(r"^[#*_`\s]+|[*_`\s]+$")
_BQ_ADMON_REPLACE_RE = re.compile(
    r"(^\s*>\s*(?:#{1,6}\s+)?(?:\*{1,3}|_{1,3})?)(?:note|tip|hint|warning|caution|important)\b",
    re.IGNORECASE,
)
_HR_LINE_RE = re.compile(r"^[-_*]{3,}$")


def _rect_overlap_ratio(a: pymupdf.Rect, b: pymupdf.Rect, *, denom: str = "min") -> float:
    inter = a & b
    if inter.is_empty:
        return 0.0
    if denom == "a":
        d = max(1.0, a.get_area())
    elif denom == "b":
        d = max(1.0, b.get_area())
    else:
        d = max(1.0, min(a.get_area(), b.get_area()))
    return inter.get_area() / d


@dataclass(slots=True)
class ExtractedFigure:
    media_id: str
    ink_rect: pymupdf.Rect
    band_rect: pymupdf.Rect


@dataclass(slots=True)
class ExtractedTable:
    rect: pymupdf.Rect
    markdown: str = ""  # Non-empty when cleanly extracted directly; empty falls back to Vision


@dataclass(slots=True)
class PageRegion:
    kind: str  # "heading" | "prose" | "list" | "code" | "callout" | "figure" | "table"
    y0: float
    y1: float
    markdown: str = ""
    table_rect: pymupdf.Rect | None = None


@dataclass(slots=True)
class PagePlan:
    mode: str  # "blank"|"direct-toc"|"direct-index"|"direct-glossary"|"direct-regions"|"hybrid-tables"|"translate-regions"|"vision-toc"|"vision-index"|"vision-page"
    regions: list[PageRegion] = field(default_factory=list)
    table_crops: list[tuple[int, bytes]] = field(default_factory=list)
    img_items: list[str] = field(default_factory=list)
    img_hints: list[str] = field(default_factory=list)
    img_rects: list[pymupdf.Rect] = field(default_factory=list)
    admonition_hints: list[str] = field(default_factory=list)
    admonition_specs: list[tuple[str, str, str]] = field(default_factory=list)
    margin_lines: list[str] = field(default_factory=list)
    vision_rows: list[tuple[float, float, float, float, str]] = field(default_factory=list)
    clip_rect: pymupdf.Rect | None = None
    page_jpg: bytes | None = None
    has_callout: bool = False
    direct_chapter: Chapter | None = None
    toc_heading: str | None = None
    toc_items: list[TocItem] = field(default_factory=list)
    toc_trailing_html: str = ""
    toc_trailing_texts: list[str] = field(default_factory=list)
    index_entries: list[IndexEntry] = field(default_factory=list)
    glossary_text: str = ""
    toc_resolver: PageResolver | None = None
    profile: BookProfile | None = None


def register_page_media(
    book: Book,
    page_idx: int,
    kind: str,
    seq: int,
    png_bytes: bytes,
    *,
    img_hash: str | None = None,
) -> str:
    """Register a PNG asset for a 0-based PDF page into book.media and its page-media index."""
    digest = img_hash or hashlib.sha1(png_bytes).hexdigest()[:8]
    media_id = f"{book.book_id[:12]}-p{page_idx + 1}-{kind}{seq}-{digest}"
    item = MediaItem(media_id=media_id, mime_type="image/png", data=png_bytes)
    with cache_write_lock:
        book.add_page_media(page_idx, item)
    return media_id


def purge_page_media(book: Book, page_idx: int, keep_ids: set[str] | None = None) -> None:
    """Remove stale book.media entries for a PDF page before storing fresh ones (e.g. on re-parse)."""
    with cache_write_lock:
        if keep_ids is None:
            book.clear_page_media(page_idx)
            return
        for mid, _item in book.get_page_media(page_idx):
            if mid not in keep_ids:
                book.media.pop(mid, None)
                mids = book._page_media_index.get(page_idx)
                if mids is not None:
                    mids.discard(mid)


def join_prose_lines(prev_md: str, next_md: str) -> str:
    """Join two wrapped prose lines into one paragraph, inspecting only the trailing token (O(1) regex scan)."""
    next_ends_soft = next_md.endswith("\u00ad")
    next_clean = next_md.replace("\u00ad", "") if "\u00ad" in next_md else next_md
    if next_ends_soft:
        next_clean = f"{next_clean}\u00ad"
    if not prev_md:
        return next_clean
    sp_idx = prev_md.rfind(" ")
    tail_raw = prev_md[sp_idx + 1 :] if sp_idx >= 0 else prev_md
    ends_with_soft_hyphen = tail_raw.endswith("\u00ad")
    if "\u00ad" in tail_raw:
        tail = tail_raw.replace("\u00ad", "")
        prev_prefix = (prev_md[: sp_idx + 1] if sp_idx >= 0 else "") + tail
    else:
        tail = tail_raw
        prev_prefix = prev_md
    if tail.endswith("*") and next_clean.startswith("*") and _URL_WRAP_ITALIC_RE.search(tail):
        return prev_prefix[:-1] + next_clean[1:]
    if "://" in tail and _URL_WRAP_PLAIN_RE.search(tail):
        return prev_prefix + next_clean
    if ends_with_soft_hyphen and next_clean and next_clean[0].islower():
        return prev_prefix + next_clean
    if tail.endswith(_LINE_BREAK_HYPHENS) and next_clean and next_clean[0].islower():
        m = _TRAILING_HYPHEN_RE.search(tail)
        if m:
            if m.group(1).lower() in _KEEP_HYPHEN_PREFIXES:
                return prev_prefix[:-1] + "-" + next_clean
            return prev_prefix[:-1] + next_clean
    return f"{prev_prefix} {next_clean}"


def _strip_span_prefix(
    sp_list: list[tuple[str, float, bool, bool, bool, float, float]],
    n_chars: int,
) -> list[tuple[str, float, bool, bool, bool, float, float]]:
    out: list[tuple[str, float, bool, bool, bool, float, float]] = []
    skip_lead_ws = True
    rem = n_chars
    trim_ws = True
    for txt, sz, is_mono, is_bold, is_italic, sx0, sx1 in sp_list:
        if skip_lead_ws:
            txt = txt.lstrip(" \t")
            if not txt:
                continue
            skip_lead_ws = False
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


def compute_content_clip_rect(
    page: pymupdf.Page,
    spans: list[PageSpan],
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


def trim_pixmap_margins(
    pix: pymupdf.Pixmap,
    pad: int = 12,
    *,
    min_ink_pixels: int = 0,
    diff_thresh: int = 10,
    ensure_white_quiet_zone: bool = False,
    out_frac_box: list[tuple[float, float, float, float]] | None = None,
) -> bytes | None:
    """Trim uniform near-white outer margins from a rendered figure pixmap down to exact ink bounds + padding."""
    w, h, n = pix.width, pix.height, pix.n
    if min_ink_pixels > 0 and (w < 16 or h < 16 or n < 3):
        return None
    if w >= 8 and h >= 8 and n >= 3:
        arr = np.frombuffer(pix.samples_mv, dtype=np.uint8).reshape(h, w, n)
        rgb = arr[:, :, :3]
        border = np.concatenate([rgb[0, :], rgb[-1, :], rgb[:, 0], rgb[:, -1]], axis=0)
        bg = np.median(border, axis=0)
        bg_is_light = bool(np.all(bg >= 235))
        if bg_is_light:
            lo = np.clip(bg - diff_thresh, 0, 255).astype(np.uint8)
            hi = np.clip(bg + diff_thresh, 0, 255).astype(np.uint8)
            ink = np.any((rgb < lo) | (rgb > hi), axis=2)
            if min_ink_pixels > 0 and int(np.count_nonzero(ink)) < min_ink_pixels:
                return None
            ys = np.where(np.any(ink, axis=1))[0]
            xs = np.where(np.any(ink, axis=0))[0]
            if ys.size and xs.size:
                if out_frac_box is not None:
                    out_frac_box.append((
                        float(xs[0]) / max(1.0, float(w)),
                        float(ys[0]) / max(1.0, float(h)),
                        float(xs[-1] + 1) / max(1.0, float(w)),
                        float(ys[-1] + 1) / max(1.0, float(h)),
                    ))
                x0 = max(0, int(xs[0]) - pad)
                y0 = max(0, int(ys[0]) - pad)
                x1 = min(w, int(xs[-1]) + 1 + pad)
                y1 = min(h, int(ys[-1]) + 1 + pad)
                if min_ink_pixels > 0 and ((x1 - x0) < 16 or (y1 - y0) < 16):
                    return None
                cropped = np.ascontiguousarray(arr[y0:y1, x0:x1, :3])
                if ensure_white_quiet_zone and pad > 0:
                    need_l = max(0, pad - int(xs[0]))
                    need_t = max(0, pad - int(ys[0]))
                    need_r = max(0, pad - (w - 1 - int(xs[-1])))
                    need_b = max(0, pad - (h - 1 - int(ys[-1])))
                    if need_l or need_t or need_r or need_b:
                        cropped = np.ascontiguousarray(
                            np.pad(cropped, ((need_t, need_b), (need_l, need_r), (0, 0)), constant_values=255)
                        )
                ch, cw = cropped.shape[:2]
                if cw != w or ch != h:
                    return pymupdf.Pixmap(pymupdf.csRGB, cw, ch, cropped.tobytes(), False).tobytes("png")
        elif ensure_white_quiet_zone and pad > 0:
            edge_dark = float(np.mean(np.min(border, axis=1) < 100))
            if edge_dark >= 0.25 and float(np.mean(np.max(rgb, axis=2) >= 200)) >= 0.20:
                padded = np.ascontiguousarray(
                    np.pad(arr[:, :, :3], ((pad, pad), (pad, pad), (0, 0)), constant_values=255)
                )
                ph_p, pw_p = padded.shape[:2]
                return pymupdf.Pixmap(pymupdf.csRGB, pw_p, ph_p, padded.tobytes(), False).tobytes("png")
    return pix.tobytes("png")


def inspect_prose_page_pixels(
    page: pymupdf.Page | None,
    prose_boxes: list[tuple[float, float, float, float]],
    *,
    pixmap: pymupdf.Pixmap | None = None,
    clip_rect: pymupdf.Rect | None = None,
    page_rect: pymupdf.Rect | None = None,
    check_left_ink: bool = True,
) -> tuple[bool, bool]:
    """Single pixel pass returning (has_shaded_prose_bg, has_unextracted_left_ink)."""
    if not prose_boxes:
        return False, False
    if pixmap is None:
        if page is None:
            return False, False
        try:
            pixmap = page.get_pixmap(dpi=72, alpha=False)
        except Exception:
            return False, False
        rect = page.rect
    else:
        rect = (
            clip_rect
            if clip_rect is not None
            else (
                page_rect
                if page_rect is not None
                else (page.rect if page is not None else pymupdf.Rect(0, 0, pixmap.width, pixmap.height))
            )
        )
    origin_x, origin_y = rect.x0, rect.y0
    span_w, span_h = max(1.0, rect.width), max(1.0, rect.height)
    w, h, n = pixmap.width, pixmap.height, pixmap.n
    if w < 16 or h < 16 or n < 3:
        return False, False
    arr = np.frombuffer(pixmap.samples_mv, dtype=np.uint8).reshape(h, w, n)
    sx = w / span_w
    sy = h / span_h

    def _px(x_pt: float, y_pt: float) -> tuple[int, int, int]:
        ix = max(0, min(w - 1, int(round((x_pt - origin_x) * sx))))
        iy = max(0, min(h - 1, int(round((y_pt - origin_y) * sy))))
        return (int(arr[iy, ix, 0]), int(arr[iy, ix, 1]), int(arr[iy, ix, 2]))

    corners = [
        _px(origin_x + 6.0, origin_y + 6.0),
        _px(origin_x + span_w - 6.0, origin_y + 6.0),
        _px(origin_x + 6.0, origin_y + span_h - 6.0),
        _px(origin_x + span_w - 6.0, origin_y + span_h - 6.0),
        _px(origin_x + 6.0, origin_y + span_h * 0.35),
        _px(origin_x + span_w - 6.0, origin_y + span_h * 0.35),
        _px(origin_x + 6.0, origin_y + span_h * 0.65),
        _px(origin_x + span_w - 6.0, origin_y + span_h * 0.65),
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
            lp1 = _px(max(origin_x + 2.0, x0 - 4.0), cy)
            lp2 = _px(max(origin_x + 2.0, x0 - 8.0), cy)
            rp1 = _px(min(origin_x + span_w - 2.0, x1 + 4.0), cy)
            l_d1, l_d2, r_d1 = _diff(lp1, bg), _diff(lp2, bg), _diff(rp1, bg)
            both_sides_shaded = l_d1 >= 10 and r_d1 >= 10 and _diff(lp1, rp1) <= 22
            left_pad_shaded = (
                (x0 - 8.0) >= (origin_x + 2.0) and l_d1 >= 10 and l_d2 >= 10 and _diff(lp1, lp2) <= 15
            )
            if both_sides_shaded or left_pad_shaded:
                if both_sides_shaded and max(l_d1, r_d1) >= 45:
                    has_shaded = True
                else:
                    shaded_hits += 1
                    if shaded_hits >= 2:
                        has_shaded = True
        if check_left_ink and not has_unextracted_ink and (x1 - x0) >= 60.0:
            lx0 = max(0, int(round((x0 - 42.0 - origin_x) * sx)))
            lx1 = max(0, min(w, int(round((x0 - 4.0 - origin_x) * sx))))
            ly0 = max(0, int(round((y0 + 1.0 - origin_y) * sy)))
            ly1 = max(0, min(h, int(round((y1 - 1.0 - origin_y) * sy))))
            if (lx1 - lx0) >= 10 and (ly1 - ly0) >= 4:
                patch = arr[ly0:ly1, lx0:lx1, :3].astype(np.int16)
                ink_cols = np.any(np.max(np.abs(patch - bg_arr), axis=2) >= 65, axis=0)
                idx_cols = np.where(ink_cols)[0]
                if idx_cols.size >= 4 and (int(idx_cols[-1]) - int(idx_cols[0]) + 1) >= 9:
                    ink_hits += 1
                    if ink_hits >= 2:
                        has_unextracted_ink = True
        if has_shaded and (has_unextracted_ink or not check_left_ink):
            break
    return has_shaded, has_unextracted_ink


def _clip_text_len(spans: list[PageSpan], rect: pymupdf.Rect) -> int:
    return sum(
        len(s[4].strip())
        for s in spans
        if rect.x0 <= (s[0] + s[2]) * 0.5 <= rect.x1 and rect.y0 <= (s[1] + s[3]) * 0.5 <= rect.y1
    )


def classify_page_rows(
    spans: list[PageSpan] | None,
    pw: float,
    ph: float,
    diagram_box_rects: list[pymupdf.Rect] = (),  # type: ignore[assignment]
) -> tuple[
    list[tuple[float, float, float, float, str, float, bool]],
    list[tuple[float, float]],
    list[tuple[float, float, float, float]],
    list[tuple[int, float, float, float, float]],
    list[float],
    list[bool],
]:
    """Classify page text rows into prose, figure captions, and prose-free band boundaries."""
    row_seg_lens: list[int] = []
    page_rows = group_spans_into_rows(spans, out_seg_lens=row_seg_lens)
    row_sizes = sorted(r[5] for r in page_rows) if page_rows else [10.0]
    med_row_sz = row_sizes[len(row_sizes) // 2]

    boundary_ys: list[tuple[float, float]] = []
    fig_captions: list[tuple[int, float, float, float, float]] = []
    fig_caption_ys: list[float] = []
    prose_rows: list[tuple[float, float, float, float]] = []
    row_is_prose: list[bool] = []
    row_is_caption_line: list[bool] = []
    if diagram_box_rects:
        dr_sorted = sorted(diagram_box_rects, key=lambda dr: dr.y0)
        dr_y0s = [dr.y0 for dr in dr_sorted]
        max_dr_h = max(dr.height for dr in dr_sorted)
    else:
        dr_sorted = []
        dr_y0s = []
        max_dr_h = 0.0
    for r_idx, (rx0, ry0, rx1, ry1, rtxt, rsz, rbold) in enumerate(page_rows):
        in_margin = ry1 < ph * 0.09 or ry0 > ph * 0.91
        max_seg = row_seg_lens[r_idx] if r_idx < len(row_seg_lens) else len(rtxt)
        rcx, rcy = (rx0 + rx1) * 0.5, (ry0 + ry1) * 0.5
        if dr_sorted:
            dr_lo = bisect.bisect_left(dr_y0s, ry0 - max_dr_h - 6.0)
            dr_hi = bisect.bisect_right(dr_y0s, ry1 + 6.0)
            dr_window = dr_sorted[dr_lo:dr_hi]
        else:
            dr_window = ()
        in_diagram_box = bool(dr_window) and (rx1 - rx0) < pw * 0.60 and any(
            dr.x0 - 2.0 <= rcx <= dr.x1 + 2.0 and dr.y0 - 2.0 <= rcy <= dr.y1 + 2.0 for dr in dr_window
        )
        is_caption = bool(CAPTION_PREFIX_RE.match(rtxt)) and not bool(FIG_PROSE_REF_RE.match(rtxt))
        is_caption_cont = (
            not is_caption
            and not in_diagram_box
            and r_idx > 0
            and row_is_caption_line[r_idx - 1]
            and (ry0 - page_rows[r_idx - 1][3]) <= 10.0
            and rsz <= page_rows[r_idx - 1][5] * 1.05
            and len(rtxt) >= 3
        )
        alpha_cnt = sum(1 for ch in rtxt if ch.isalpha())
        is_prose = (max_seg >= 38) and (alpha_cnt >= 18) and not is_caption and not is_caption_cont and not in_diagram_box
        is_para_tail = (
            not is_caption
            and not is_caption_cont
            and not in_diagram_box
            and r_idx > 0
            and row_is_prose[r_idx - 1]
            and (ry0 - page_rows[r_idx - 1][3]) <= 16.0
            and rtxt.endswith((".", "?", "!", ":", "”", '"'))
        )
        near_drawing = bool(dr_window) and any(
            dr.y1 >= ry0 - 6.0 and dr.y0 <= ry1 + 6.0 for dr in dr_window
        )
        is_multi_col_label = (max_seg < 32) and (len(rtxt) > max_seg * 1.8)
        prev_was_label_row = (
            r_idx > 0
            and not row_is_prose[r_idx - 1]
            and not row_is_caption_line[r_idx - 1]
            and (ry0 - page_rows[r_idx - 1][3]) <= 12.0
            and abs(rsz - page_rows[r_idx - 1][5]) <= 0.5
            and rbold == page_rows[r_idx - 1][6]
            and (not boundary_ys or boundary_ys[-1][1] != page_rows[r_idx - 1][3])
        )
        is_heading = (
            not in_diagram_box
            and not prev_was_label_row
            and len(rtxt) >= 4
            and (
                rsz >= med_row_sz * 1.12
                or (
                    rbold
                    and bool(diagram_box_rects)
                    and not near_drawing
                    and not is_multi_col_label
                    and rsz >= med_row_sz * 0.90
                )
            )
        )
        row_is_prose.append(is_prose)
        row_is_caption_line.append(is_caption or is_caption_cont)
        if is_prose or is_para_tail:
            prose_rows.append((rx0, ry0, rx1, ry1))
        if is_caption and FIG_CAPTION_RE.match(rtxt):
            fig_captions.append((r_idx, rx0, ry0, rx1, ry1))
            fig_caption_ys.append(ry0)
        if in_margin or is_prose or is_para_tail or is_caption or is_caption_cont or is_heading:
            boundary_ys.append((ry0, ry1))
    return page_rows, boundary_ys, prose_rows, fig_captions, fig_caption_ys, row_is_caption_line


def _extract_figures_and_icons(
    page: pymupdf.Page,
    book: Book,
    page_idx: int,
    profile: BookProfile,
    *,
    spans: list[PageSpan],
    page_text_len: int,
    raw_images: list,
    drawings: list[dict],
    raw_dict: dict,
) -> tuple[
    list[ExtractedFigure],
    list[str],
    bool,
    pymupdf.Rect,
    list[dict],
    list[tuple[float, float, float, float, str, float, bool]],
    list[ExtractedTable],
    list[tuple[pymupdf.Rect, str]],
    list[pymupdf.Rect],
    list[str],
    bool,
]:
    """Extract figures (3-tier), identify profile-matched admonition icons, detect tables, and compute clean clip_rect."""
    positioned: list[tuple[float, float, float, float, str, pymupdf.Rect]] = []
    raster_rects: list[pymupdf.Rect] = []
    raster_entries: list[tuple[pymupdf.Rect, str]] = []
    superseded_ids: set[str] = set()
    seen_xrefs: set[int] = set()
    pic_counter = 0
    pw, ph = page.rect.width, page.rect.height
    page_area = max(1.0, pw * ph)

    def _store_image(kind: str, png_bytes: bytes, ink_rect: pymupdf.Rect, band_rect: pymupdf.Rect) -> str:
        nonlocal pic_counter
        media_id = register_page_media(book, page_idx, kind, pic_counter, png_bytes)
        pic_counter += 1
        positioned.append((ink_rect.y0, ink_rect.x0, ink_rect.y1, ink_rect.x1, media_id, band_rect))
        return media_id

    raster_clusters: list[dict] = []
    if raw_images:
        for vis_rect, xref, iw, ih in iter_page_image_rects(page, raw_images=raw_images, min_px=24):
            if (vis_rect.get_area() / page_area) > 0.72:
                clip_len = _clip_text_len(spans, vis_rect)
                if clip_len >= 120 or (page_text_len >= 80 and clip_len >= page_text_len * 0.55):
                    continue
            raster_rects.append(vis_rect)
            merged_cluster = None
            for cl in raster_clusters:
                if _rect_overlap_ratio(vis_rect, cl["rect"], denom="min") >= 0.45:
                    merged_cluster = cl
                    break
            if merged_cluster is not None:
                merged_cluster["rect"] = (merged_cluster["rect"] | vis_rect) & page.rect
                merged_cluster["max_w"] = max(merged_cluster["max_w"], iw)
                merged_cluster["max_h"] = max(merged_cluster["max_h"], ih)
                continue
            raster_clusters.append({"rect": vis_rect, "max_w": iw, "max_h": ih, "xref": xref})

    try:
        body_drawings = [
            d
            for d in drawings
            if (dr := d.get("rect")) is not None
            and is_visible_drawing(d, pw, ph)
            and not (dr.width >= pw * 0.50 and dr.height <= 3.0 and (dr.y1 < ph * 0.10 or dr.y0 > ph * 0.90))
        ]
    except Exception:
        drawings = []
        body_drawings = []

    nonempty_spans_y = sorted((s for s in spans if s[4].strip()), key=lambda s: s[1])
    span_y0s = [s[1] for s in nonempty_spans_y]
    max_span_h = max((s[3] - s[1] for s in nonempty_spans_y), default=0.0)

    def _is_vector_bullet_dot(dr: pymupdf.Rect) -> bool:
        """Return True for tiny glyph-sized vector bullet dots/squares/circles (e.g. Chrome/HTML-to-PDF lists)."""
        if dr.width > 9.0 or dr.height > 9.0 or not nonempty_spans_y:
            return False
        cy = (dr.y0 + dr.y1) * 0.5
        lo = bisect.bisect_left(span_y0s, cy - max_span_h - 4.0)
        hi = bisect.bisect_right(span_y0s, cy + 4.0)
        return any(
            s[1] - 4.0 <= cy <= s[3] + 4.0 and (dr.x1 - 2.0) <= s[0] <= (dr.x1 + 30.0)
            for s in nonempty_spans_y[lo:hi]
        )

    # Exclude vector bullet dots from body_drawings before clustering so nested bullet columns
    # never cluster into a tall Tier 2 figure strip.
    body_drawings = [
        d for d in body_drawings if (dr := d.get("rect")) is not None and not _is_vector_bullet_dot(dr)
    ]

    drawing_rects = [dr for d in drawings if (dr := d.get("rect")) is not None]
    non_rule_drawings = [
        dr
        for d in body_drawings
        if (dr := d.get("rect")) is not None
        and not (dr.width >= pw * 0.45 and dr.height <= 3.0)
        and not (dr.width > pw * 0.90 and dr.height > ph * 0.85)
        and (dr.width >= 2.0 or dr.height >= 2.0)
    ]
    body_h_rule_rects = [
        dr for d in body_drawings if (dr := d.get("rect")) is not None and dr.width >= pw * 0.45 and dr.height <= 3.0
    ]
    diagram_box_rects = [dr for dr in non_rule_drawings if dr.width < pw * 0.65 and dr.height >= 8.0]
    page_rows, boundary_ys, prose_rows, fig_captions, fig_caption_ys, row_is_caption_line = classify_page_rows(
        spans, pw, ph, diagram_box_rects
    )

    # Identify margin icons using the BookProfile Icon Registry (with left-margin indented-prose fallback).
    detected_admonitions: list[tuple[pymupdf.Rect, str]] = []
    all_icon_rects: list[pymupdf.Rect] = []
    if page_rows:
        est_body_left = profile.body_x0_for(page_idx)

        def _classify_margin_icon(rect: pymupdf.Rect, xref: int = 0) -> str | None:
            """Return 'Note'|'Tip'|'Warning'|'Ignore' if rect is a margin icon, else None."""
            if not is_small_icon_rect(rect, pw * 0.58):
                return None
            aspect = rect.width / max(1.0, rect.height)
            max_aspect = 8.5 if rect.height < 16.0 else 2.4
            if not (0.40 <= aspect <= max_aspect):
                return None
            if any(is_left_of_icon(rect, r[2], r[1], r[3]) for r in page_rows):
                return None
            near_right = [
                r
                for r in page_rows
                if len(r[4]) >= 8 and is_right_of_icon(rect, r[0], r[1], r[3])
            ]
            if not near_right:
                return None
            matched_entry, color_hint = profile.match_icon(page, rect, xref)
            if matched_entry is not None:
                return matched_entry.role
            if rect.x0 > max(pw * 0.28, est_body_left + 44.0) or rect.x1 > pw * 0.44:
                return None
            right_rows = [
                r
                for r in near_right
                if r[0] <= (rect.x1 + 78.0)
                and r[0] <= pw * 0.48
                and r[1] <= rect.y1 + 12.0
                and len(r[4]) >= 18
                and (r[2] >= pw * 0.48 or len(r[4]) >= 24)
            ]
            if not right_rows:
                return None
            if any((rect.y1 - 4.0) <= cy <= (rect.y1 + 32.0) for cy in fig_caption_ys):
                return None
            if any(r[0] >= est_body_left + 18.0 for r in right_rows):
                return color_hint
            return None

        kept_rasters: list[dict] = []
        for cl in raster_clusters:
            role = _classify_margin_icon(cl["rect"], int(cl.get("xref") or 0))
            if role is not None:
                all_icon_rects.append(cl["rect"])
                if role != "Ignore":
                    detected_admonitions.append((cl["rect"], role))
            else:
                if cl["max_w"] >= 32 and cl["max_h"] >= 32:
                    kept_rasters.append(cl)
        raster_clusters = kept_rasters

        icon_vec_drawings = [
            d
            for d in body_drawings
            if (dr := d.get("rect")) is not None
            and dr.x1 <= pw * 0.58 + 4.0
            and dr.width <= 108.0
            and dr.height <= 108.0
        ]
        try:
            tight_vecs = (
                [pymupdf.Rect(rc) & page.rect for rc in page.cluster_drawings(drawings=icon_vec_drawings, x_tolerance=10, y_tolerance=10)]
                if icon_vec_drawings
                else []
            )
        except Exception:
            tight_vecs = []
        for rc in tight_vecs:
            merged_raster = False
            for ai, (ar, albl) in enumerate(detected_admonitions):
                if not (rc & ar).is_empty and rc.width <= 104.0 and rc.height <= 104.0:
                    merged_rect = (ar | rc) & page.rect
                    detected_admonitions[ai] = (merged_rect, albl)
                    all_icon_rects.append(merged_rect)
                    merged_raster = True
                    break
            if merged_raster or any(not (rc & ir).is_empty for ir in all_icon_rects):
                continue
            role = _classify_margin_icon(rc, 0)
            if role is not None:
                all_icon_rects.append(rc)
                if role != "Ignore":
                    detected_admonitions.append((rc, role))

        if all_icon_rects:
            body_drawings = [
                d
                for d in body_drawings
                if (dr := d.get("rect")) is not None
                and not any(
                    dr.x0 >= ir.x0 - 6.0 and dr.x1 <= ir.x1 + 6.0 and dr.y0 >= ir.y0 - 6.0 and dr.y1 <= ir.y1 + 6.0
                    for ir in all_icon_rects
                )
            ]
            non_rule_drawings = [
                dr
                for dr in non_rule_drawings
                if not any(
                    dr.x0 >= ir.x0 - 6.0 and dr.x1 <= ir.x1 + 6.0 and dr.y0 >= ir.y0 - 6.0 and dr.y1 <= ir.y1 + 6.0
                    for ir in all_icon_rects
                )
            ]
            detected_admonitions.sort(key=lambda item: item[0].y0)

    # Exclude large fill-only shaded card backgrounds (that enclose >= 2 text rows) from clustering
    # so diagrams inside callout boxes don't merge with box prose, while wide single-label diagram bars
    # (like "Azure Resource Manager") remain intact.
    cluster_drawings_src = [
        d
        for d in body_drawings
        if not (
            (dr := d.get("rect")) is not None
            and d.get("fill") is not None
            and d.get("color") is None
            and dr.width >= pw * 0.42
            and dr.height >= 40.0
            and sum(
                1
                for r in page_rows
                if dr.x0 - 2.0 <= (r[0] + r[2]) * 0.5 <= dr.x1 + 2.0
                and dr.y0 - 2.0 <= (r[1] + r[3]) * 0.5 <= dr.y1 + 2.0
            )
            >= 2
        )
    ]
    try:
        clusters = (
            [
                pymupdf.Rect(rc)
                for rc in page.cluster_drawings(drawings=cluster_drawings_src, x_tolerance=28, y_tolerance=18)
                if not (rc.width > pw * 0.90 and rc.height > ph * 0.85)
            ]
            if cluster_drawings_src
            else []
        )
    except Exception:
        clusters = []

    # Defer raster figure get_pixmap/PNG encoding until after Tier 1/Tier 2 vector bands and tables
    # decide which rasters are superseded.
    pending_rasters: list[tuple[str, pymupdf.Rect, dict]] = []
    for cl_i, cl in enumerate(raster_clusters):
        xref = int(cl.get("xref") or 0)
        if xref and xref in seen_xrefs:
            continue
        if xref:
            seen_xrefs.add(xref)
        img_rect = cl["rect"]
        placeholder_id = f"__pending_raster_{cl_i}"
        pending_rasters.append((placeholder_id, img_rect, cl))
        raster_entries.append((img_rect, placeholder_id))

    # Tier 1 (Caption-Anchored Band Extraction) & Tier 2 (Prose-Bounded Slot Union) for vector/composite diagrams.
    vec_candidates: list[tuple[pymupdf.Rect, list[str]]] = []
    tier1_covered: list[pymupdf.Rect] = []
    uncaptured_fig_gap = False

    def _side_prose_band(b_top: float, b_bot: float, vis_rect: pymupdf.Rect) -> pymupdf.Rect:
        left_p = [p[2] for p in prose_rows if p[3] > b_top + 4.0 and p[1] < b_bot - 4.0 and p[2] <= vis_rect.x0 + 4.0]
        right_p = [p[0] for p in prose_rows if p[3] > b_top + 4.0 and p[1] < b_bot - 4.0 and p[0] >= vis_rect.x1 - 4.0]
        if not left_p and not right_p:
            return pymupdf.Rect(page.rect.x0 + 4.0, b_top, page.rect.x1 - 4.0, b_bot) & page.rect
        bx0 = max(max(left_p) + 4.0, vis_rect.x0 - 36.0) if left_p else max(page.rect.x0 + 4.0, vis_rect.x0 - 36.0)
        bx1 = min(min(right_p) - 4.0, vis_rect.x1 + 36.0) if right_p else min(page.rect.x1 - 4.0, vis_rect.x1 + 36.0)
        return pymupdf.Rect(bx0, b_top, bx1, b_bot) & page.rect

    def _probe_caption_band(
        b_top: float,
        b_bot: float,
        *,
        caption_edge_y: float | None = None,
        max_gap_from_caption: float | None = None,
        clip_x1: float | None = None,
    ) -> tuple[str, pymupdf.Rect, list[str]] | None:
        if (b_bot - b_top) < 16.0:
            return None
        b_drawings = [
            dr
            for dr in non_rule_drawings
            if (b_top - 4.0) <= ((dr.y0 + dr.y1) * 0.5) <= (b_bot + 4.0)
            and dr.y1 > b_top
            and dr.y0 < b_bot
            and (clip_x1 is None or dr.x1 <= clip_x1 + 2.0)
        ]
        b_rules = [
            dr
            for dr in body_h_rule_rects
            if (b_top - 4.0) <= ((dr.y0 + dr.y1) * 0.5) <= (b_bot + 4.0)
            and dr.y1 > b_top
            and dr.y0 < b_bot
            and (clip_x1 is None or dr.x1 <= clip_x1 + 2.0)
        ]
        b_rasters = [
            (r, mid)
            for r, mid in raster_entries
            if (b_top - 4.0) <= ((r.y0 + r.y1) * 0.5) <= (b_bot + 4.0)
            and r.y1 > b_top
            and r.y0 < b_bot
            and (clip_x1 is None or r.x1 <= clip_x1 + 2.0)
        ]
        has_enough = (
            len(b_drawings) >= 2
            or (len(b_drawings) == 1 and b_drawings[0].get_area() >= 1200.0)
            or (bool(b_drawings) and bool(b_rules))
            or len(b_rules) >= 2
        )
        if not has_enough and not b_rasters:
            return None
        vis_parts = list(b_drawings) + (b_rules if (b_drawings or len(b_rules) >= 2) else []) + [r for r, _mid in b_rasters]
        vis_rect = pymupdf.Rect(
            min(vp.x0 for vp in vis_parts),
            min(vp.y0 for vp in vis_parts),
            max(vp.x1 for vp in vis_parts),
            max(vp.y1 for vp in vis_parts),
        )
        is_shallow_wide = vis_rect.width >= 90.0 and vis_rect.height >= 4.0
        if not is_shallow_wide and (vis_rect.width < 20.0 or vis_rect.height < 16.0 or vis_rect.get_area() < 800.0):
            return None
        if max_gap_from_caption is not None and caption_edge_y is not None:
            gap = (vis_rect.y0 - caption_edge_y) if vis_rect.y0 >= caption_edge_y else (caption_edge_y - vis_rect.y1)
            if gap > max_gap_from_caption:
                return None
        if len(b_rasters) == 1 and (not b_drawings or b_rasters[0][0].get_area() >= vis_rect.get_area() * 0.65):
            return ("native", vis_rect, [])
        band_rect = _side_prose_band(b_top, b_bot, vis_rect)
        if clip_x1 is not None:
            band_rect = pymupdf.Rect(band_rect.x0, band_rect.y0, min(band_rect.x1, clip_x1), band_rect.y1) & page.rect
        if band_rect.is_empty or band_rect.width < 36.0 or band_rect.height < 16.0:
            band_rect = (vis_rect + (-8, -8, 8, 8)) & page.rect
            if clip_x1 is not None:
                band_rect = pymupdf.Rect(band_rect.x0, band_rect.y0, min(band_rect.x1, clip_x1), band_rect.y1) & page.rect
        return ("vec", band_rect, [mid for _r, mid in b_rasters])

    for cap_idx, cx0, cap_y0, _cx1, cap_y1 in fig_captions:
        cap_block_y1 = cap_y1
        k = cap_idx + 1
        while k < len(page_rows) and row_is_caption_line[k] and not CAPTION_PREFIX_RE.match(page_rows[k][4]):
            cap_block_y1 = page_rows[k][3]
            k += 1
        above_y1 = max((by1 for _by0, by1 in boundary_ys if by1 <= cap_y0 - 2.0), default=page.rect.y0 + 2.0)
        below_y0 = min((by0 for by0, _by1 in boundary_ys if by0 >= cap_block_y1 + 2.0), default=page.rect.y1 - 2.0)
        # Side-placed figure caption (e.g. Manning diagrams with "Figure 3.1 ..." right of bottom icons/labels):
        # extend the band down past the caption baseline so bottom icons & labels are not cropped off,
        # and clamp band_rect.x1 left of the caption so caption text is excluded from the image.
        is_right_side_cap = cx0 >= (page.rect.x0 + pw * 0.45) and any(
            r.x1 <= cx0 - 4.0 and r.y1 >= cap_y0 - 24.0 and r.y0 <= cap_block_y1 + 4.0
            for r in non_rule_drawings
        ) or (
            cx0 >= (page.rect.x0 + pw * 0.45)
            and any(
                r.x1 <= cx0 - 4.0 and r.y1 >= cap_y0 - 24.0 and r.y0 <= cap_block_y1 + 4.0
                for r, _mid in raster_entries
            )
        )
        if is_right_side_cap:
            t1_res = _probe_caption_band(
                max(page.rect.y0 + 4.0, above_y1 + 2.0),
                min(page.rect.y1 - 4.0, below_y0 - 2.0, cap_block_y1 + 6.0),
                clip_x1=cx0 - 4.0,
            )
        else:
            t1_res = _probe_caption_band(max(page.rect.y0 + 4.0, above_y1 + 2.0), cap_y0 - 2.0)
        if t1_res is None:
            t1_res = _probe_caption_band(
                cap_block_y1 + 2.0,
                min(page.rect.y1 - 4.0, below_y0 - 2.0),
                caption_edge_y=cap_block_y1,
                max_gap_from_caption=54.0,
            )
        if t1_res is not None:
            kind, b_rect, sub_mids = t1_res
            tier1_covered.append(b_rect)
            if kind == "vec":
                vec_candidates.append((b_rect, sub_mids))
        elif (cap_y0 - above_y1) >= 44.0 or (below_y0 - cap_block_y1) >= 44.0:
            uncaptured_fig_gap = True

    tier2_clusters = [
        pymupdf.Rect(rc)
        for rc in clusters
        if not ((rc.width < 8.0 and rc.height < 8.0) or (rc.width >= pw * 0.45 and rc.height <= 3.0))
        and not any(_rect_overlap_ratio(rc, cov, denom="a") > 0.50 for cov in tier1_covered)
    ]
    b_sorted = sorted(boundary_ys, key=lambda b: b[0])
    b_y0s = [b[0] for b in b_sorted]
    max_b_h = max((b[1] - b[0] for b in b_sorted), default=0.0)
    p_sorted = sorted(prose_rows, key=lambda p: p[1])
    p_y0s = [p[1] for p in p_sorted]
    max_p_h = max((p[3] - p[1] for p in p_sorted), default=0.0)

    def _can_merge_slot(a: pymupdf.Rect, b: pymupdf.Rect) -> bool:
        uy0, uy1 = min(a.y0, b.y0), max(a.y1, b.y1)
        ux0, ux1 = min(a.x0, b.x0), max(a.x1, b.x1)
        v_gap = max(a.y0, b.y0) - min(a.y1, b.y1)
        if v_gap > 44.0:
            return False
        if v_gap > 0.0 and b_sorted:
            low_y, high_y = min(a.y1, b.y1), max(a.y0, b.y0)
            b_lo = bisect.bisect_left(b_y0s, low_y - max_b_h - 1.0)
            b_hi = bisect.bisect_right(b_y0s, high_y + 1.0)
            if any(by1 > low_y - 1.0 and by0 < high_y + 1.0 for by0, by1 in b_sorted[b_lo:b_hi]):
                return False
        if p_sorted:
            p_lo = bisect.bisect_left(p_y0s, uy0 - max_p_h + 4.0)
            p_hi = bisect.bisect_right(p_y0s, uy1 - 4.0)
            if any(
                p[3] > uy0 + 4.0 and p[1] < uy1 - 4.0 and p[2] > ux0 + 2.0 and p[0] < ux1 - 2.0
                for p in p_sorted[p_lo:p_hi]
            ):
                return False
        return True

    merged_t2 = sorted(tier2_clusters, key=lambda r: (r.y0, r.x0))
    changed = True
    while changed and len(merged_t2) > 1:
        changed = False
        next_t2: list[pymupdf.Rect] = []
        used = [False] * len(merged_t2)
        for i in range(len(merged_t2)):
            if used[i]:
                continue
            cur = pymupdf.Rect(merged_t2[i])
            used[i] = True
            for j in range(i + 1, len(merged_t2)):
                if used[j]:
                    continue
                nxt = merged_t2[j]
                if nxt.y0 - cur.y1 > 44.0:
                    break
                if _can_merge_slot(cur, nxt):
                    cur = pymupdf.Rect(
                        min(cur.x0, nxt.x0),
                        min(cur.y0, nxt.y0),
                        max(cur.x1, nxt.x1),
                        max(cur.y1, nxt.y1),
                    )
                    used[j] = True
                    changed = True
            next_t2.append(cur)
        merged_t2 = sorted(next_t2, key=lambda r: (r.y0, r.x0)) if changed else next_t2

    span_mono_boxes: list[tuple[float, float, float, float, int, bool]] | None = None

    def _ensure_span_mono_boxes() -> list[tuple[float, float, float, float, int, bool]]:
        nonlocal span_mono_boxes
        if span_mono_boxes is None:
            span_mono_boxes = []
            for blk in raw_dict.get("blocks", ()):
                if blk.get("type") != 0:
                    continue
                for ln in blk.get("lines", ()):
                    for sp in ln.get("spans", ()):
                        txt = (sp.get("text") or "").strip()
                        sb = sp.get("bbox")
                        if not txt or not sb:
                            continue
                        span_mono_boxes.append((
                            float(sb[0]),
                            float(sb[1]),
                            float(sb[2]),
                            float(sb[3]),
                            len(txt),
                            is_mono_font(str(sp.get("font") or ""), int(sp.get("flags") or 0)),
                        ))
        return span_mono_boxes

    def _rect_is_monospace_box(r: pymupdf.Rect) -> bool:
        total_c = 0
        mono_c = 0
        for sx0, sy0, sx1, sy1, nch, is_m in _ensure_span_mono_boxes():
            if r.x0 <= (sx0 + sx1) * 0.5 <= r.x1 and r.y0 <= (sy0 + sy1) * 0.5 <= r.y1:
                total_c += nch
                if is_m:
                    mono_c += nch
        if total_c == 0 or (mono_c / total_c) < 0.70:
            return False
        if total_c >= 12:
            return True
        if total_c >= 2:
            inner_dr = [
                dr
                for dr in non_rule_drawings
                if not (r & dr).is_empty and (r & dr).get_area() / max(1.0, dr.get_area()) > 0.5
            ]
            has_outer_shell = any(dr.width >= r.width * 0.85 and dr.height >= r.height * 0.75 for dr in inner_dr)
            if inner_dr and (
                all(dr.width >= r.width * 0.85 or (dr.width <= 14.0 and dr.height >= r.height * 0.65) for dr in inner_dr)
                or (has_outer_shell and len(inner_dr) <= 4 and r.width >= pw * 0.35 and r.height <= 54.0)
            ):
                return True
        return False

    def _is_callout_card_rect(r: pymupdf.Rect, near_caption: bool) -> bool:
        if near_caption or r.width < pw * 0.42 or r.height < 28.0:
            return False
        inner = [
            row
            for row in page_rows
            if r.x0 - 4.0 <= (row[0] + row[2]) * 0.5 <= r.x1 + 4.0
            and r.y0 - 4.0 <= (row[1] + row[3]) * 0.5 <= r.y1 + 4.0
        ]
        if len(inner) < 2:
            return False
        first_txt = inner[0][4].strip()
        prose_chars = sum(len(row[4].strip()) for row in inner)
        if CALLOUT_BOX_TITLE_RE.match(first_txt) and len(first_txt) <= 45 and prose_chars >= 18:
            return True
        if prose_chars >= 60 and sum(1 for row in inner if len(row[4].strip()) >= 32) >= 2:
            return True
        return False

    # Detect genuine tables once via pure geometric line detection (use_layout=False avoids 300ms ONNX CPU inference!).
    extracted_tables: list[ExtractedTable] = []
    if body_drawings:
        table_paths = [
            d
            for d in body_drawings
            if (dr := d.get("rect")) is not None
            and not (dr.width > pw * 0.90 and dr.height > ph * 0.85)
            and len(d.get("items") or ()) <= 300
        ]
        wide_bars = sum(
            1
            for d in table_paths
            if (dr := d.get("rect")) is not None and dr.width >= pw * 0.22 and 4.0 <= dr.height <= 44.0
        )
        grid_paths = any(
            (dr := d.get("rect")) is not None
            and dr.width >= pw * 0.25
            and dr.height >= 24.0
            and len(d.get("items") or ()) >= 4
            for d in table_paths
        )
        cell_rects = sum(
            1
            for d in table_paths
            if (dr := d.get("rect")) is not None and dr.width >= 24.0 and dr.height >= 10.0
        )
        h_seg_lines = sum(
            1
            for d in table_paths
            if (dr := d.get("rect")) is not None and dr.width >= 24.0 and dr.height <= 3.0
        )
        v_seg_lines = sum(
            1
            for d in table_paths
            if (dr := d.get("rect")) is not None and dr.height >= 12.0 and dr.width <= 3.0
        )
        total_items = sum(len(d.get("items") or ()) for d in table_paths)
        if table_paths and total_items <= 600 and (
            len(body_h_rule_rects) >= 2
            or wide_bars >= 2
            or grid_paths
            or cell_rects >= 4
            or (cell_rects >= 2 and v_seg_lines >= 1)
            or (h_seg_lines >= 3 and v_seg_lines >= 2)
        ):
            def _extract_genuine_rows(tbl: object) -> list[list[str | None]] | None:
                if tbl.row_count < 2 or tbl.col_count < 2:  # type: ignore[attr-defined]
                    return None
                rows = tbl.extract() or ()  # type: ignore[attr-defined]
                if not rows:
                    return None
                good_rows = 0
                for row in rows:
                    raw_cells = [c.strip() for c in row if c and c.strip()]
                    if len(raw_cells) < 2:
                        continue
                    # Drop overlapping callout-badge artifacts where a "cell" merely repeats a line inside another cell.
                    line_sets = [{ln.strip() for ln in c.splitlines() if ln.strip()} for c in raw_cells]
                    distinct = [
                        c
                        for ci, c in enumerate(raw_cells)
                        if not any(ci != cj and c != raw_cells[cj] and c in line_sets[cj] for cj in range(len(raw_cells)))
                    ]
                    if len(distinct) >= 2:
                        good_rows += 1
                if good_rows >= 2 and (good_rows / len(rows)) >= 0.45:
                    return rows
                return None

            def _format_table_markdown(
                tbl: object,
                raw_rows: list[list[str | None]],
                raw_bbox: pymupdf.Rect,
                snapped_rect: pymupdf.Rect,
            ) -> str:
                """Format a clean PyMuPDF Table directly into a GitHub-Flavored Markdown pipe table (zero LLM)."""
                def _clean_cell(val: str | None) -> str:
                    if not val:
                        return ""
                    lines = [ln.strip() for ln in val.splitlines() if ln.strip()]
                    if not lines:
                        return ""
                    merged = lines[0]
                    for nxt in lines[1:]:
                        merged = join_prose_lines(merged, nxt)
                    return _escape_md_angles(norm_ws(merged).replace("|", "\\|"))

                # Split unruled multi-row blocks (e.g. a 2-row table where Row 1 holds N parallel lines per column).
                expanded_rows: list[list[str | None]] = []
                for row in raw_rows:
                    cell_lines = [[ln.strip() for ln in (c or "").splitlines() if ln.strip()] for c in row]
                    non_empty_counts = [len(lines) for lines in cell_lines if lines]
                    if len(non_empty_counts) >= 2 and non_empty_counts[0] >= 3 and len(set(non_empty_counts)) == 1:
                        for sub_i in range(non_empty_counts[0]):
                            expanded_rows.append([lines[sub_i] if lines else "" for lines in cell_lines])
                    elif any(cnt >= 6 for cnt in non_empty_counts):
                        # Unruled multi-row block with mismatched wrapping across columns -> fall back to Vision.
                        return ""
                    else:
                        expanded_rows.append(list(row))

                grid: list[list[str]] = [[_clean_cell(c) for c in row] for row in expanded_rows]
                # If snapped_rect expanded upward to include a dark header bar above raw_bbox, recover header cells from spans.
                if snapped_rect.y0 < raw_bbox.y0 - 6.0 and grid:
                    col_bounds: list[tuple[float, float]] = []
                    tbl_rows = getattr(tbl, "rows", None) or ()
                    if tbl_rows:
                        for cell_box in getattr(tbl_rows[0], "cells", ()) or ():
                            if cell_box is not None:
                                col_bounds.append((float(cell_box[0]), float(cell_box[2])))
                            else:
                                col_bounds.append((snapped_rect.x0, snapped_rect.x1))
                    if len(col_bounds) == len(grid[0]):
                        hdr_cells = [""] * len(col_bounds)
                        hdr_spans = [
                            s
                            for s in spans
                            if snapped_rect.x0 - 2.0 <= (s[0] + s[2]) * 0.5 <= snapped_rect.x1 + 2.0
                            and snapped_rect.y0 - 2.0 <= (s[1] + s[3]) * 0.5 <= raw_bbox.y0 + 2.0
                            and s[4].strip()
                        ]
                        hdr_spans.sort(key=lambda s: (round(s[1], 1), s[0]))
                        for s in hdr_spans:
                            scx = (s[0] + s[2]) * 0.5
                            best_ci = min(
                                range(len(col_bounds)),
                                key=lambda ci: 0.0
                                if col_bounds[ci][0] - 4.0 <= scx <= col_bounds[ci][1] + 4.0
                                else min(abs(scx - col_bounds[ci][0]), abs(scx - col_bounds[ci][1])),
                            )
                            tok = _escape_md_angles(norm_ws(s[4]).replace("|", "\\|"))
                            if tok:
                                hdr_cells[best_ci] = f"{hdr_cells[best_ci]} {tok}".strip() if hdr_cells[best_ci] else tok
                        if sum(1 for c in hdr_cells if c) >= 2:
                            grid.insert(0, hdr_cells)

                # Prune completely empty rows and completely empty columns
                grid = [r for r in grid if any(r)]
                if len(grid) < 2:
                    return ""
                n_cols = max(len(r) for r in grid)
                grid = [r + [""] * (n_cols - len(r)) for r in grid]
                keep_cols = [ci for ci in range(n_cols) if any(r[ci] for r in grid)]
                if len(keep_cols) < 2:
                    return ""
                grid = [[r[ci] for ci in keep_cols] for r in grid]

                # Collapse phantom whitespace-split columns (empty header + sparse body spillover into col ci from ci-1).
                body_rows = grid[1:]
                ci = 1
                while ci < len(grid[0]) and len(grid[0]) > 2:
                    if not grid[0][ci]:
                        non_empty_body = [ri for ri, r in enumerate(body_rows) if r[ci]]
                        if non_empty_body and len(non_empty_body) <= max(1, len(body_rows) // 2) and all(
                            body_rows[ri][ci - 1] for ri in non_empty_body
                        ):
                            for r in grid:
                                if r[ci]:
                                    r[ci - 1] = f"{r[ci - 1]} {r[ci]}".strip() if r[ci - 1] else r[ci]
                                del r[ci]
                            continue
                    ci += 1

                # Fall back to Vision if cells contain math symbols or replacement glyphs
                joined_all = " ".join(c for r in grid for c in r if c)
                if "\ufffd" in joined_all or _MATH_CHAR_RE.search(joined_all):
                    return ""

                md_lines = [
                    "| " + " | ".join(grid[0]) + " |",
                    "| " + " | ".join("---" for _ in grid[0]) + " |",
                ]
                for row in grid[1:]:
                    md_lines.append("| " + " | ".join(row) + " |")
                return "\n".join(md_lines)

            try:
                tables = page.find_tables(paths=table_paths, use_layout=False)
                found_tables: list[tuple[object, list[list[str | None]]]] = []
                for t in tables.tables if tables and tables.tables else ():
                    rows_ok = _extract_genuine_rows(t)
                    if rows_ok is not None:
                        found_tables.append((t, rows_ok))
                if not found_tables and len(body_h_rule_rects) >= 2:
                    # Booktabs / O'Reilly tables use thin horizontal rules + aligned columns without vertical dividers.
                    rule_paths = [
                        d
                        for d in table_paths
                        if (dr := d.get("rect")) is not None and dr.width >= pw * 0.22 and dr.height <= 26.0
                    ]
                    h_tables = (
                        page.find_tables(
                            paths=rule_paths,
                            vertical_strategy="text",
                            horizontal_strategy="lines",
                            use_layout=False,
                        )
                        if rule_paths
                        else None
                    )
                    if h_tables and h_tables.tables:
                        for t in h_tables.tables:
                            rows_ok = _extract_genuine_rows(t)
                            if rows_ok is None:
                                continue
                            # Reject horizontal-rule 'tables' whose text-inferred columns slice through continuous prose/code spans
                            # (e.g. No Starch Press terminal listings framed by top & bottom horizontal rules).
                            tbl_rows = getattr(t, "rows", None) or ()
                            cells0 = [c for c in (getattr(tbl_rows[0], "cells", ()) or ()) if c is not None] if tbl_rows else []
                            col_cuts = sorted(float(c[2]) for c in cells0[:-1])
                            tb_rect = pymupdf.Rect(t.bbox)  # type: ignore[attr-defined]
                            inner_spans = [
                                s
                                for s in spans
                                if s[4].strip()
                                and tb_rect.x0 - 2.0 <= (s[0] + s[2]) * 0.5 <= tb_rect.x1 + 2.0
                                and tb_rect.y0 - 2.0 <= (s[1] + s[3]) * 0.5 <= tb_rect.y1 + 2.0
                            ]
                            if not col_cuts or not inner_spans:
                                continue
                            def _slices_non_ws(sp_t: tuple, vx: float) -> bool:
                                sx0, _sy0, sx1, _sy1, stxt = sp_t[0], sp_t[1], sp_t[2], sp_t[3], sp_t[4]
                                if not (sx0 < vx - 2.0 and sx1 > vx + 2.0) or not stxt:
                                    return False
                                rel = (vx - sx0) / max(1e-3, sx1 - sx0)
                                ci = max(0, min(len(stxt) - 1, int(rel * len(stxt))))
                                # In fixed-width tables, a single span may contain multiple columns separated by spaces;
                                # only count a cut as straddling when it lands on non-whitespace characters.
                                lo_i = max(0, ci - 1)
                                hi_i = min(len(stxt), ci + 2)
                                return not any(ch.isspace() for ch in stxt[lo_i:hi_i])

                            straddling = sum(
                                1 for s in inner_spans if any(_slices_non_ws(s, vx) for vx in col_cuts)
                            )
                            if (straddling / len(inner_spans)) >= 0.25:
                                continue
                            found_tables.append((t, rows_ok))
                for t, rows_ok in found_tables:
                    tr = pymupdf.Rect(t.bbox) & page.rect  # type: ignore[attr-defined]
                    if not tr.is_empty and tr.width >= pw * 0.25 and tr.height >= 24.0:
                        # Reject diagrams explicitly captioned as "Figure ..." that contain arrows/curves or sparse grids
                        # (while preserving dense, arrow-free data tables captioned as "Figure X.Y").
                        has_fig_caption = any(
                            (tr.y1 - 8.0 <= fy0 <= tr.y1 + 56.0 or tr.y0 - 44.0 <= fy1 <= tr.y0 + 8.0)
                            and fx1 >= tr.x0 - 30.0
                            and fx0 <= tr.x1 + 30.0
                            for _ri, fx0, fy0, fx1, fy1 in fig_captions
                        )
                        if has_fig_caption:
                            has_diagram_stroke = any(
                                it[0] == "c"
                                or (
                                    it[0] == "l"
                                    and abs(it[1].x - it[2].x) > 3.0
                                    and abs(it[1].y - it[2].y) > 3.0
                                )
                                for d in body_drawings
                                if (dr := d.get("rect")) is not None
                                and tr.x0 - 6.0 <= dr.x0
                                and dr.x1 <= tr.x1 + 6.0
                                and tr.y0 - 6.0 <= dr.y0
                                and dr.y1 <= tr.y1 + 6.0
                                for it in (d.get("items") or ())
                            )
                            total_cells = sum(len(r) for r in rows_ok)
                            filled_cells = sum(1 for r in rows_ok for c in r if c and c.strip())
                            is_sparse_grid = total_cells > 0 and (filled_cells / total_cells) < 0.55
                            if has_diagram_stroke or is_sparse_grid:
                                continue
                        # Snap table rect to enclose its dark header fill bar & full-width row rules.
                        tx0, ty0, tx1, ty1 = tr.x0, tr.y0, tr.x1, tr.y1
                        for d in body_drawings:
                            dr = d.get("rect")
                            if dr is None or dr.height > max(36.0, tr.height * 0.45):
                                continue
                            if dr.y1 >= tr.y0 - 12.0 and dr.y0 <= tr.y1 + 8.0 and dr.x1 >= tr.x0 - 16.0 and dr.x0 <= tr.x1 + 16.0:
                                tx0 = min(tx0, dr.x0)
                                ty0 = min(ty0, dr.y0)
                                tx1 = max(tx1, dr.x1)
                                ty1 = max(ty1, dr.y1)
                        snapped = pymupdf.Rect(tx0, ty0, tx1, ty1) & page.rect
                        direct_md = _format_table_markdown(t, rows_ok, tr, snapped)
                        extracted_tables.append(ExtractedTable(rect=snapped, markdown=direct_md))
            except Exception:
                pass

    table_rects = [t.rect for t in extracted_tables]

    for rect in merged_t2:
        if rect.width < 48 or rect.height < 14 or rect.get_area() < 1800:
            continue
        inner_drs = [dr for dr in non_rule_drawings if _rect_overlap_ratio(rect, dr, denom="b") > 0.5]
        sub_count = len(inner_drs)
        if inner_drs and all(dr.width <= 10.0 and dr.height <= 10.0 for dr in inner_drs):
            continue
        is_short_strip = rect.width >= 96 and rect.height >= 14 and rect.get_area() >= 1800 and sub_count >= 2
        if not is_short_strip and (rect.height < 36 or rect.get_area() < 3600):
            continue
        if (rect.get_area() / page_area) > 0.72 and _clip_text_len(spans, rect) > 120:
            continue
        if any(_rect_overlap_ratio(rect, tr, denom="a") > 0.45 for tr in table_rects):
            continue
        overlapping_rasters = [
            (rr, mid)
            for rr, mid in raster_entries
            if _rect_overlap_ratio(rect, rr, denom="min") > 0.40
        ]
        if overlapping_rasters and sum(rr.get_area() for rr, _m in overlapping_rasters) >= rect.get_area() * 0.65:
            continue
        near_caption = any((rect.y0 - 40.0) <= cy <= (rect.y1 + 54.0) for cy in fig_caption_ys)
        if not overlapping_rasters and not near_caption:
            if sub_count < 2:
                inner_non_rule = [
                    d
                    for d in body_drawings
                    if (dr := d.get("rect")) is not None
                    and not (dr.width >= pw * 0.45 and dr.height <= 3.0)
                    and _rect_overlap_ratio(rect, dr, denom="b") > 0.5
                ]
                # Single fill-only vector glyph outline at the very top of a page above all body text
                # (e.g. cursive "Glossary" / "Index" opener heading under a rule) is decorative typography, not a figure.
                first_body_y0 = min((r[1] for r in page_rows if r[1] >= ph * 0.08), default=ph)
                if (
                    len(inner_non_rule) == 1
                    and inner_non_rule[0].get("fill") is not None
                    and inner_non_rule[0].get("color") is None
                    and rect.y1 <= min(ph * 0.28, first_body_y0 + 2.0)
                    and inner_non_rule[0]["rect"].height <= 64.0
                ):
                    continue
                sub_items = sum(
                    len(d.get("items") or ())
                    for d in body_drawings
                    if (dr := d.get("rect")) is not None and _rect_overlap_ratio(rect, dr, denom="b") > 0.5
                )
                if sub_items < 4:
                    continue
            if _rect_is_monospace_box(rect) or _is_callout_card_rect(rect, near_caption):
                continue
            prose_inside = sum(
                1
                for px0, py0, px1, py1 in prose_rows
                if rect.x0 - 4.0 <= (px0 + px1) * 0.5 <= rect.x1 + 4.0
                and rect.y0 - 4.0 <= (py0 + py1) * 0.5 <= rect.y1 + 4.0
            )
            if prose_inside >= 2:
                continue
            if sub_count < 3 and _clip_text_len(spans, rect) >= 24:
                continue
        above_y1 = max((by1 for _by0, by1 in boundary_ys if by1 <= rect.y0 + 4.0), default=page.rect.y0 + 4.0)
        below_y0 = min((by0 for by0, _by1 in boundary_ys if by0 >= rect.y1 - 4.0), default=page.rect.y1 - 4.0)
        below_is_fig_cap = any(abs(cy - below_y0) <= 6.0 for cy in fig_caption_ys)
        b_top = min(rect.y0, max(above_y1 + 2.0, rect.y0 - 24.0))
        b_bot = max(rect.y1, (below_y0 - 2.0) if below_is_fig_cap else min(below_y0 - 2.0, rect.y1 + 24.0))
        band_rect = _side_prose_band(b_top, b_bot, rect)
        if band_rect.is_empty or band_rect.width < 36 or band_rect.height < 16:
            band_rect = (rect + (-8, -8, 8, 8)) & page.rect
        vec_candidates.append((band_rect, [sub_mid for _r, sub_mid in overlapping_rasters]))

    vec_candidates.sort(key=lambda c: c[0].y0)
    unified_vecs: list[tuple[pymupdf.Rect, list[str]]] = []
    for b_rect, sub_mids in vec_candidates:
        if unified_vecs and not (unified_vecs[-1][0] & b_rect).is_empty:
            u_rect, u_mids = unified_vecs[-1]
            unified_vecs[-1] = (u_rect | b_rect, u_mids + sub_mids)
        else:
            unified_vecs.append((b_rect, list(sub_mids)))

    for band_rect, sub_mids in unified_vecs:
        frac_box: list[tuple[float, float, float, float]] = []
        try:
            raw_pix = page.get_pixmap(dpi=150, clip=band_rect, alpha=False)
            png_bytes = trim_pixmap_margins(raw_pix, pad=12, min_ink_pixels=24, out_frac_box=frac_box)
            if not png_bytes:
                continue
        except Exception:
            continue
        superseded_ids.update(sub_mids)
        if frac_box:
            fx0, fy0, fx1, fy1 = frac_box[0]
            ink_rect = pymupdf.Rect(
                band_rect.x0 + fx0 * band_rect.width,
                band_rect.y0 + fy0 * band_rect.height,
                band_rect.x0 + fx1 * band_rect.width,
                band_rect.y0 + fy1 * band_rect.height,
            )
        else:
            ink_rect = band_rect
        _store_image("vec", png_bytes, ink_rect, band_rect)

    if extracted_tables:
        for placeholder_id, img_rect, _cl in pending_rasters:
            if placeholder_id in superseded_ids:
                continue
            for tbl in extracted_tables:
                if _rect_overlap_ratio(img_rect, tbl.rect, denom="min") > 0.40:
                    superseded_ids.add(placeholder_id)
                    break
        for y0, x0, y1, x1, mid, _band_r in positioned:
            f_rect = pymupdf.Rect(x0, y0, x1, y1)
            for tbl in extracted_tables:
                if _rect_overlap_ratio(f_rect, tbl.rect, denom="min") > 0.40:
                    superseded_ids.add(mid)
                    break

    # Render only non-superseded raster figures (avoids get_pixmap/PNG work discarded by vector composites/tables).
    seen_raster_hashes: set[str] = set()
    for placeholder_id, img_rect, cl in pending_rasters:
        if placeholder_id in superseded_ids:
            continue
        try:
            nat_dpi = max(
                cl["max_w"] / max(1.0, img_rect.width),
                cl["max_h"] / max(1.0, img_rect.height),
            ) * 72.0
            target_dpi = min(192, max(144, round(nat_dpi)))
            rpix = page.get_pixmap(dpi=target_dpi, clip=img_rect, alpha=False)
            allow_quiet_pad = (img_rect.get_area() / page_area) <= 0.65
            png_bytes = trim_pixmap_margins(
                rpix,
                pad=(12 if allow_quiet_pad else 0),
                min_ink_pixels=12,
                ensure_white_quiet_zone=allow_quiet_pad,
            )
        except Exception:
            png_bytes = None
        if not png_bytes:
            continue
        r_hash = hashlib.sha1(png_bytes).hexdigest()[:8]
        if r_hash in seen_raster_hashes:
            continue
        seen_raster_hashes.add(r_hash)
        _store_image("img", png_bytes, img_rect, img_rect)

    if superseded_ids:
        positioned = [p for p in positioned if p[4] not in superseded_ids]
    positioned.sort(key=lambda t: (round(t[0] / 12.0), t[1]))
    purge_page_media(book, page_idx, keep_ids={p[4] for p in positioned})

    figures = [
        ExtractedFigure(media_id=mid, ink_rect=pymupdf.Rect(x0, y0, x1, y1), band_rect=band_r)
        for y0, x0, y1, x1, mid, band_r in positioned
    ]

    # Strip learned & rule-separated running headers/footers from Vision clip_rect.
    learned_band = profile.margin_band_for(page_idx)
    clip_spans = spans or []
    clip_extra = raster_rects + drawing_rects
    margin_lines: list[str] = []
    min_clip_y0 = 0.0
    max_clip_y1 = ph
    if page_rows:
        shaded_box_candidates: list[pymupdf.Rect] = []
        for d in body_drawings:
            dr = d.get("rect")
            fill = d.get("fill")
            if (
                dr is not None
                and dr.width >= 90.0
                and dr.height >= 36.0
                and not (dr.width >= pw * 0.88 and dr.height >= ph * 0.88)
                and fill is not None
                and not all(float(c) >= 0.985 for c in fill)
            ):
                shaded_box_candidates.append(dr)
        if raw_images:
            for rr, _xr, iw, ih in iter_page_image_rects(page, raw_images=raw_images, min_px=1):
                if (
                    (iw <= 16 or ih <= 16)
                    and rr.width >= 90.0
                    and rr.height >= 36.0
                    and not (rr.width >= pw * 0.88 and rr.height >= ph * 0.88)
                ):
                    shaded_box_candidates.append(rr)
        shaded_box_rects = [
            br
            for br in shaded_box_candidates
            if sum(
                1
                for r in page_rows
                if br.x0 - 2.0 <= (r[0] + r[2]) * 0.5 <= br.x1 + 2.0
                and br.y0 - 2.0 <= (r[1] + r[3]) * 0.5 <= br.y1 + 2.0
            )
            >= 2
        ]
        pr_sizes = sorted(r[5] for r in page_rows if r[5] > 0)
        est_body_sz = pr_sizes[len(pr_sizes) // 2] if pr_sizes else profile.body_size
        pr_bounds = [(r[1], r[3], r[4].strip(), r[5]) for r in page_rows]
        m_top_rule, m_bot_rule = detect_pdf_margin_rules(drawings, pr_bounds, pw, ph, est_body_sz)
        margin_y_ranges: list[tuple[float, float]] = []
        for r_i, _r in enumerate(page_rows):
            ry0, ry1, r_txt, r_sz = pr_bounds[r_i]
            rcx = (_r[0] + _r[2]) * 0.5
            y_mid = (ry0 + ry1) * 0.5
            if shaded_box_rects and any(
                br.x0 - 2.0 <= rcx <= br.x1 + 2.0 and br.y0 - 2.0 <= y_mid <= br.y1 + 2.0
                for br in shaded_box_rects
            ):
                continue
            gap_b = (
                (page_rows[r_i + 1][1] - ry1)
                if y_mid < ph * 0.5 and r_i + 1 < len(page_rows)
                else ((ry0 - page_rows[r_i - 1][3]) if y_mid >= ph * 0.5 and r_i > 0 else 0.0)
            )
            if is_running_margin_row(
                r_txt,
                ry0,
                ry1,
                ph,
                is_first=(r_i == 0),
                is_last=(r_i == len(page_rows) - 1),
                gap_to_body=gap_b,
                max_sz=r_sz,
                body_sz=est_body_sz,
                all_italic=False,
                top_rule_y=m_top_rule,
                bot_rule_y=m_bot_rule,
                learned_band=learned_band,
            ):
                margin_y_ranges.append((ry0 - 2.0, ry1 + 2.0))
                margin_lines.append(r_txt)
                if y_mid < ph * 0.5:
                    min_clip_y0 = max(min_clip_y0, ry1 + 2.0)
                else:
                    max_clip_y1 = min(max_clip_y1, ry0 - 2.0)
        top_cut_y = max(
            (m_top_rule + 3.0) if m_top_rule is not None else 0.0,
            learned_band.top_cutoff_frac * ph if learned_band.top_cutoff_frac > 0.0 else 0.0,
        )
        bot_cut_y = min(
            (m_bot_rule - 3.0) if m_bot_rule is not None else ph,
            learned_band.bottom_cutoff_frac * ph if learned_band.bottom_cutoff_frac < 1.0 else ph,
        )
        if margin_y_ranges or top_cut_y > 0.0 or bot_cut_y < ph:
            filtered_spans = [
                sp
                for sp in clip_spans
                if not any(my0 <= ((sp[1] + sp[3]) * 0.5) <= my1 for my0, my1 in margin_y_ranges)
                and (top_cut_y <= 0.0 or sp[3] > top_cut_y)
                and (bot_cut_y >= ph or sp[1] < bot_cut_y)
            ]
            if filtered_spans:
                clip_spans = filtered_spans
                clip_extra = [
                    r
                    for r in clip_extra
                    if (top_cut_y <= 0.0 or r.y1 > top_cut_y + 1.0)
                    and (bot_cut_y >= ph or r.y0 < bot_cut_y - 1.0)
                    and not (r.width >= pw * 0.45 and r.height <= 3.0 and (r.y1 < ph * 0.16 or r.y0 > ph * 0.78))
                ]
                if top_cut_y > 0.0:
                    min_clip_y0 = max(min_clip_y0, top_cut_y)
                if bot_cut_y < ph:
                    max_clip_y1 = min(max_clip_y1, bot_cut_y)

    clip_rect = compute_content_clip_rect(page, clip_spans, extra_rects=clip_extra)
    if min_clip_y0 > 0.0 or max_clip_y1 < ph:
        clamped_y0 = max(clip_rect.y0, min_clip_y0)
        clamped_y1 = min(clip_rect.y1, max_clip_y1)
        if clamped_y1 - clamped_y0 >= 40.0:
            clip_rect = pymupdf.Rect(clip_rect.x0, clamped_y0, clip_rect.x1, clamped_y1) & page.rect
    hints: list[str] = []
    safe_ch = max(1.0, clip_rect.height)
    for idx, fig in enumerate(figures, start=1):
        p0 = max(0, min(100, round((fig.ink_rect.y0 - clip_rect.y0) / safe_ch * 100)))
        p1 = max(p0, min(100, round((fig.ink_rect.y1 - clip_rect.y0) / safe_ch * 100)))
        mid_pct = (p0 + p1) / 2
        band = "top" if mid_pct < 33 else ("bottom" if mid_pct > 66 else "middle")
        hints.append(f"Image {idx}: {band} ({p0}%–{p1}% down)")

    only_margin_text = bool(page_rows) and len(margin_lines) >= len(page_rows)
    has_body_text = bool(page_text_len) and not only_margin_text
    has_content = bool(figures or has_body_text or extracted_tables or non_rule_drawings or raster_rects)
    return (
        figures,
        hints,
        has_content,
        clip_rect,
        drawings,
        page_rows,
        extracted_tables,
        detected_admonitions,
        all_icon_rects,
        margin_lines,
        uncaptured_fig_gap,
    )


def _extract_page_regions(
    page: pymupdf.Page,
    page_idx: int,
    profile: BookProfile,
    drawings: list[dict],
    raw_dict: dict,
    figures: list[ExtractedFigure],
    tables: list[ExtractedTable],
    admonitions: list[tuple[pymupdf.Rect, str]],
    all_icon_rects: list[pymupdf.Rect],
    *,
    spans: list[PageSpan] = (),  # type: ignore[assignment]
    painted_img_rects: list[pymupdf.Rect] | None = None,
    out_callout: list[bool] | None = None,
    out_reason: list[str] | None = None,
) -> list[PageRegion] | None:
    """Build ordered typed PageRegions deterministically (supporting figures, callouts, code, and direct/fallback tables).

    Returns None when the page genuinely requires full-page Vision (scanned, math-heavy, multi-column, shaded
    custom callouts, side-by-side figure grids, or unaccounted complex graphics).
    """
    def _fallback(reason: str) -> None:
        if out_reason is not None and not out_reason:
            out_reason.append(reason)
        return None

    pw, ph = page.rect.width, page.rect.height
    if pw <= 0 or ph <= 0:
        return _fallback("empty-rect")
    table_rects = [t.rect for t in tables]
    if len(table_rects) > 3 or any(tr.height > ph * 0.72 for tr in table_rects):
        return _fallback("large-or-many-tables")
    # Side-by-side multi-figure grids route to Vision so left/right captions pair cleanly.
    for i in range(len(figures)):
        for j in range(i + 1, len(figures)):
            a, b = figures[i].ink_rect, figures[j].ink_rect
            ov_y = min(a.y1, b.y1) - max(a.y0, b.y0)
            if ov_y > min(a.height, b.height) * 0.45:
                return _fallback("side-by-side-figures")

    exclusion_rects = [f.band_rect for f in figures] + list(table_rects)

    raw_lines: list[tuple[float, float, float, float, list[tuple[str, float, bool, bool, bool, float, float]]]] = []
    size_weights: dict[float, int] = {}
    total_chars = 0
    total_spans = 0
    math_chars = 0
    strict_math_font_spans = 0
    soft_math_all_spans = 0
    soft_math_font_spans = 0
    garbled_chars = 0

    for blk in raw_dict.get("blocks", ()):
        if blk.get("type") != 0:
            continue
        for ln in blk.get("lines", ()):
            sp_list: list[tuple[str, float, bool, bool, bool, float, float]] = []
            lx0, ly0, lx1, ly1 = 1e9, 1e9, -1e9, -1e9
            unmapped_dingbat_spans = 0
            mapped_dingbat_indices: set[int] = set()
            for sp_i, sp in enumerate(ln.get("spans", ())):
                txt = sp.get("text") or ""
                if not txt:
                    continue
                font = str(sp.get("font") or "")
                txt, is_dingbat, dingbat_ok = _remap_dingbat_span(font, txt)
                if is_dingbat:
                    if dingbat_ok:
                        mapped_dingbat_indices.add(sp_i)
                    else:
                        unmapped_dingbat_spans += 1
                flags = int(sp.get("flags") or 0)
                sz = float(sp.get("size") or 10.0)
                sb = sp.get("bbox")
                sx0, sy0, sx1, sy1 = (float(sb[0]), float(sb[1]), float(sb[2]), float(sb[3])) if sb else (0.0, 0.0, 0.0, 0.0)
                is_mono = is_mono_font(font, flags)
                is_bold = False if is_dingbat else is_bold_font(font, flags)
                is_italic = False if is_dingbat else is_italic_font(font, flags)
                sp_list.append((txt, sz, is_mono, is_bold, is_italic, sx0, sx1))
                lx0, ly0, lx1, ly1 = min(lx0, sx0), min(ly0, sy0), max(lx1, sx1), max(ly1, sy1)
            plain = "".join(s[0] for s in sp_list).strip()
            if not plain:
                continue
            cx, cy = (lx0 + lx1) * 0.5, (ly0 + ly1) * 0.5
            # Skip diagram labels inside extracted figure bands and cell text inside delegated table rects.
            if any(er.x0 - 2.0 <= cx <= er.x1 + 2.0 and er.y0 - 2.0 <= cy <= er.y1 + 2.0 for er in exclusion_rects):
                continue
            # Side-by-side wrapped prose next to a figure routes to Vision (side captions stay in Direct Text).
            if not CAPTION_PREFIX_RE.match(plain) and any(
                fig.ink_rect.y0 + 4.0 <= cy <= fig.ink_rect.y1 - 4.0
                and (lx1 <= fig.ink_rect.x0 + 4.0 or lx0 >= fig.ink_rect.x1 - 4.0)
                and len(plain) >= 24
                for fig in figures
            ):
                return _fallback("prose-beside-figure")
            # Count quality/math signals ONLY on non-figure, non-table body text.
            for txt, sz, is_mono, _b, _it, _sx0, _sx1 in sp_list:
                s_strip = txt.strip()
                if not s_strip:
                    continue
                total_chars += len(s_strip)
                garbled_chars += len(UNMAPPED_GLYPH_RE.findall(s_strip))
                math_chars += len(_MATH_CHAR_RE.findall(s_strip))
                if not is_mono:
                    rz = round(sz * 2) / 2
                    size_weights[rz] = size_weights.get(rz, 0) + len(s_strip)
            strict_math_font_spans += unmapped_dingbat_spans
            for sp_i, sp in enumerate(ln.get("spans", ())):
                st = str(sp.get("text") or "").strip()
                if not st:
                    continue
                total_spans += 1
                if sp_i in mapped_dingbat_indices:
                    continue
                if len(st) >= 2 and any(ch.isalpha() for ch in st):
                    fl = str(sp.get("font") or "").lower()
                    if any(k in fl for k in _STRICT_MATH_FONT_KEYWORDS):
                        strict_math_font_spans += 1
                    elif any(k in fl for k in _SOFT_MATH_FONT_KEYWORDS):
                        soft_math_all_spans += 1
                        if len(st.split()) <= 2 or _MATH_OP_RE.search(st):
                            soft_math_font_spans += 1
            raw_lines.append((lx0, ly0, lx1, ly1, sp_list))

    if not raw_lines and not figures and not table_rects:
        return _fallback("no-lines")
    if total_chars > 0 and (garbled_chars > 2 or (garbled_chars / max(1, total_chars)) > 0.015):
        return _fallback(f"garbled({garbled_chars}/{total_chars})")
    # Soft math font names (e.g. MathPazo, STIXTwoText) are often used as body prose fonts in LaTeX books:
    # only treat them as equations when they are a minority of spans or paired with actual math symbols.
    is_body_math_font = math_chars == 0 and soft_math_all_spans >= 8 and (soft_math_all_spans / max(1, total_spans)) >= 0.35
    math_font_spans = strict_math_font_spans + (0 if is_body_math_font else soft_math_font_spans)
    if math_chars >= 4 or math_font_spans >= 1:
        return _fallback(f"math(chars={math_chars},fonts={math_font_spans})")
    if not raw_lines and not table_rects:
        return _fallback("figures-only")

    # Inspect drawings OUTSIDE extracted figures, delegated tables, margin icons, and outer margin rules.
    learned_band = profile.margin_band_for(page_idx)
    top_cut_y = learned_band.top_cutoff_frac * ph if learned_band.top_cutoff_frac > 0.0 else ph * 0.10
    bot_cut_y = learned_band.bottom_cutoff_frac * ph if learned_band.bottom_cutoff_frac < 1.0 else ph * 0.90

    def _inside_accounted(dr: pymupdf.Rect) -> bool:
        for er in exclusion_rects:
            if dr.x0 >= er.x0 - 6.0 and dr.x1 <= er.x1 + 6.0 and dr.y0 >= er.y0 - 6.0 and dr.y1 <= er.y1 + 6.0:
                return True
        for ir in all_icon_rects:
            if dr.x0 >= ir.x0 - 6.0 and dr.x1 <= ir.x1 + 6.0 and dr.y0 >= ir.y0 - 6.0 and dr.y1 <= ir.y1 + 6.0:
                return True
        return False

    body_h_rules = 0
    callout_rects: list[pymupdf.Rect] = []
    left_bar_rects: list[pymupdf.Rect] = []
    tiny_inline_rules: list[pymupdf.Rect] = []
    for d in drawings:
        cr = d.get("rect")
        if cr is None or not is_visible_drawing(d, pw, ph) or _inside_accounted(cr):
            continue
        if cr.y1 <= top_cut_y + 4.0 or cr.y0 >= bot_cut_y - 4.0:
            continue
        fill = d.get("fill")
        has_shaded_fill = fill is not None and not all(float(c) >= 0.985 for c in fill)
        stroke = d.get("color")
        has_stroke = stroke is not None and not all(float(c) >= 0.985 for c in stroke)
        if cr.width >= pw * 0.30 and cr.height <= 3.0:
            body_h_rules += 1
        elif 2.5 <= cr.width <= 9.5 and cr.height <= 1.8 and (has_shaded_fill or has_stroke):
            tiny_inline_rules.append(cr)
        elif 1.5 <= cr.width <= 14.0 and cr.height >= 28.0 and (has_shaded_fill or has_stroke):
            left_bar_rects.append(cr)
        elif cr.width >= 90 and cr.height >= 12 and not (cr.width >= pw * 0.88 and cr.height >= ph * 0.88):
            if has_shaded_fill or (has_stroke and cr.width >= 120 and cr.height >= 40):
                callout_rects.append(cr)
    if body_h_rules >= 4:
        return _fallback(f"body-h-rules({body_h_rules})")
    if len(tiny_inline_rules) >= 2:
        inline_hits = 0
        for cr in tiny_inline_rules:
            for x0, y0, x1, y1, _sp in raw_lines:
                if (x0 - 2.0) <= cr.x0 <= (x1 + 2.0) and y0 <= cr.y1 <= (y1 + 3.0):
                    inline_hits += 1
                    break
            if inline_hits >= 2:
                return _fallback("tiny-inline-rules")
    # Merge overlapping shaded callout rects and expand upward to enclose any protruding top badge (e.g. Packt Note/Tip).
    merged_callouts: list[pymupdf.Rect] = []
    for cr in sorted(callout_rects, key=lambda r: (r.y0, r.x0)):
        merged_hit = False
        for ci, ex in enumerate(merged_callouts):
            if not (ex & cr).is_empty:
                merged_callouts[ci] = ex | cr
                merged_hit = True
                break
        if not merged_hit:
            merged_callouts.append(pymupdf.Rect(cr))

    vis_body_draws = [
        dr
        for d in drawings
        if (dr := d.get("rect")) is not None
        and is_visible_drawing(d, pw, ph)
        and not _inside_accounted(dr)
        and dr.y1 > top_cut_y + 4.0
        and dr.y0 < bot_cut_y - 4.0
    ]
    direct_shaded_callouts: list[tuple[pymupdf.Rect, str]] = []
    callout_top_guard = max(top_cut_y + 6.0, ph * 0.065)
    callout_bot_guard = min(bot_cut_y - 6.0, ph * 0.935)
    for base_cr in merged_callouts:
        prose_in_box = sum(
            len(txt.strip())
            for x0, y0, x1, y1, sp_list in raw_lines
            if (y0 + y1) * 0.5 > callout_top_guard
            and (y0 + y1) * 0.5 < callout_bot_guard
            and base_cr.x0 <= (x0 + x1) * 0.5 <= base_cr.x1
            and base_cr.y0 <= (y0 + y1) * 0.5 <= base_cr.y1
            for txt, _sz, is_mono, *_r in sp_list
            if not is_mono
        )
        if prose_in_box < 8:
            continue
        cr = pymupdf.Rect(base_cr)
        for dr in vis_body_draws:
            if (
                dr.width <= 140.0
                and dr.height <= 28.0
                and dr.x0 >= base_cr.x0 - 4.0
                and dr.x1 <= base_cr.x1 + 4.0
                and (base_cr.y0 - 16.0) <= dr.y0 <= (base_cr.y0 + 10.0)
                and dr.y1 >= base_cr.y0 - 2.0
            ):
                cr = cr | dr
        # Verify the box has only simple card chrome (box fill/outline, left accent bar, optional top badge — no embedded icons).
        has_extra_draw = any(
            not (cr & dr).is_empty
            and not (dr.width >= base_cr.width * 0.85 and dr.height >= base_cr.height * 0.85)
            and not (dr.width <= 14.0 and dr.height >= base_cr.height * 0.65)
            and not (dr.width <= 140.0 and dr.height <= 28.0 and dr.y0 <= base_cr.y0 + 10.0 and dr.y1 >= base_cr.y0 - 2.0)
            for dr in vis_body_draws
        )
        box_raw = sorted(
            (
                ln
                for ln in raw_lines
                if cr.x0 - 2.0 <= (ln[0] + ln[2]) * 0.5 <= cr.x1 + 2.0
                and cr.y0 - 2.0 <= (ln[1] + ln[3]) * 0.5 <= cr.y1 + 2.0
            ),
            key=lambda ln: (ln[1], ln[0]),
        )
        first_box_txt = "".join(s[0] for s in box_raw[0][4]).strip() if box_raw else ""
        norm_first = first_box_txt.rstrip(":!").lower()
        is_known_label = norm_first in ADMONITION_BADGE_LABELS
        if (
            not has_extra_draw
            and len(box_raw) >= 2
            and is_known_label
            and not any(
                all(s[2] or not s[0].strip() for s in ln[4]) and len("".join(s[0] for s in ln[4]).strip()) >= 6
                for ln in box_raw[1:]
            )
        ):
            direct_shaded_callouts.append((cr, norm_first.title()))
            continue
        if out_callout is not None:
            out_callout.append(True)
        return _fallback(f"shaded-callout-box({first_box_txt[:24]!r})")

    def _in_direct_callout(r: pymupdf.Rect) -> bool:
        return any(not (r & cr).is_empty for cr, _lbl in direct_shaded_callouts)

    for cr in left_bar_rects:
        if _in_direct_callout(cr):
            continue
        prose_beside = sum(
            len(txt.strip())
            for x0, y0, _x1, y1, sp_list in raw_lines
            if (cr.y0 - 6.0) <= (y0 + y1) * 0.5 <= (cr.y1 + 6.0) and (cr.x1 - 2.0) <= x0 <= (cr.x1 + 42.0)
            for txt, _sz, is_mono, *_r in sp_list
            if not is_mono
        )
        if prose_beside >= 20:
            if out_callout is not None:
                out_callout.append(True)
            return _fallback("left-bar-callout")

    body_size = max(size_weights.items(), key=lambda kv: kv[1])[0] if size_weights else profile.body_size

    # Group lines sharing the same visual baseline; reject multi-column prose layouts.
    raw_lines.sort(key=lambda ln: ((ln[1] + ln[3]) * 0.5, ln[0]))
    row_groups: list[list[tuple[float, float, float, float, list[tuple[str, float, bool, bool, bool, float, float]]]]] = []
    grp_ysum = 0.0
    grp_cnt = 0
    for ln in raw_lines:
        ym = (ln[1] + ln[3]) * 0.5
        if row_groups:
            prev_ym = grp_ysum / grp_cnt
            if abs(ym - prev_ym) <= max(3.0, min(6.5, body_size * 0.45)):
                row_groups[-1].append(ln)
                grp_ysum += ym
                grp_cnt += 1
                continue
        row_groups.append([ln])
        grp_ysum = ym
        grp_cnt = 1

    # Detect contiguous borderless 2-column key-value blocks (e.g. copyright/credits tables like
    # "Editorial Director    Don Fowley") — whether PyMuPDF emitted the two columns as separate lines
    # or as two spans inside one line separated by a wide horizontal gap.
    def _split_row_kv_pair(
        grp: list[tuple[float, float, float, float, list[tuple[str, float, bool, bool, bool, float, float]]]]
    ) -> tuple[float, str, float, str] | None:
        all_sp = sorted((sp for ln in grp for sp in ln[4] if sp[0].strip()), key=lambda s: s[5])
        if len(all_sp) < 2:
            return None
        gap_thresh_kv = max(10.0, body_size * 1.2)
        cols: list[list[tuple[str, float, bool, bool, bool, float, float]]] = [[all_sp[0]]]
        for sp in all_sp[1:]:
            prev_x1 = max(s[6] for s in cols[-1])
            if sp[5] - prev_x1 > gap_thresh_kv:
                cols.append([sp])
            else:
                cols[-1].append(sp)
        if len(cols) != 2:
            return None
        a_sp, b_sp = cols[0], cols[1]
        if all(s[2] for s in a_sp):
            return None
        a_txt = " ".join(s[0].strip() for s in a_sp).strip()
        b_txt = " ".join(s[0].strip() for s in b_sp).strip()
        if not (2 <= len(a_txt) <= 44 and 2 <= len(b_txt) <= 48):
            return None
        if a_txt.endswith(".") and len(a_txt.split()) >= 5:
            return None
        return (a_sp[0][5], a_txt, b_sp[0][5], b_txt)

    # Detect annotated code listings (e.g. Manning books with vector pointer arrows from side-margin prose into code).
    if vis_body_draws:
        for grp in row_groups:
            all_sp = sorted((sp for ln in grp for sp in ln[4] if sp[0].strip()), key=lambda s: s[5])
            if len(all_sp) < 2:
                continue
            gap_t = max(20.0, body_size * 2.0)
            split_i = next((i for i in range(1, len(all_sp)) if all_sp[i][5] - all_sp[i - 1][6] >= gap_t), None)
            if split_i is None:
                continue
            left_sp, right_sp = all_sp[:split_i], all_sp[split_i:]
            if not all(s[2] for s in left_sp) or not any(not s[2] for s in right_sp):
                continue
            gap_x0 = max(s[6] for s in left_sp)
            gap_x1 = min(s[5] for s in right_sp)
            row_y0 = min(ln[1] for ln in grp)
            row_y1 = max(ln[3] for ln in grp)
            if any(
                dr.x1 >= gap_x0 - 4.0
                and dr.x0 <= gap_x1 + 4.0
                and (dr.x0 + dr.x1) * 0.5 >= gap_x0 - 4.0
                and (dr.x0 + dr.x1) * 0.5 <= gap_x1 + 4.0
                and dr.y1 >= row_y0 - 4.0
                and dr.y0 <= row_y1 + 4.0
                for dr in vis_body_draws
            ):
                return _fallback("annotated-code-callout")

    kv_group_pairs: dict[int, tuple[str, str]] = {}
    kv_candidates: list[tuple[int, float, float, str, str]] = []
    for gi, grp in enumerate(row_groups):
        grp.sort(key=lambda ln: ln[0])
        pair = _split_row_kv_pair(grp)
        if pair is not None:
            ax, a_txt, bx, b_txt = pair
            kv_candidates.append((gi, ax, bx, a_txt, b_txt))
    run_start = 0
    while run_start < len(kv_candidates):
        run_end = run_start + 1
        base_ax, base_bx = kv_candidates[run_start][1], kv_candidates[run_start][2]
        while (
            run_end < len(kv_candidates)
            and kv_candidates[run_end][0] == kv_candidates[run_end - 1][0] + 1
            and abs(kv_candidates[run_end][1] - base_ax) <= 12.0
            and abs(kv_candidates[run_end][2] - base_bx) <= 12.0
        ):
            run_end += 1
        if run_end - run_start >= 3:
            for k in range(run_start, run_end):
                ci, _ax, _bx, a_txt, b_txt = kv_candidates[k]
                kv_group_pairs[ci] = (a_txt, b_txt)
        run_start = run_end

    multi_col_rows = 0
    merged_all: list[tuple[float, float, float, float, list[tuple[str, float, bool, bool, bool, float, float]]]] = []
    kv_row_texts: dict[tuple[float, float], str] = {}
    for gi, grp in enumerate(row_groups):
        grp.sort(key=lambda ln: ln[0])
        if gi in kv_group_pairs:
            a_txt, b_txt = kv_group_pairs[gi]
            all_spans = [sp for ln in grp for sp in ln[4]]
            px0 = min(ln[0] for ln in grp)
            py0 = min(ln[1] for ln in grp)
            px1 = max(ln[2] for ln in grp)
            py1 = max(ln[3] for ln in grp)
            kv_row_texts[(round(py0, 1), round(py1, 1))] = f"- **{a_txt.rstrip(':')}:** {b_txt}"
            merged_all.append((px0, py0, px1, py1, all_spans))
            continue
        if len(grp) >= 2:
            for a, b in zip(grp, grp[1:]):
                a_txt = "".join(s[0] for s in a[4]).strip()
                b_txt = "".join(s[0] for s in b[4]).strip()
                a_mono = all(s[2] or not s[0].strip() for s in a[4])
                b_mono = all(s[2] or not s[0].strip() for s in b[4])
                if not (a_mono and b_mono) and (b[0] - a[2]) > max(26.0, body_size * 2.5) and len(a_txt) >= 12 and len(b_txt) >= 12:
                    multi_col_rows += 1
                    break
            if multi_col_rows >= 5:
                return _fallback(f"multi-col({multi_col_rows})")
        join_spans = list(grp[0][4])
        px0, py0, px1, py1 = grp[0][0], grp[0][1], grp[0][2], grp[0][3]
        for ln in grp[1:]:
            min_sz = min(join_spans[-1][1], ln[4][0][1])
            gap = ln[0] - px1
            if gap > min_sz * 0.18 and not join_spans[-1][0][-1:].isspace() and not ln[4][0][0][:1].isspace():
                join_spans.append((" ", min_sz, False, False, False, px1, ln[0]))
            join_spans.extend(ln[4])
            px0, py0, px1, py1 = min(px0, ln[0]), min(py0, ln[1]), max(px1, ln[2]), max(py1, ln[3])
        merged_all.append((px0, py0, px1, py1, join_spans))

    # Strip running headers/footers via BookProfile learned margin bands + rule/pipe/page-num detection.
    merged_bounds = [
        (r[1], r[3], "".join(s[0] for s in r[4]).strip(), max((s[1] for s in r[4]), default=body_size))
        for r in merged_all
    ]
    top_rule_y, bot_rule_y = detect_pdf_margin_rules(drawings, merged_bounds, pw, ph, body_size)
    merged: list[tuple[float, float, float, float, list[tuple[str, float, bool, bool, bool, float, float]]]] = []
    callout_box_rects = [
        cr
        for cr in ([c for c, _lbl in direct_shaded_callouts] + merged_callouts)
        if cr.height >= 36.0
        and sum(
            1
            for r in merged_all
            if cr.x0 - 2.0 <= (r[0] + r[2]) * 0.5 <= cr.x1 + 2.0
            and cr.y0 - 2.0 <= (r[1] + r[3]) * 0.5 <= cr.y1 + 2.0
        )
        >= 2
    ]
    for row_i, row in enumerate(merged_all):
        _rx0, ry0, _rx1, ry1, r_spans = row
        r_plain = merged_bounds[row_i][2]
        if not r_plain:
            continue
        r_max_sz = merged_bounds[row_i][3]
        r_all_italic = all(s[4] or not s[0].strip() for s in r_spans)
        rcx = (_rx0 + _rx1) * 0.5
        y_mid = (ry0 + ry1) * 0.5
        if callout_box_rects and any(
            cr.x0 - 2.0 <= rcx <= cr.x1 + 2.0 and cr.y0 - 2.0 <= y_mid <= cr.y1 + 2.0
            for cr in callout_box_rects
        ):
            merged.append(row)
            continue
        gap_to_body = (
            (merged_all[row_i + 1][1] - ry1)
            if y_mid < ph * 0.5 and row_i + 1 < len(merged_all)
            else ((ry0 - merged_all[row_i - 1][3]) if y_mid >= ph * 0.5 and row_i > 0 else 0.0)
        )
        if is_running_margin_row(
            r_plain,
            ry0,
            ry1,
            ph,
            is_first=(row_i == 0),
            is_last=(row_i == len(merged_all) - 1),
            gap_to_body=gap_to_body,
            max_sz=r_max_sz,
            body_sz=body_size,
            all_italic=r_all_italic,
            top_rule_y=top_rule_y,
            bot_rule_y=bot_rule_y,
            learned_band=learned_band,
        ):
            continue
        merged.append(row)

    # Merge oversized single-letter drop caps (e.g. 36pt "W" beside "elcome to...") into the opening word.
    if merged:
        folded_merged = []
        mi = 0
        while mi < len(merged):
            lx0, ly0, lx1, ly1, sp_l = merged[mi]
            non_ws = [(si, s) for si, s in enumerate(sp_l) if s[0].strip()]
            # Same-row drop cap: [("W", 34pt), ("elcome to...", 10pt), ...]
            if len(non_ws) >= 2:
                i0, s0 = non_ws[0]
                i1, s1 = non_ws[1]
                t0 = s0[0].strip()
                t1 = s1[0].lstrip()
                if (
                    len(t0) == 1
                    and t0.isalpha()
                    and t0.isupper()
                    and s0[1] >= body_size * 1.45
                    and t1
                    and t1[0].islower()
                ):
                    merged_s = (t0 + t1,) + s1[1:]
                    new_sp = sp_l[:i0] + [merged_s] + sp_l[i1 + 1 :]
                    folded_merged.append((lx0, ly0, lx1, ly1, new_sp))
                    mi += 1
                    continue
            # Separate-row drop cap: "W" on row mi, "elcome to..." on row mi+1
            l_txt = "".join(s[0] for s in sp_l).strip()
            l_sz = max((s[1] for s in sp_l if s[0].strip()), default=0.0)
            if (
                len(l_txt) == 1
                and l_txt.isalpha()
                and l_txt.isupper()
                and l_sz >= body_size * 1.45
                and mi + 1 < len(merged)
            ):
                nx0, ny0, nx1, ny1, nsp = merged[mi + 1]
                n_txt = "".join(s[0] for s in nsp).lstrip()
                if (
                    n_txt
                    and n_txt[0].islower()
                    and ny0 <= ly1 + 6.0
                    and ny1 >= ly0 - 6.0
                    and -max(16.0, l_sz * 0.45) <= (nx0 - lx1) <= body_size * 2.0
                ):
                    first_i, first_s = next((si, s) for si, s in enumerate(nsp) if s[0].strip())
                    merged_first = (l_txt + first_s[0].lstrip(),) + first_s[1:]
                    folded_merged.append((lx0, ny0, nx1, ny1, nsp[:first_i] + [merged_first] + nsp[first_i + 1 :]))
                    mi += 2
                    continue
            folded_merged.append(merged[mi])
            mi += 1
        merged = folded_merged

    def _is_code_line(
        sp_list: list[tuple[str, float, bool, bool, bool, float, float]],
        *,
        continuing: bool = False,
    ) -> bool:
        plain_s = "".join(s[0] for s in sp_list).strip()
        if not plain_s:
            return False
        if CODE_RULE_LINE_RE.match(plain_s) or plain_s.startswith((">>> ", "... ", "#include ", "#define ", "/* ", "// ")):
            return True
        mono_c = sum(sum(1 for ch in s[0] if ch.isascii() and not ch.isspace()) for s in sp_list if s[2])
        all_c = sum(sum(1 for ch in s[0] if ch.isascii() and not ch.isspace()) for s in sp_list)
        if all_c == 0:
            return False
        ratio = mono_c / all_c
        if ratio >= 0.80:
            if not continuing:
                non_ws_spans = [s for s in sp_list if s[0].strip()]
                if non_ws_spans and not non_ws_spans[0][2] and any(ch.isalpha() for ch in non_ws_spans[0][0]):
                    return False
            return True
        if continuing:
            if plain_s.startswith(("# ", "#!", "//", "/*")) and len(plain_s) <= 100:
                return True
            if ratio >= 0.40 and (
                (plain_s.endswith((";", "{", "}", ")")) and "(" in plain_s)
                or YAML_KV_RE.match(plain_s) is not None
                or plain_s.startswith(("- ", "$ "))
                or ("<" in plain_s and ">" in plain_s)
            ):
                return True
        return False

    def _format_prose_line(sp_list: list[tuple[str, float, bool, bool, bool, float, float]]) -> str:
        raw_joined = "".join(s[0] for s in sp_list).rstrip()
        ends_soft_hyphen = raw_joined.endswith("\u00ad")
        runs: list[tuple[bool, bool, bool, bool, str]] = []
        prev_sx1: float | None = None
        has_prior_text = False
        for txt, sz, is_mono, is_bold, is_italic, sx0, sx1 in sp_list:
            clean_txt = txt.replace("\u00ad", "")
            s_clean = clean_txt.strip()
            is_sup = (
                not is_mono
                and has_prior_text
                and bool(s_clean)
                and sz <= body_size * 0.86
                and bool(_SUP_FOOTNOTE_RE.match(s_clean))
                and any(ch.isdigit() or ch in "†‡*" for ch in s_clean)
            )
            if not is_sup and not is_mono and runs and runs[-1][3] and sz <= body_size * 0.86 and _SUP_FOOTNOTE_RE.match(clean_txt):
                is_sup = True
            if (
                prev_sx1 is not None
                and (sx0 - prev_sx1) > max(1.8, sz * 0.18)
                and runs
                and not runs[-1][4][-1:].isspace()
                and not clean_txt[:1].isspace()
                and not (is_sup and not runs[-1][3])
            ):
                if is_sup and runs[-1][3]:
                    runs[-1] = (*runs[-1][:4], runs[-1][4] + " ")
                else:
                    runs.append((False, False, False, False, " "))
            style = (
                is_mono,
                False if (is_mono or is_sup) else is_bold,
                False if (is_mono or is_sup) else is_italic,
                is_sup,
            )
            if runs and runs[-1][:4] == style:
                runs[-1] = (*style, runs[-1][4] + clean_txt)
            else:
                runs.append((*style, clean_txt))
            if s_clean:
                has_prior_text = True
            prev_sx1 = sx1
        parts: list[str] = []
        prev_was_fn_ref = False
        for is_mono, is_bold, is_italic, is_sup, text in runs:
            core = text.strip()
            lead_sp = " " if text and text[0].isspace() else ""
            trail_sp = " " if text and text[-1].isspace() else ""
            if not core:
                parts.append(" " if text else "")
                continue
            if is_sup:
                prev_joined = "".join(parts).rstrip()
                prev_clean = prev_joined.rstrip("*_`")
                prev_ch = prev_clean[-1:] if prev_clean else ""
                prev_tok = prev_clean.split()[-1].strip("*_`\"'“”‘’") if prev_clean else ""
                is_fn_ref = prev_was_fn_ref or (
                    bool(prev_ch)
                    and (
                        prev_ch in ".!?,;:”\"’'—–"
                        or (
                            len(prev_tok) >= 3
                            and prev_tok.isalpha()
                            and prev_tok.lower() not in _MATH_FUNC_NAMES
                        )
                    )
                )
                sup_tag = f'<sup class="fn-ref">{core}</sup>' if is_fn_ref else f"<sup>{core}</sup>"
                parts.append(f"{sup_tag}{trail_sp}")
                prev_was_fn_ref = is_fn_ref
                continue
            prev_was_fn_ref = False
            if is_mono:
                core = f"`` {core} ``" if "`" in core else f"`{core}`"
            else:
                core = _escape_md_angles(core)
                if (is_bold or is_italic) and any(ch.isalnum() for ch in core):
                    if is_bold and is_italic:
                        core = f"***{core}***"
                    elif is_bold:
                        core = f"**{core}**"
                    else:
                        core = f"*{core}*"
            parts.append(f"{lead_sp}{core}{trail_sp}")
        out_line = "".join(parts).strip()
        return f"{out_line}\u00ad" if (ends_soft_hyphen and out_line) else out_line

    line_is_code = [_is_code_line(ln[4]) for ln in merged]
    all_prose_boxes = [(ln[0], ln[1], ln[2], ln[3]) for ln, is_c in zip(merged, line_is_code) if not is_c]

    # Separate any text spans sitting inside already-detected margin badges/icons (or thick-stroke dark pills)
    # BEFORE computing left margin / prose alignment so badge labels like TIP/WARNING/NOTE never merge into prose.
    admonitions = list(admonitions)
    all_icon_rects = list(all_icon_rects)
    if drawings and merged:
        for d in drawings:
            dr = effective_dark_pill_rect(d, page.rect)
            if (
                dr is None
                or not (16.0 <= dr.width <= 76.0 and 7.5 <= dr.height <= 26.0)
                or _inside_accounted(dr)
                or any(not (dr & ir).is_empty for ir in all_icon_rects)
            ):
                continue
            explicit_lbl = extract_badge_label_from_spans(spans, dr)
            # Check if this pill is registered in BookProfile.icons (honors Warning/Tip/Ignore overrides!).
            matched_entry, _chint = profile.match_icon(page, dr, 0)
            if matched_entry is not None and (not explicit_lbl or matched_entry.source == "user" or matched_entry.role == "Ignore"):
                all_icon_rects.append(dr)
                if matched_entry.role != "Ignore":
                    admonitions.append((dr, matched_entry.role))
                continue
            # Otherwise verify it sits in the left margin beside an adjacent body line.
            non_badge_x0s = sorted(
                sp[5]
                for ln, is_c in zip(merged, line_is_code)
                if not is_c
                for sp in ln[4]
                if sp[0].strip() and sp[5] >= dr.x1 - 4.0 and (ln[2] - sp[5]) >= 60.0
            )
            est_left_x = non_badge_x0s[len(non_badge_x0s) // 2] if non_badge_x0s else profile.body_x0_for(page_idx)
            if est_left_x <= 0.0 or not ((est_left_x - 96.0) <= dr.x0 and dr.x1 <= (est_left_x - 2.0)):
                continue
            adj_line = next(
                (
                    ln
                    for ln, is_c in zip(merged, line_is_code)
                    if not is_c
                    and (dr.y0 - 8.0) <= ln[1] <= (dr.y1 + 8.0)
                    and any((dr.x1 - 4.0) <= sp[5] <= (dr.x1 + 52.0) and sp[0].strip() for sp in ln[4])
                ),
                None,
            )
            if adj_line is None:
                continue
            right_spans = [sp for sp in adj_line[4] if sp[5] >= dr.x1 - 4.0 and sp[0].strip()]
            has_badge_text = any(
                dr.x0 <= (s[0] + s[2]) * 0.5 <= dr.x1 and dr.y0 <= (s[1] + s[3]) * 0.5 <= dr.y1 and s[4].strip()
                for s in spans
            )
            if explicit_lbl:
                badge_lbl = explicit_lbl
            elif not has_badge_text and right_spans and all(s[4] for s in right_spans):
                badge_lbl = "Note"
            else:
                continue
            admonitions.append((dr, badge_lbl))
            all_icon_rects.append(dr)

    # Strip any label spans (e.g. white "NOTE"/"TIP"/"WARNING") whose center falls inside a detected badge rect.
    if all_icon_rects and merged:
        new_merged = []
        for lx0, ly0, lx1, ly1, sp_l in merged:
            kept_sp = [
                sp
                for sp in sp_l
                if not any(
                    br.x0 - 2.0 <= (sp[5] + sp[6]) * 0.5 <= br.x1 + 2.0
                    and br.y0 - 3.0 <= (ly0 + ly1) * 0.5 <= br.y1 + 3.0
                    for br in all_icon_rects
                )
            ]
            if kept_sp:
                nx0 = min(s[5] for s in kept_sp)
                nx1 = max(s[6] for s in kept_sp)
                new_merged.append((nx0, ly0, nx1, ly1, kept_sp))
        if len(new_merged) != len(merged) or any(len(a[4]) != len(b[4]) for a, b in zip(new_merged, merged)):
            merged = new_merged
            line_is_code = [_is_code_line(ln[4]) for ln in merged]
            all_prose_boxes = [(ln[0], ln[1], ln[2], ln[3]) for ln, is_c in zip(merged, line_is_code) if not is_c]

    def _beside_icon(lx0: float, ly0: float, ly1: float) -> bool:
        return bool(all_icon_rects) and any(is_right_of_icon(ir, lx0, ly0, ly1) for ir in all_icon_rects)

    def _in_shaded_callout_box(bx0: float, by0: float, bx1: float, by1: float) -> bool:
        cx, cy = (bx0 + bx1) * 0.5, (by0 + by1) * 0.5
        return any(cr.x0 - 2.0 <= cx <= cr.x1 + 2.0 and cr.y0 - 2.0 <= cy <= cr.y1 + 2.0 for cr, _lbl in direct_shaded_callouts)

    probe_boxes = [b for b in all_prose_boxes if not _beside_icon(b[0], b[1], b[3]) and not _in_shaded_callout_box(*b)]
    # Skip expensive 72-DPI page rasterization unless an unaccounted raster image or left-margin drawing
    # actually overlaps or sits immediately left of a prose probe box.
    has_left_margin_draws = False
    has_prose_bg_img = False
    has_left_margin_img = False
    if probe_boxes and drawings:
        left_vis_rects = [
            dr
            for d in drawings
            if (dr := d.get("rect")) is not None
            and is_visible_drawing(d, pw, ph)
            and not _inside_accounted(dr)
            and dr.width <= 46.0
            and dr.height <= 28.0
        ]
        if left_vis_rects:
            has_left_margin_draws = any(
                (bx0 - 44.0) <= dr.x1 and dr.x0 <= (bx0 - 2.0) and dr.y1 >= by0 and dr.y0 <= by1
                for bx0, by0, bx1, by1 in probe_boxes
                if (bx1 - bx0) >= 60.0
                for dr in left_vis_rects
            )
    if probe_boxes:
        eff_img_rects = (
            [rr for rr, _xr, _iw, _ih in iter_page_image_rects(page, min_px=1)]
            if painted_img_rects is None
            else painted_img_rects
        )
        unaccounted_img_rects = [ir for ir in eff_img_rects if not _inside_accounted(ir)] if eff_img_rects else []
        if unaccounted_img_rects:
            has_prose_bg_img = any(
                ir.x0 <= bx1 + 2.0 and ir.x1 >= bx0 - 2.0 and ir.y0 <= by1 + 2.0 and ir.y1 >= by0 - 2.0
                for bx0, by0, bx1, by1 in probe_boxes
                for ir in unaccounted_img_rects
            )
            has_left_margin_img = any(
                (bx0 - 44.0) <= ir.x1 and ir.x0 <= (bx0 - 2.0) and ir.y1 >= by0 and ir.y0 <= by1
                for bx0, by0, bx1, by1 in probe_boxes
                if (bx1 - bx0) >= 60.0
                for ir in unaccounted_img_rects
            )
    if probe_boxes and (has_prose_bg_img or has_left_margin_img or has_left_margin_draws):
        shaded, unextracted_ink = inspect_prose_page_pixels(
            page,
            probe_boxes,
            check_left_ink=(has_left_margin_draws or has_left_margin_img),
        )
    else:
        shaded, unextracted_ink = False, False
    if out_callout is not None:
        out_callout.append(shaded)
    if shaded or unextracted_ink:
        return _fallback(f"pixels(shaded={shaded},ink={unextracted_ink})")

    non_admon_boxes = probe_boxes or all_prose_boxes
    prose_x0s = sorted(b[0] for b in non_admon_boxes)
    prose_x1s = sorted(b[2] for b in all_prose_boxes)
    body_left_x = prose_x0s[max(0, int(len(prose_x0s) * 0.15))] if prose_x0s else profile.body_x0_for(page_idx)
    body_right_x = prose_x1s[min(len(prose_x1s) - 1, int(len(prose_x1s) * 0.90))] if prose_x1s else (pw - 72.0)
    body_col_w = max(120.0, body_right_x - body_left_x)
    line_gaps = sorted(
        merged[k][1] - merged[k - 1][3]
        for k in range(1, len(merged))
        if 0.0 <= (merged[k][1] - merged[k - 1][3]) <= body_size * 0.85
    )
    median_gap = line_gaps[len(line_gaps) // 2] if line_gaps else (body_size * 0.25)

    slot_rects = [f.ink_rect for f in figures] + list(table_rects)

    def _has_intervening_slot(y_top: float, y_bot: float, x0: float | None = None, x1: float | None = None) -> bool:
        return any(
            sr.y1 > y_top + 2.0
            and sr.y0 < y_bot - 2.0
            and (x0 is None or x1 is None or (sr.x1 > x0 + 2.0 and sr.x0 < x1 - 2.0))
            for sr in slot_rects
        )

    # Collect tiny vector bullet dots (e.g. Chrome/HTML-to-PDF lists where bullets are drawn as 3-9pt circles/squares).
    vec_bullet_rects = [
        dr
        for d in drawings
        if (dr := d.get("rect")) is not None
        and is_visible_drawing(d, pw, ph)
        and (dr.width >= 1.5 or dr.height >= 1.5)
        and dr.width <= 9.0
        and dr.height <= 9.0
    ]
    vec_bullets_sorted = sorted(
        (((br.y0 + br.y1) * 0.5, br) for br in vec_bullet_rects),
        key=lambda item: item[0],
    )
    vec_bullet_cys = [item[0] for item in vec_bullets_sorted]
    vec_bullet_min_x0: float | None = None

    def _has_vec_bullet(lx0: float, ly0: float, ly1: float) -> bool:
        if not vec_bullets_sorted:
            return False
        lo = bisect.bisect_left(vec_bullet_cys, ly0 - 4.0)
        hi = bisect.bisect_right(vec_bullet_cys, ly1 + 4.0)
        return any((br.x1 - 2.0) <= lx0 <= (br.x1 + 30.0) for _cy, br in vec_bullets_sorted[lo:hi])

    def _plain_with_gaps(sp_list: list[tuple[str, float, bool, bool, bool, float, float]]) -> str:
        out: list[str] = []
        prev_x1: float | None = None
        for txt, sz, _m, _b, _it, sx0, sx1 in sp_list:
            if not txt:
                continue
            if (
                prev_x1 is not None
                and (sx0 - prev_x1) > max(1.8, sz * 0.18)
                and out
                and not out[-1][-1:].isspace()
                and not txt[:1].isspace()
            ):
                out.append(" ")
            out.append(txt)
            prev_x1 = max(prev_x1, sx1) if prev_x1 is not None else sx1
        return "".join(out).strip()

    footnote_rule_y: float | None = None
    if drawings and merged:
        rule_ys: list[float] = []
        for rx0, ry0, rx1, ry1 in iter_horizontal_rule_rects(drawings, pw, ph, max_height=2.5):
            if (
                pw * 0.06 <= (rx1 - rx0) <= pw * 0.55
                and ph * 0.40 <= ry0 <= ph * 0.95
                and rx0 <= body_left_x + 36.0
            ):
                rule_ys.append(ry0)
        for ry in sorted(rule_ys):
            below = [ln for ln, is_c in zip(merged, line_is_code) if not is_c and ln[1] >= ry - 2.0]
            if not below:
                continue
            first_plain = _plain_with_gaps(below[0][4])
            below_max_sz = max(s[1] for ln in below for s in ln[4] if s[0].strip())
            if _FOOTNOTE_ITEM_RE.match(first_plain) and below_max_sz <= body_size * 0.96:
                footnote_rule_y = ry
                break

    regions: list[PageRegion] = []
    idx = 0
    prev_y1: float | None = None
    prev_x0 = body_left_x
    prev_x1 = body_right_x
    prev_plain = ""
    prev_h = body_size * 1.25
    list_item_x0 = body_left_x
    used_admon_indices: set[int] = set()
    used_shaded_callouts: set[int] = set()
    active_admon_x0: float | None = None
    footnote_hr_emitted = False
    book_langs = tuple(profile.primary_code_langs)

    while idx < len(merged):
        # Clean labeled shaded callout card (e.g. Packt Note/Tip floating-badge card) extracted directly in document order.
        if direct_shaded_callouts:
            lx0_c, ly0_c, lx1_c, ly1_c, _sp_c = merged[idx]
            cx_c, cy_c = (lx0_c + lx1_c) * 0.5, (ly0_c + ly1_c) * 0.5
            matched_sc: tuple[int, pymupdf.Rect, str] | None = None
            for sci, (scr, slbl) in enumerate(direct_shaded_callouts):
                if sci not in used_shaded_callouts and scr.x0 - 2.0 <= cx_c <= scr.x1 + 2.0 and scr.y0 - 2.0 <= cy_c <= scr.y1 + 2.0:
                    matched_sc = (sci, scr, slbl)
                    break
            if matched_sc is not None:
                sci, scr, slbl = matched_sc
                used_shaded_callouts.add(sci)
                j = idx
                while j < len(merged):
                    mx0, my0, mx1, my1, _msp = merged[j]
                    if scr.x0 - 2.0 <= (mx0 + mx1) * 0.5 <= scr.x1 + 2.0 and scr.y0 - 2.0 <= (my0 + my1) * 0.5 <= scr.y1 + 2.0:
                        j += 1
                    else:
                        break
                box_lines = merged[idx:j]
                body_paras: list[str] = []
                prev_by1: float | None = None
                prev_bh = body_size * 1.2
                for bi, (_bx0, by0, _bx1, by1, bsp) in enumerate(box_lines):
                    bplain = "".join(s[0] for s in bsp).strip()
                    if bi == 0 and bplain.rstrip(":!").lower() == slbl.lower():
                        continue
                    bmd = _format_prose_line(bsp)
                    if not bmd:
                        continue
                    if not body_paras or (prev_by1 is not None and (by0 - prev_by1) > max(prev_bh * 0.65, body_size * 0.75)):
                        body_paras.append(bmd)
                    else:
                        body_paras[-1] = join_prose_lines(body_paras[-1], bmd)
                    prev_by1 = by1
                    prev_bh = max(body_size, by1 - by0)
                q_parts = [f"> **{slbl}**"] + [f"> {p_md}" for p_md in body_paras]
                regions.append(
                    PageRegion(kind="callout", y0=box_lines[0][1], y1=box_lines[-1][3], markdown="\n>\n".join(q_parts))
                )
                prev_y1, prev_x0, prev_x1, prev_plain = box_lines[-1][3], box_lines[-1][0], box_lines[-1][2], ""
                prev_h = max(body_size, box_lines[-1][3] - box_lines[-1][1])
                active_admon_x0 = None
                idx = j
                continue

        if line_is_code[idx]:
            code_group = [merged[idx]]
            j = idx + 1
            while j < len(merged) and (line_is_code[j] or _is_code_line(merged[j][4], continuing=True)):
                if merged[j][1] - code_group[-1][3] > body_size * 2.4 or _has_intervening_slot(code_group[-1][3], merged[j][1]):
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
                code_parts: list[str] = []
                prev_sx1: float | None = None
                prev_mono = False
                for txt, _sz, is_mono, _ib, _ii, sx0, sx1 in c_spans:
                    if not txt:
                        continue
                    if prev_sx1 is not None:
                        gap = sx0 - prev_sx1
                        min_gap = max(1.8, char_w * 0.40) if (prev_mono and is_mono) else max(3.5, char_w * 0.70)
                        is_mixed_call_paren = (
                            not (prev_mono and is_mono)
                            and code_parts
                            and (code_parts[-1][-1:].isalnum() or code_parts[-1][-1:] == "_")
                            and txt[:1] == "("
                        )
                        if (
                            gap >= min_gap
                            and not is_mixed_call_paren
                            and code_parts
                            and not code_parts[-1][-1:].isspace()
                            and not txt[:1].isspace()
                        ):
                            code_parts.append(" " * max(1, min(16, round(gap / char_w))))
                    code_parts.append(txt)
                    prev_sx1 = max(prev_sx1, sx1) if prev_sx1 is not None else sx1
                    prev_mono = is_mono
                raw_code_ln = "".join(code_parts).rstrip()
                code_lines.append((" " * indent_spaces) + raw_code_ln.lstrip() if indent_spaces else raw_code_ln)
                prev_cy1 = cy1
            lang = detect_code_language(code_lines, book_langs=book_langs)
            code_body = "\n".join(code_lines)
            fence = "````" if "```" in code_body else "```"
            regions.append(
                PageRegion(kind="code", y0=code_group[0][1], y1=code_group[-1][3], markdown=f"{fence}{lang}\n{code_body}\n{fence}")
            )
            prev_y1, prev_x0, prev_x1, prev_plain = code_group[-1][3], code_group[-1][0], code_group[-1][2], ""
            prev_h = max(body_size, code_group[-1][3] - code_group[-1][1])
            active_admon_x0 = None
            idx = j
            continue

        x0, y0, x1, y1, sp_list = merged[idx]
        line_h = max(body_size, y1 - y0)
        kv_md = kv_row_texts.get((round(y0, 1), round(y1, 1)))
        if kv_md is not None:
            regions.append(PageRegion(kind="list", y0=y0, y1=y1, markdown=kv_md))
            list_item_x0 = x0
            prev_y1, prev_x0, prev_x1, prev_plain, prev_h = y1, x0, x1, kv_md, line_h
            idx += 1
            continue
        plain = "".join(s[0] for s in sp_list).strip()
        all_bold = all(s[3] or not s[0].strip() for s in sp_list)
        intervening = prev_y1 is not None and _has_intervening_slot(prev_y1, y0, min(prev_x0, x0), max(prev_x1, x1))
        v_gap = (y0 - prev_y1) if prev_y1 is not None else 0.0
        if intervening:
            active_admon_x0 = None

        if footnote_rule_y is not None and y0 >= footnote_rule_y - 2.0:
            active_admon_x0 = None
            if not footnote_hr_emitted:
                regions.append(PageRegion(kind="hr", y0=footnote_rule_y, y1=footnote_rule_y + 1.0, markdown="---"))
                footnote_hr_emitted = True
            fn_plain = _plain_with_gaps(sp_list)
            fn_m = _FOOTNOTE_ITEM_RE.match(fn_plain)
            if fn_m:
                fn_num = fn_m.group(1)
                fn_body = _format_prose_line(_strip_span_prefix(sp_list, len(fn_num))) or fn_m.group(2).strip()
                regions.append(PageRegion(kind="footnote", y0=y0, y1=y1, markdown=f"<sup>{fn_num}</sup> {fn_body}"))
            elif regions and regions[-1].kind == "footnote" and not intervening:
                fn_cont = _format_prose_line(sp_list)
                if fn_cont:
                    regions[-1].markdown = join_prose_lines(regions[-1].markdown, fn_cont)
                    regions[-1].y1 = y1
            else:
                fn_md = _format_prose_line(sp_list)
                if fn_md:
                    regions.append(PageRegion(kind="footnote", y0=y0, y1=y1, markdown=fn_md))
            prev_y1, prev_x0, prev_x1, prev_plain, prev_h = y1, x0, x1, plain, line_h
            idx += 1
            continue

        non_ws_total = max(1, sum(len(s[0].strip()) for s in sp_list))

        def _size_ratio(min_sz_thresh: float) -> float:
            return sum(len(s[0].strip()) for s in sp_list if s[1] >= min_sz_thresh) / non_ws_total

        beside_unused_admon = bool(admonitions) and any(
            ai not in used_admon_indices and is_right_of_icon(ar, x0, y0, y0)
            for ai, (ar, _albl) in enumerate(admonitions)
        )
        prev_is_caption = (
            prev_y1 is not None
            and not intervening
            and v_gap <= max(prev_h * 0.85, body_size * 0.95)
            and bool(regions)
            and regions[-1].kind == "prose"
            and bool(CAPTION_PREFIX_RE.match(prev_plain))
            and not bool(FIG_PROSE_REF_RE.match(prev_plain))
            and abs(x0 - prev_x0) <= max(18.0, body_size * 1.8)
            and max(s[1] for s in sp_list) <= body_size * 1.05
        )
        heading_kind: str | None = None
        heading_prefix = ""
        if not beside_unused_admon and not CAPTION_PREFIX_RE.match(plain) and not prev_is_caption:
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
                is_standalone_bold_subheading = (
                    x1 < (body_right_x - max(40.0, body_col_w * 0.22))
                    and (prev_y1 is None or intervening or v_gap > max(prev_h * 0.45, body_size * 0.55))
                )
                next_is_tight_prose = (
                    not is_standalone_bold_subheading
                    and idx + 1 < len(merged)
                    and not line_is_code[idx + 1]
                    and (merged[idx + 1][1] - y1) <= max(line_h * 0.50, body_size * 0.55)
                    and abs(merged[idx + 1][0] - x0) <= body_size * 1.2
                    and not all(s[3] or not s[0].strip() for s in merged[idx + 1][4])
                )
                if not next_is_tight_prose:
                    heading_kind, heading_prefix = "h3", "### "

        if heading_kind is not None:
            active_admon_x0 = None
            toks = plain.split()
            tiny_caps = sum(1 for t in toks if len(t) <= 2 and t.isalpha() and t.upper() == t)
            if len(toks) >= 5 and tiny_caps >= 3 and (tiny_caps / len(toks)) >= 0.40:
                return _fallback("spaced-caps-heading")
            safe_heading = _escape_md_angles(plain)
            if (
                not intervening
                and regions
                and regions[-1].kind == f"heading:{heading_kind}"
                and v_gap <= max(prev_h * 0.85, body_size * 1.0)
            ):
                regions[-1].markdown = join_prose_lines(regions[-1].markdown, safe_heading)
                regions[-1].y1 = y1
            else:
                regions.append(PageRegion(kind=f"heading:{heading_kind}", y0=y0, y1=y1, markdown=f"{heading_prefix}{safe_heading}"))
            prev_y1, prev_x0, prev_x1, prev_plain, prev_h = y1, x0, x1, plain, line_h
            idx += 1
            continue

        gap_thresh = min(max(prev_h * 0.52, body_size * 0.62), max(median_gap * 1.65 + 1.5, body_size * 0.45))
        large_gap = prev_y1 is not None and (v_gap > gap_thresh or intervening)
        prev_ends_sentence = prev_plain.endswith((".", "?", "!", ":", "”", '"'))
        if not prev_ends_sentence and regions:
            prev_md_r = regions[-1].markdown.rstrip()
            if prev_md_r.endswith("</sup>"):
                prev_md_tail = _TRAILING_FN_SUP_RE.sub("", prev_md_r).rstrip()
                prev_ends_sentence = (
                    prev_md_tail != prev_md_r
                    and prev_md_tail.rstrip("*_`").endswith((".", "?", "!", ":", "”", '"'))
                )
        in_mid_sentence = (
            bool(regions)
            and regions[-1].kind in ("prose", "callout")
            and not large_gap
            and not prev_ends_sentence
        )
        bm = _BULLET_PREFIX_RE.match(plain)
        om = None if (bm or in_mid_sentence) else _ORDERED_PREFIX_RE.match(plain)
        has_vec_b = not bm and not om and _has_vec_bullet(x0, y0, y1)
        if bm or om or has_vec_b:
            if bm:
                prefix_len = len(plain) - len(bm.group(2))
                item_md = f"- {_format_prose_line(_strip_span_prefix(sp_list, prefix_len))}"
            elif has_vec_b:
                if vec_bullet_min_x0 is None or x0 < vec_bullet_min_x0:
                    vec_bullet_min_x0 = x0
                nest_lvl = min(3, max(0, round((x0 - vec_bullet_min_x0) / 16.0)))
                item_md = f"{'  ' * nest_lvl}- {_format_prose_line(sp_list)}"
            else:
                assert om is not None
                num = om.group(1) or om.group(2)
                prefix_len = len(plain) - len(om.group(3))
                item_md = f"{num}. {_format_prose_line(_strip_span_prefix(sp_list, prefix_len))}"
            regions.append(PageRegion(kind="list", y0=y0, y1=y1, markdown=item_md))
            list_item_x0 = x0
            prev_y1, prev_x0, prev_x1, prev_plain, prev_h = y1, x0, x1, plain, line_h
            idx += 1
            continue

        line_md = _format_prose_line(sp_list)
        if not line_md:
            idx += 1
            continue

        if (
            not intervening
            and regions
            and regions[-1].kind == "list"
            and v_gap <= max(prev_h * 0.58, body_size * 0.68)
            and x0 >= list_item_x0 - 4.0
        ):
            regions[-1].markdown = join_prose_lines(regions[-1].markdown, line_md)
            regions[-1].y1 = y1
            prev_y1, prev_x0, prev_x1, prev_plain, prev_h = y1, x0, x1, plain, line_h
            idx += 1
            continue

        # Left-margin icon callout (matched deterministically via BookProfile Icon Registry!)
        if admonitions:
            matched_admon: tuple[int, str] | None = None
            for ai, (ar, albl) in enumerate(admonitions):
                if ai in used_admon_indices:
                    continue
                if is_right_of_icon(ar, x0, y0, y0):
                    matched_admon = (ai, albl)
                    break
            if matched_admon is not None:
                ai, albl = matched_admon
                used_admon_indices.add(ai)
                active_admon_x0 = x0
                if plain.strip().rstrip(":!").lower() in ADMONITION_BADGE_LABELS:
                    q_md = f"> **{plain.strip().rstrip(':!').title()}**"
                elif UNBOXED_CALLOUT_RE.match(plain):
                    q_md = f"> {line_md}"
                elif all_bold and len(plain) <= 85 and not plain.endswith((".", ",", ";")):
                    q_md = f"> **{albl}: {plain}**"
                else:
                    q_md = f"> **{albl}**\n>\n> {line_md}"
                regions.append(PageRegion(kind="callout", y0=y0, y1=y1, markdown=q_md))
                prev_y1, prev_x0, prev_x1, prev_plain, prev_h = y1, x0, x1, plain, line_h
                idx += 1
                continue
            if active_admon_x0 is not None:
                if (
                    not intervening
                    and abs(x0 - active_admon_x0) <= 14.0
                    and v_gap <= max(prev_h * 1.85, body_size * 2.2)
                    and regions
                    and regions[-1].kind == "callout"
                ):
                    if large_gap or "\n" not in regions[-1].markdown:
                        regions[-1].markdown = f"{regions[-1].markdown}\n>\n> {line_md}"
                    else:
                        regions[-1].markdown = join_prose_lines(regions[-1].markdown, line_md)
                    regions[-1].y1 = y1
                    prev_y1, prev_x0, prev_x1, prev_plain, prev_h = y1, x0, x1, plain, line_h
                    idx += 1
                    continue
                active_admon_x0 = None

        if UNBOXED_CALLOUT_RE.match(plain):
            regions.append(PageRegion(kind="callout", y0=y0, y1=y1, markdown=f"> {line_md}"))
            prev_y1, prev_x0, prev_x1, prev_plain, prev_h = y1, x0, x1, plain, line_h
            idx += 1
            continue

        # Caption lines stay standalone paragraphs so `_decorate_soup` binds `<figcaption>` cleanly to the figure.
        is_caption_start = bool(CAPTION_PREFIX_RE.match(plain)) and not bool(FIG_PROSE_REF_RE.match(plain))
        first_line_indent = (
            prev_y1 is not None
            and (x0 - body_left_x) >= max(8.0, body_size * 0.75)
            and (x0 - body_left_x) <= body_size * 3.5
            and (x0 - prev_x0) >= 4.0
            and (not plain[0].islower() or prev_ends_sentence)
        )
        short_prev_sentence = (
            prev_y1 is not None
            and prev_x1 < (body_right_x - max(40.0, body_col_w * 0.22))
            and prev_ends_sentence
            and (plain[0].isupper() or plain[0] in '“"\'‘(')
        )
        bold_leadin_item = (
            prev_y1 is not None
            and prev_ends_sentence
            and sp_list[0][3]
            and any(not s[3] and s[0].strip() for s in sp_list[1:])
            and (
                (x0 - body_left_x) >= max(8.0, body_size * 0.75)
                or (len(sp_list) >= 2 and (sp_list[1][5] - sp_list[0][6]) > max(4.0, body_size * 0.45))
            )
        )
        if (
            not intervening
            and not is_caption_start
            and regions
            and regions[-1].kind in ("prose", "callout")
            and not large_gap
            and not first_line_indent
            and not short_prev_sentence
            and not bold_leadin_item
        ):
            regions[-1].markdown = join_prose_lines(regions[-1].markdown, line_md)
            regions[-1].y1 = y1
        else:
            regions.append(PageRegion(kind="prose", y0=y0, y1=y1, markdown=line_md))
        prev_y1, prev_x0, prev_x1, prev_plain, prev_h = y1, x0, x1, plain, line_h
        idx += 1

    # Interleave extracted Figures & Tables into strict top-to-bottom reading order!
    for f_idx, fig in enumerate(figures, start=1):
        regions.append(PageRegion(kind="figure", y0=fig.ink_rect.y0, y1=fig.ink_rect.y1, markdown=f"[[FIGURE_{f_idx}]]"))
    for tbl in tables:
        regions.append(PageRegion(kind="table", y0=tbl.rect.y0, y1=tbl.rect.y1, markdown=tbl.markdown, table_rect=tbl.rect))
    regions.sort(key=lambda r: r.y0)

    if not regions:
        return _fallback("no-regions")
    non_fig_chars = sum(len(r.markdown.strip()) for r in regions if r.kind not in ("figure", "table"))
    if non_fig_chars < 20 and not figures and not table_rects:
        return _fallback("low-text")
    return regions


def assemble_regions_markdown(regions: list[PageRegion], table_markdowns: dict[int, str] | None = None) -> str:
    """Stitch ordered PageRegions (plus optional Vision-rendered fallback table blocks) into clean Markdown."""
    out_parts: list[str] = []
    prev_kind: str | None = None
    for idx, reg in enumerate(regions):
        md = (
            (table_markdowns.get(idx) or reg.markdown)
            if (reg.kind == "table" and table_markdowns is not None)
            else reg.markdown
        )
        md = md.rstrip() if reg.kind == "list" else md.strip()
        if not md.strip():
            continue
        if out_parts:
            out_parts.append("\n" if (reg.kind == "list" and prev_kind == "list") else "\n\n")
        out_parts.append(md.replace("\u00ad", "") if "\u00ad" in md else md)
        prev_kind = reg.kind
    return "".join(out_parts).strip()


def prepare_pdf_page_plan(
    book: Book,
    page_idx: int,
    title: str,
    group_title: str,
    target_language: str,
    *,
    use_text_layer: bool = True,
) -> PagePlan:
    """Analyze a PDF page with its BookProfile and produce a direct, hybrid-table, or Vision execution plan."""
    use_original = is_original_language(target_language)
    render_toc_data: tuple[str, str | None, list, str, list[str]] | None = None
    toc_pix: pymupdf.Pixmap | None = None
    toc_kind = ""
    toc_resolver: PageResolver | None = None
    vision_pix: pymupdf.Pixmap | None = None
    vision_clip: pymupdf.Rect | None = None
    vision_page_rect: pymupdf.Rect | None = None
    vision_rows: list[tuple[float, float, float, float, str, float, bool]] = []
    vision_callout_probe: list[bool] = []
    img_items: list[str] = []
    img_hints: list[str] = []
    img_rects: list[pymupdf.Rect] = []
    admon_hints: list[str] = []
    admon_spec_jobs: list[tuple[str, str, list[str]]] = []
    margin_lines: list[str] = []
    profile: BookProfile | None = None

    with pdf_doc_lock:
        doc = get_cached_pdf_doc(book.book_id, pdf_bytes=book.pdf_bytes)
        if doc is None:
            raise RuntimeError("PDF data is missing for on-demand parsing")
        toc_titles = [t for _lv, t, _p in book.toc[:60]] if book.toc else []
        profile = get_or_build_book_profile(doc, book.book_id, title=book.title, toc_titles=toc_titles)
        page = doc[page_idx]
        raw_images = page.get_images(full=True)
        try:
            pre_drawings: list[dict] = page.get_drawings()
        except Exception:
            pre_drawings = []
        clean_text_dict = get_clean_text_dict(page, drawings=pre_drawings, raw_images=raw_images)
        spans = collect_page_spans(page, text_dict=clean_text_dict)
        page_text_len = sum(len(s[4].strip()) for s in spans)
        if not spans and not raw_images and not pre_drawings:
            purge_page_media(book, page_idx)
            return PagePlan(mode="blank", profile=profile)

        # Render full-bleed PDF cover pages (page 0 with large artwork/shaded panel + sparse title text)
        # directly as a single crisp image instead of letting Vision drop low-contrast titles or artwork.
        if page_idx == 0 and page_text_len <= 350 and (raw_images or pre_drawings):
            p_area = max(1.0, page.rect.width * page.rect.height)
            has_large_raster = any(
                (rr.get_area() / p_area) >= 0.50
                for rr, _xr, _iw, _ih in iter_page_image_rects(page, raw_images=raw_images, min_px=64)
            )
            has_cover_bg = any(
                (dr := d.get("rect")) is not None
                and (dr.get_area() / p_area) >= 0.45
                and d.get("fill") is not None
                and not all(float(c) >= 0.96 for c in d["fill"])
                for d in pre_drawings
            )
            if has_large_raster or has_cover_bg:
                purge_page_media(book, page_idx)
                cover_pix = page.get_pixmap(dpi=PDF_RENDER_DPI, alpha=False)
                cover_id = register_page_media(book, page_idx, "cover", 0, cover_pix.tobytes("png"))
                return PagePlan(
                    mode="direct-regions",
                    regions=[PageRegion(kind="figure", y0=0.0, y1=page.rect.height, markdown="[[FIGURE_1]]")],
                    img_items=[cover_id],
                    profile=profile,
                )

        page_geom = analyze_page_geometry(page, spans=spans, drawings=pre_drawings)
        page_kind = classify_pdf_page(page, group_title, spans=spans, drawings=pre_drawings, geometry=page_geom)
        if page_kind in ("toc", "index"):
            purge_page_media(book, page_idx)
            if use_text_layer and use_original and spans:
                if page_kind == "toc":
                    toc_trailing: list[tuple[str, list[str]]] = []
                    heading, items = extract_toc_from_pdf_page(
                        doc,
                        page,
                        book.book_id,
                        outline_toc=book.toc,
                        spans=spans,
                        drawings=pre_drawings,
                        geometry=page_geom,
                        out_trailing=toc_trailing,
                    )
                    if items:
                        tr_html, tr_texts = toc_trailing[0] if toc_trailing else ("", [])
                        render_toc_data = ("toc", heading, items, tr_html, tr_texts)
                    else:
                        return PagePlan(mode="blank", profile=profile)
                else:
                    heading, entries = extract_index_from_pdf_page(
                        doc,
                        page,
                        book.book_id,
                        spans=spans,
                        drawings=pre_drawings,
                        geometry=page_geom,
                    )
                    if entries:
                        render_toc_data = ("index", heading, entries, "", [])
                    else:
                        return PagePlan(mode="blank", profile=profile)
            else:
                toc_kind = page_kind
                toc_resolver = build_page_resolver(doc, book.book_id)
                toc_clip = compute_content_clip_rect(page, spans)
                toc_pix = page.get_pixmap(dpi=PDF_RENDER_DPI, clip=toc_clip, alpha=False)
        elif page_kind == "glossary" and use_text_layer and spans:
            purge_page_media(book, page_idx)
            _g_heading, g_text = extract_glossary_text_from_pdf_page(
                page,
                spans=spans,
                drawings=pre_drawings,
                geometry=page_geom,
            )
            if g_text:
                return PagePlan(
                    mode="direct-glossary",
                    glossary_text=g_text,
                    profile=profile,
                )
            return PagePlan(mode="blank", profile=profile)
        else:
            (
                figures,
                img_hints,
                has_content,
                clip_rect,
                drawings,
                page_rows,
                extracted_tables,
                admonitions,
                all_icon_rects,
                margin_lines,
                uncaptured_fig_gap,
            ) = _extract_figures_and_icons(
                page,
                book,
                page_idx,
                profile,
                spans=spans,
                page_text_len=page_text_len,
                raw_images=raw_images,
                drawings=pre_drawings,
                raw_dict=clean_text_dict,
            )
            if not has_content:
                return PagePlan(mode="blank", profile=profile)
            img_items = [f.media_id for f in figures]
            img_rects = [f.ink_rect for f in figures] + list(all_icon_rects)

            if admonitions:
                safe_ch = max(1.0, clip_rect.height)
                sorted_rows = sorted(page_rows, key=lambda r: (r[1], r[0]))
                for a_idx, (ar, lbl) in enumerate(admonitions):
                    pct = max(0, min(100, round(((ar.y0 + ar.y1) * 0.5 - clip_rect.y0) / safe_ch * 100)))
                    band = "top" if pct < 33 else ("bottom" if pct > 66 else "middle")
                    next_y0 = admonitions[a_idx + 1][0].y0 - 4.0 if a_idx + 1 < len(admonitions) else (page.rect.y1 * 0.92)
                    adj = [
                        r
                        for r in sorted_rows
                        if is_right_of_icon(ar, r[0], r[1], r[3], max_y1=next_y0)
                    ]
                    lead = ""
                    if adj:
                        admon_x0 = adj[0][0]
                        c_lines = [adj[0][4]]
                        prev_ry1 = adj[0][3]
                        prev_rh = max(8.0, adj[0][3] - adj[0][1])
                        for r in sorted_rows:
                            if r[1] <= adj[0][1] + 0.5:
                                continue
                            if r[1] >= next_y0 or abs(r[0] - admon_x0) > 14.0 or (r[1] - prev_ry1) > max(prev_rh * 1.9, 24.0):
                                break
                            c_lines.append(r[4])
                            prev_ry1 = r[3]
                            prev_rh = max(8.0, r[3] - r[1])
                        lead = norm_ws(c_lines[0])[:72]
                    admon_hints.append(
                        f'{lbl} ({band}, ~{pct}% down, starts with "{lead}")' if lead else f"{lbl} ({band}, ~{pct}% down)"
                    )
                    if adj:
                        admon_spec_jobs.append((lbl, lead, c_lines))

            if use_text_layer and not uncaptured_fig_gap:
                vision_reason: list[str] = []
                painted_img_rects = (
                    [rr for rr, _xr, _iw, _ih in iter_page_image_rects(page, raw_images=raw_images, min_px=1)]
                    if raw_images
                    else []
                )
                regions = _extract_page_regions(
                    page,
                    page_idx,
                    profile,
                    drawings,
                    clean_text_dict,
                    figures,
                    extracted_tables,
                    admonitions,
                    all_icon_rects,
                    spans=spans,
                    painted_img_rects=painted_img_rects,
                    out_callout=vision_callout_probe,
                    out_reason=vision_reason,
                )
                if regions is None and vision_reason:
                    logger.info("PDF %r p.%d falling back to Vision (%s)", book.title, page_idx + 1, vision_reason[0])
            elif use_text_layer and uncaptured_fig_gap:
                logger.info("PDF %r p.%d falling back to Vision (uncaptured-fig-gap)", book.title, page_idx + 1)
                regions = None
            else:
                regions = None
            if regions is not None:
                common_plan_kwargs = dict(
                    regions=regions,
                    img_items=img_items,
                    img_hints=img_hints,
                    img_rects=img_rects,
                    admonition_hints=admon_hints,
                    margin_lines=margin_lines,
                    clip_rect=clip_rect,
                    profile=profile,
                )
                table_indices = [
                    ri
                    for ri, reg in enumerate(regions)
                    if reg.kind == "table" and reg.table_rect is not None and not reg.markdown.strip()
                ]
                if table_indices:
                    # Crop ONLY each Table region (tightly clamped away from outside prose/captions) for focused Vision!
                    table_crops: list[tuple[int, bytes]] = []
                    for ri in table_indices:
                        tr = regions[ri].table_rect
                        assert tr is not None
                        t_clip = pymupdf.Rect(
                            max(page.rect.x0 + 4.0, tr.x0 - 8.0),
                            max(page.rect.y0 + 4.0, tr.y0 - 4.0),
                            min(page.rect.x1 - 4.0, tr.x1 + 8.0),
                            min(page.rect.y1 - 4.0, tr.y1 + 6.0),
                        ) & page.rect
                        tpix = page.get_pixmap(dpi=PDF_RENDER_DPI, clip=t_clip, alpha=False)
                        table_crops.append((ri, tpix.tobytes("jpeg", jpg_quality=88)))
                    return PagePlan(mode="hybrid-tables", table_crops=table_crops, **common_plan_kwargs)
                return PagePlan(
                    mode=("direct-regions" if use_original else "translate-regions"),
                    **common_plan_kwargs,
                )

            vision_pix = page.get_pixmap(dpi=PDF_RENDER_DPI, clip=clip_rect, alpha=False)
            vision_clip = clip_rect
            vision_page_rect = page.rect
            vision_rows = page_rows

    if render_toc_data is not None:
        kind, heading, items_or_entries, tr_html, tr_texts = render_toc_data
        ch = (
            render_toc_chapter(
                page_idx,
                title,
                group_title,
                heading,
                items_or_entries,
                trailing_html=tr_html,
                trailing_texts=tr_texts,
            )
            if kind == "toc"
            else render_index_chapter(page_idx, title, group_title, heading, items_or_entries)
        )
        return PagePlan(
            mode=("direct-toc" if kind == "toc" else "direct-index"),
            direct_chapter=ch,
            toc_heading=heading,
            toc_items=(items_or_entries if kind == "toc" else []),
            toc_trailing_html=(tr_html if kind == "toc" else ""),
            toc_trailing_texts=(tr_texts if kind == "toc" else []),
            index_entries=(items_or_entries if kind == "index" else []),
            profile=profile,
        )
    if toc_pix is not None:
        return PagePlan(
            mode=("vision-toc" if toc_kind == "toc" else "vision-index"),
            page_jpg=toc_pix.tobytes("jpeg", jpg_quality=85),
            toc_resolver=toc_resolver,
            profile=profile,
        )

    assert vision_pix is not None
    page_jpg = vision_pix.tobytes("jpeg", jpg_quality=85)
    if vision_callout_probe:
        has_callout = vision_callout_probe[0]
    elif vision_rows:
        line_boxes = [(r[0], r[1], r[2], r[3]) for r in vision_rows if len(r[4]) >= 28 and (r[2] - r[0]) >= 90.0]
        has_callout, _ = inspect_prose_page_pixels(
            None,
            line_boxes,
            pixmap=vision_pix,
            clip_rect=vision_clip,
            page_rect=vision_page_rect,
            check_left_ink=False,
        )
    else:
        has_callout = False
    admon_specs: list[tuple[str, str, str]] = []
    for lbl, lead, c_lines in admon_spec_jobs:
        joined_c = c_lines[0]
        for cln in c_lines[1:]:
            joined_c = join_prose_lines(joined_c, cln)
        if joined_c:
            admon_specs.append((lbl, lead, joined_c))
    return PagePlan(
        mode="vision-page",
        img_items=img_items,
        img_hints=img_hints,
        img_rects=img_rects,
        admonition_hints=admon_hints,
        admonition_specs=admon_specs,
        margin_lines=margin_lines,
        vision_rows=[
            (r[0], r[1], r[2], r[3], r[4])
            for r in vision_rows
            if r[4].strip()
            and (vision_clip is None or (r[3] >= vision_clip.y0 - 2.0 and r[1] <= vision_clip.y1 + 2.0))
        ],
        clip_rect=vision_clip,
        page_jpg=page_jpg,
        has_callout=has_callout,
        profile=profile,
    )


def crop_vlm_figure_boxes(
    book: Book,
    page_idx: int,
    md_text: str,
    clip_rect: pymupdf.Rect,
    *,
    existing_img_items: list[str] | None = None,
    existing_rects: list[pymupdf.Rect] | None = None,
) -> tuple[str, list[str]]:
    """Tier 3 fallback/supplement: crop VLM-reported [[FIGURE_BOX: ymin, xmin, ymax, xmax]] regions at 150 DPI."""
    all_img_items: list[str] = list(existing_img_items or ())
    matches = list(FIGURE_BOX_RE.finditer(md_text))
    if not matches:
        return ANY_FIGURE_BOX_RE.sub("", md_text), all_img_items

    replacements: list[tuple[int, int, str]] = []
    added_any = False

    with pdf_doc_lock:
        doc = get_cached_pdf_doc(book.book_id, pdf_bytes=book.pdf_bytes)
        if doc is None or not (0 <= page_idx < len(doc)):
            return ANY_FIGURE_BOX_RE.sub("", md_text), all_img_items
        page = doc[page_idx]
        pr = page.rect
        pw, ph = pr.width, pr.height
        spans = collect_page_spans(page)
        page_rows, boundary_ys, prose_rows, _fc, fig_caption_ys, row_is_caption_line = classify_page_rows(spans, pw, ph)
        vis_drawings: list[pymupdf.Rect] = []
        vis_diagram_drawings: list[pymupdf.Rect] = []
        try:
            for d in page.get_drawings():
                dr = d.get("rect")
                if (
                    dr is not None
                    and is_visible_drawing(d, pw, ph)
                    and not (dr.width >= pw * 0.50 and dr.height <= 3.0 and (dr.y1 < ph * 0.10 or dr.y0 > ph * 0.90))
                    and not (dr.width > pw * 0.90 and dr.height > ph * 0.85)
                    and (dr.width >= 4.0 or dr.height >= 4.0)
                ):
                    vis_drawings.append(dr)
                    # Count non-card-background vector primitives (arrows, boxes, curves) inside diagrams.
                    is_card_bg = (
                        d.get("fill") is not None
                        and d.get("color") is None
                        and dr.width >= pw * 0.42
                        and dr.height >= 40.0
                        and sum(
                            1
                            for r in page_rows
                            if dr.x0 - 2.0 <= (r[0] + r[2]) * 0.5 <= dr.x1 + 2.0
                            and dr.y0 - 2.0 <= (r[1] + r[3]) * 0.5 <= dr.y1 + 2.0
                        )
                        >= 2
                    )
                    if not is_card_bg and not (dr.width >= pw * 0.45 and dr.height <= 3.0):
                        vis_diagram_drawings.append(dr)
        except Exception:
            pass
        page_raster_rects = [rr for rr, _xr, _iw, _ih in iter_page_image_rects(page, min_px=32)]

        md_tokens = _ALPHA_WORD_RE.findall(ANY_FIGURE_BOX_RE.sub(" ", md_text).lower())
        md_token_set = {t for t in md_tokens if len(t) >= 4}
        md_4grams = {tuple(md_tokens[k : k + 4]) for k in range(max(0, len(md_tokens) - 3))}
        md_code_blob = "\n".join(
            norm_ws(blk_body).lower()
            for _kind, blk_body in _split_md_blocks(md_text)
            if _kind == "code"
        )

        def _rect_is_duplicate_text(r: pymupdf.Rect, *, has_raster: bool) -> bool:
            box_rows_txt: list[str] = []
            box_tokens: list[str] = []
            for r_i, row in enumerate(page_rows):
                if row_is_caption_line[r_i]:
                    continue
                rcx, rcy = (row[0] + row[2]) * 0.5, (row[1] + row[3]) * 0.5
                if r.x0 - 2.0 <= rcx <= r.x1 + 2.0 and r.y0 - 2.0 <= rcy <= r.y1 + 2.0:
                    norm_row = norm_ws(row[4]).lower()
                    if norm_row:
                        box_rows_txt.append(norm_row)
                    box_tokens.extend(_ALPHA_WORD_RE.findall(norm_row))
            if not has_raster and md_code_blob and box_rows_txt:
                if sum(len(t) for t in box_rows_txt) >= 4 and all(t in md_code_blob for t in box_rows_txt):
                    return True
            if not md_4grams or len(box_tokens) < 12:
                return False
            box_4grams = [tuple(box_tokens[k : k + 4]) for k in range(len(box_tokens) - 3)]
            hits = sum(1 for ng in box_4grams if ng in md_4grams)
            if hits >= 3 and (hits / len(box_4grams)) >= 0.35:
                return True
            if not has_raster and len(box_tokens) >= 24 and hits >= 2:
                uniq_long = {t for t in box_tokens if len(t) >= 4}
                if len(uniq_long) >= 10 and (sum(1 for t in uniq_long if t in md_token_set) / len(uniq_long)) >= 0.70:
                    return True
            return False

        parsed_boxes: list[tuple[int, re.Match, pymupdf.Rect | None]] = []
        for idx, m in enumerate(matches[:6]):
            try:
                ymin = max(0.0, min(1000.0, float(m.group(1))))
                xmin = max(0.0, min(1000.0, float(m.group(2))))
                ymax = max(0.0, min(1000.0, float(m.group(3))))
                xmax = max(0.0, min(1000.0, float(m.group(4))))
            except ValueError:
                parsed_boxes.append((idx, m, None))
                continue
            if (ymax - ymin) < 20.0 or (xmax - xmin) < 25.0:
                parsed_boxes.append((idx, m, None))
                continue
            parsed_boxes.append((
                idx,
                m,
                pymupdf.Rect(
                    clip_rect.x0 + (xmin / 1000.0) * clip_rect.width,
                    clip_rect.y0 + (ymin / 1000.0) * clip_rect.height,
                    clip_rect.x0 + (xmax / 1000.0) * clip_rect.width,
                    clip_rect.y0 + (ymax / 1000.0) * clip_rect.height,
                )
                & pr,
            ))

        accepted_rects: list[pymupdf.Rect] = list(existing_rects or ())
        seen_hashes: set[str] = set()
        for idx, m, base_rect in parsed_boxes:
            if base_rect is None or base_rect.is_empty or base_rect.width < 24.0 or base_rect.height < 14.0:
                replacements.append((m.start(), m.end(), ""))
                continue
            base_area = max(1.0, base_rect.get_area())
            if any(
                not (base_rect & ar).is_empty
                and (base_rect & ar).get_area() / min(base_area, max(1.0, ar.get_area())) >= 0.40
                for ar in accepted_rects
            ):
                replacements.append((m.start(), m.end(), ""))
                continue
            base_has_raster = any(not (base_rect & rr).is_empty for rr in page_raster_rects)
            if _rect_is_duplicate_text(base_rect, has_raster=base_has_raster):
                replacements.append((m.start(), m.end(), ""))
                continue
            above_y1 = max((by1 for _by0, by1 in boundary_ys if by1 <= base_rect.y0 + 6.0), default=pr.y0 + 4.0)
            below_y0 = min((by0 for by0, _by1 in boundary_ys if by0 >= base_rect.y1 - 6.0), default=pr.y1 - 4.0)
            exp_y0 = min(base_rect.y0, max(above_y1 + 2.0, base_rect.y0 - 20.0))
            exp_y1 = max(base_rect.y1, min(below_y0 - 2.0, base_rect.y1 + 20.0))
            if exp_y1 <= exp_y0 + 12.0:
                exp_y0, exp_y1 = base_rect.y0, base_rect.y1
            left_prose = [p[2] for p in prose_rows if p[3] > exp_y0 + 4.0 and p[1] < exp_y1 - 4.0 and p[2] <= base_rect.x0 + 8.0]
            right_prose = [p[0] for p in prose_rows if p[3] > exp_y0 + 4.0 and p[1] < exp_y1 - 4.0 and p[0] >= base_rect.x1 - 8.0]
            left_sibs = [
                ob.x1
                for oidx, _om, ob in parsed_boxes
                if oidx != idx and ob is not None and ob.y1 > exp_y0 + 4.0 and ob.y0 < exp_y1 - 4.0 and ob.x1 <= base_rect.x0 + 12.0
            ]
            right_sibs = [
                ob.x0
                for oidx, _om, ob in parsed_boxes
                if oidx != idx and ob is not None and ob.y1 > exp_y0 + 4.0 and ob.y0 < exp_y1 - 4.0 and ob.x0 >= base_rect.x1 - 12.0
            ]
            left_bounds = left_prose + left_sibs
            right_bounds = right_prose + right_sibs
            exp_x0 = min((max(left_bounds) + 3.0) if left_bounds else (pr.x0 + 4.0), base_rect.x0 - 4.0)
            exp_x1 = max((min(right_bounds) - 3.0) if right_bounds else (pr.x1 - 4.0), base_rect.x1 + 4.0)
            crop_rect = pymupdf.Rect(exp_x0, exp_y0, exp_x1, exp_y1) & pr
            if crop_rect.is_empty or crop_rect.width < 24.0 or crop_rect.height < 14.0:
                replacements.append((m.start(), m.end(), ""))
                continue
            crop_has_raster = any(not (crop_rect & rr).is_empty for rr in page_raster_rects)
            crop_has_vector = any(
                dr.x1 >= crop_rect.x0 and dr.x0 <= crop_rect.x1 and dr.y1 >= crop_rect.y0 and dr.y0 <= crop_rect.y1
                for dr in vis_drawings
            )
            has_nearby_caption = any((crop_rect.y0 - 40.0) <= cy <= (crop_rect.y1 + 54.0) for cy in fig_caption_ys)
            if not crop_has_raster and not crop_has_vector and not has_nearby_caption:
                replacements.append((m.start(), m.end(), ""))
                continue
            if not crop_has_raster:
                vec_in_crop = sum(
                    1
                    for dr in vis_diagram_drawings
                    if dr.x0 >= crop_rect.x0 - 4.0
                    and dr.x1 <= crop_rect.x1 + 4.0
                    and dr.y0 >= crop_rect.y0 - 4.0
                    and dr.y1 <= crop_rect.y1 + 4.0
                )
                is_rich_vector_diagram = vec_in_crop >= 4
                prose_in_crop = sum(
                    1
                    for px0, py0, px1, py1 in prose_rows
                    if crop_rect.x0 - 4.0 <= (px0 + px1) * 0.5 <= crop_rect.x1 + 4.0
                    and crop_rect.y0 - 4.0 <= (py0 + py1) * 0.5 <= crop_rect.y1 + 4.0
                )
                if not is_rich_vector_diagram and (prose_in_crop >= 2 or _rect_is_duplicate_text(crop_rect, has_raster=False)):
                    replacements.append((m.start(), m.end(), ""))
                    continue
            try:
                raw_pix = page.get_pixmap(dpi=150, clip=crop_rect, alpha=False)
                png_bytes = trim_pixmap_margins(raw_pix, pad=12, min_ink_pixels=24, diff_thresh=12)
                if png_bytes is None:
                    replacements.append((m.start(), m.end(), ""))
                    continue
            except Exception:
                replacements.append((m.start(), m.end(), ""))
                continue
            img_hash = hashlib.sha1(png_bytes).hexdigest()[:8]
            if img_hash in seen_hashes:
                replacements.append((m.start(), m.end(), ""))
                continue
            seen_hashes.add(img_hash)
            accepted_rects.append(base_rect)
            media_id = register_page_media(book, page_idx, "vlm", idx, png_bytes, img_hash=img_hash)
            all_img_items.append(media_id)
            added_any = True
            replacements.append((m.start(), m.end(), f"\n\n[[FIGURE_{len(all_img_items)}]]\n\n"))

    for m in matches[6:]:
        replacements.append((m.start(), m.end(), ""))

    out_parts: list[str] = []
    pos = 0
    for start, end, rep in replacements:
        out_parts.append(md_text[pos:start])
        out_parts.append(rep)
        pos = end
    out_parts.append(md_text[pos:])
    updated_md = ANY_FIGURE_BOX_RE.sub("", "".join(out_parts))
    if added_any:
        purge_page_media(book, page_idx, keep_ids=set(all_img_items))
    return updated_md, all_img_items


def _split_md_blocks(md_text: str) -> list[tuple[str, str]]:
    blocks: list[tuple[str, str]] = []
    lines = md_text.splitlines()
    i = 0
    n = len(lines)
    while i < n:
        ln = lines[i]
        if not ln.strip():
            i += 1
            continue
        fm = _MD_FENCE_OPEN_RE.match(ln)
        if fm:
            fchar, flen = fm.group(1)[0], len(fm.group(1))
            start = i
            i += 1
            while i < n:
                s = lines[i].strip()
                if len(s) >= flen and s.startswith(fchar * flen) and s.strip(fchar) == "":
                    i += 1
                    break
                i += 1
            blocks.append(("code", "\n".join(lines[start:i])))
            continue
        if ln.lstrip().startswith(">"):
            start = i
            i += 1
            while i < n and lines[i].lstrip().startswith(">"):
                i += 1
            blocks.append(("quote", "\n".join(lines[start:i])))
            continue
        if _MD_HEADING_RE.match(ln):
            blocks.append(("heading", ln))
            i += 1
            continue
        start = i
        i += 1
        while (
            i < n
            and lines[i].strip()
            and not lines[i].lstrip().startswith(">")
            and not _MD_FENCE_OPEN_RE.match(lines[i])
            and not _MD_HEADING_RE.match(lines[i])
        ):
            i += 1
        blocks.append(("other", "\n".join(lines[start:i])))
    return blocks


def _md_alpha_words(text: str) -> list[str]:
    return _ALPHA_WORD_RE.findall(text.lower())


def _quote_body_words(bq_raw: str) -> list[str]:
    inner = [_BQ_PREFIX_RE.sub("", ln) for ln in bq_raw.splitlines()]
    while inner and not inner[0].strip():
        inner.pop(0)
    if inner:
        if _STANDALONE_ADMON_LINE_RE.match(inner[0]):
            inner.pop(0)
        else:
            inner[0] = _PREFIXED_ADMON_LINE_RE.sub("", inner[0], count=1)
    return _md_alpha_words("\n".join(inner))


def _canonical_callout_label(kind: str) -> str:
    lo = kind.strip().lower()
    if lo in ("warning", "caution"):
        return "Warning"
    if lo in ("tip", "hint"):
        return "Tip"
    return "Note"


def _ensure_quote_label(bq_raw: str, label: str) -> str:
    lines = bq_raw.splitlines()
    for idx, ln in enumerate(lines):
        content = _BQ_PREFIX_RE.sub("", ln).strip()
        if not content:
            continue
        plain_first = _MD_LEAD_PUNCT_RE.sub("", content)
        pm = CALLOUT_PREFIX_RE.match(plain_first)
        if pm:
            if _canonical_callout_label(pm.group(1)) == label:
                return bq_raw
            lines[idx] = _BQ_ADMON_REPLACE_RE.sub(rf"\g<1>{label}", ln, count=1)
            return "\n".join(lines)
        hm = _MD_HEADING_RE.match(content)
        if hm:
            lines[idx] = f"> **{label}: {hm.group(1).strip().strip('*_')}**"
            return "\n".join(lines)
        if content.startswith("**") and content.endswith("**") and len(content) > 4 and "**" not in content[2:-2]:
            lines[idx] = f"> **{label}: {content[2:-2].strip()}**"
            return "\n".join(lines)
        return f"> **{label}**\n>\n{bq_raw}"
    return bq_raw


def strip_vision_margin_lines(md_text: str, margin_lines: list[str] | None = None) -> str:
    """Strip stray leading/trailing running headers, footers, page numbers, and adjacent rules emitted by Vision."""
    if not md_text or not md_text.strip():
        return md_text
    blocks = _split_md_blocks(md_text)
    if not blocks:
        return md_text
    norm_margins = {norm_ws(m).lower() for m in (margin_lines or ()) if m and m.strip()}

    def _is_margin_block(kind: str, raw: str) -> bool:
        if kind in ("code", "quote"):
            return False
        s = raw.strip()
        if "\n" in s or len(s) > 105:
            return False
        plain = _MD_TRIM_PUNCT_RE.sub("", s).strip()
        if not plain:
            return True
        if PAGE_NUM_ONLY_RE.match(plain) or PIPE_RUNNING_MARGIN_RE.match(plain):
            return True
        return norm_ws(plain).lower() in norm_margins

    changed = False
    while blocks and _is_margin_block(*blocks[0]):
        blocks.pop(0)
        changed = True
        if blocks and blocks[0][0] == "other" and _HR_LINE_RE.match(blocks[0][1].strip()):
            blocks.pop(0)
    while blocks and _is_margin_block(*blocks[-1]):
        blocks.pop()
        changed = True
        if blocks and blocks[-1][0] == "other" and _HR_LINE_RE.match(blocks[-1][1].strip()):
            blocks.pop()
    return "\n\n".join(btxt for _bk, btxt in blocks) if changed else md_text


def _wrap_blocks_as_callout(span_blocks: list[tuple[str, str]], label: str) -> str:
    if not span_blocks:
        return ""
    first_kind, first_txt = span_blocks[0]
    rest = span_blocks[1:]
    first_clean = first_txt.strip()
    header_line: str | None = None
    hm = _MD_HEADING_RE.match(first_clean) if first_kind == "heading" else None
    if hm:
        title_txt = hm.group(1).strip().strip("*_")
        header_line = f"> **{title_txt}**" if CALLOUT_PREFIX_RE.match(title_txt) else f"> **{label}: {title_txt}**"
    elif (
        "\n" not in first_clean
        and first_clean.startswith("**")
        and first_clean.endswith("**")
        and len(first_clean) > 4
        and "**" not in first_clean[2:-2]
    ):
        title_txt = first_clean[2:-2].strip()
        header_line = f"> **{title_txt}**" if CALLOUT_PREFIX_RE.match(title_txt) else f"> **{label}: {title_txt}**"

    out_lines: list[str] = []
    if header_line is not None:
        out_lines.append(header_line)
        body_blocks = rest
    else:
        plain_first = _MD_LEAD_PUNCT_RE.sub("", first_clean)
        if not CALLOUT_PREFIX_RE.match(plain_first):
            out_lines.append(f"> **{label}**")
        body_blocks = span_blocks

    for _bk, btxt in body_blocks:
        if out_lines:
            out_lines.append(">")
        for ln in btxt.splitlines():
            out_lines.append(f"> {ln}" if ln.strip() else ">")
    return "\n".join(out_lines)


def _quote_has_title_line(bq_raw: str) -> bool:
    for ln in bq_raw.splitlines():
        content = _BQ_PREFIX_RE.sub("", ln).strip()
        if not content:
            continue
        if _MD_HEADING_RE.match(content):
            return True
        if content.startswith("**") and content.endswith("**") and len(content) > 4 and "**" not in content[2:-2]:
            return True
        return False
    return False


_UNFENCED_JSON_START_RE = re.compile(r'^\s*(?:"[\w.@$-]+"\s*:\s*[\[{"\dtfn-]|[\]}]\s*[,}\]]?)')
_UNFENCED_JSON_KEY_RE = re.compile(r'"[\w.@$-]+"\s*:')
_WRAP_ARROW_RE = re.compile(r"[↪↵]\s*\n\s*")


def _fence_unwrapped_json_blocks(blocks: list[tuple[str, str]]) -> tuple[list[tuple[str, str]], bool]:
    """Fence raw JSON/template continuation paragraphs emitted by Vision without ``` fences."""
    changed = False
    out: list[tuple[str, str]] = []
    for bkind, btxt in blocks:
        if bkind == "other":
            stripped = btxt.strip()
            if (
                stripped
                and _UNFENCED_JSON_START_RE.match(stripped)
                and stripped.endswith(("}", "]", ",", '"'))
                and len(_UNFENCED_JSON_KEY_RE.findall(stripped)) >= 1
                and sum(1 for ch in stripped if ch in "{}[]") >= 2
            ):
                cleaned = _WRAP_ARROW_RE.sub("", stripped)
                out.append(("code", f"```json\n{cleaned}\n```"))
                changed = True
                continue
        out.append((bkind, btxt))
    return out, changed


def _restore_vision_callout_order(
    blocks: list[tuple[str, str]],
    block_words: list[list[str]],
    page_rows: list[tuple[float, float, float, float, str]],
) -> tuple[list[tuple[str, str]], list[list[str]], bool]:
    """Restore misplaced Vision blockquotes to their true PDF top-to-bottom reading order."""
    if len(blocks) < 2 or len(page_rows) < 2 or not any(bk == "quote" for bk, _ in blocks):
        return blocks, block_words, False

    sorted_rows = sorted(page_rows, key=lambda r: (r[1], r[0]))
    pdf_tokens: list[tuple[str, int]] = []
    row_words: list[list[str]] = []
    prev_hyphen_tail = False
    for ri, (_rx0, _ry0, _rx1, _ry1, rtxt) in enumerate(sorted_rows):
        rwords = _md_alpha_words(rtxt)
        row_words.append(rwords)
        stripped = rtxt.rstrip()
        lstripped = rtxt.lstrip()
        start_idx = 0
        if prev_hyphen_tail and lstripped and lstripped[0].islower() and pdf_tokens and rwords:
            pdf_tokens[-1] = (pdf_tokens[-1][0] + rwords[0], pdf_tokens[-1][1])
            start_idx = 1
        for w in rwords[start_idx:]:
            pdf_tokens.append((w, ri))
        prev_hyphen_tail = len(stripped) >= 2 and stripped[-1] == "-" and stripped[-2].isalpha()

    if len(pdf_tokens) < 3:
        return blocks, block_words, False

    gram3: dict[tuple[str, str, str], list[int]] = {}
    for ti in range(len(pdf_tokens) - 2):
        g = (pdf_tokens[ti][0], pdf_tokens[ti + 1][0], pdf_tokens[ti + 2][0])
        gram3.setdefault(g, []).append(ti)

    def _locate_bbox(words: list[str]) -> tuple[float, float, float, float] | None:
        nw = len(words)
        if nw >= 4:
            hits: list[tuple[int, int, int]] = []  # (diag, ti, k)
            for k in range(nw - 2):
                tis = gram3.get((words[k], words[k + 1], words[k + 2]))
                if tis:
                    for ti in tis:
                        hits.append((ti - k, ti, k))
            if hits:
                hits.sort(key=lambda h: h[0])
                max_diag_spread = max(10, int(nw * 0.30))
                best_key: tuple[int, int] | None = None
                best_span: tuple[int, int] | None = None
                k_counts: dict[int, int] = {}
                left = 0
                for right, (d_r, _ti_r, k_r) in enumerate(hits):
                    k_counts[k_r] = k_counts.get(k_r, 0) + 1
                    while d_r - hits[left][0] > max_diag_spread:
                        k_l = hits[left][2]
                        cnt_l = k_counts[k_l] - 1
                        if cnt_l == 0:
                            del k_counts[k_l]
                        else:
                            k_counts[k_l] = cnt_l
                        left += 1
                    spread = d_r - hits[left][0]
                    cand_key = (len(k_counts), -spread)
                    if best_key is None or cand_key > best_key:
                        best_key = cand_key
                        best_span = (left, right)
                if best_span is not None:
                    win = hits[best_span[0] : best_span[1] + 1]
                    distinct_ks = {h[2] for h in win}
                    min_distinct = 3 if nw >= 8 else 2
                    if len(distinct_ks) >= min_distinct:
                        covered_words: set[int] = set()
                        row_idxs: set[int] = set()
                        for _d, ti, k in win:
                            covered_words.add(k)
                            covered_words.add(k + 1)
                            covered_words.add(k + 2)
                            row_idxs.add(pdf_tokens[ti][1])
                            row_idxs.add(pdf_tokens[ti + 1][1])
                            row_idxs.add(pdf_tokens[ti + 2][1])
                        if (len(covered_words) / nw) >= 0.35 and row_idxs:
                            return (
                                min(sorted_rows[ri][0] for ri in row_idxs),
                                min(sorted_rows[ri][1] for ri in row_idxs),
                                max(sorted_rows[ri][2] for ri in row_idxs),
                                max(sorted_rows[ri][3] for ri in row_idxs),
                            )
        if 1 <= nw <= 10:
            matches = [ri for ri, rw in enumerate(row_words) if rw == words]
            if len(matches) == 1:
                rx0, ry0, rx1, ry1, _rt = sorted_rows[matches[0]]
                return (rx0, ry0, rx1, ry1)
        return None

    def _same_column(
        a: tuple[float, float, float, float],
        b: tuple[float, float, float, float],
    ) -> bool:
        ov_x = min(a[2], b[2]) - max(a[0], b[0])
        min_w = max(1.0, min(a[2] - a[0], b[2] - b[0]))
        return ov_x >= 0.35 * min_w

    blocks = list(blocks)
    block_words = list(block_words)
    # Assign stable IDs to each block so moved/folded quotes are processed at most once.
    block_ids = list(range(len(blocks)))
    processed_qids: set[int] = set()
    changed = False

    while True:
        bboxes = [_locate_bbox(bw) for bw in block_words]
        cand_qi: int | None = None
        cand_y0 = float("inf")
        for idx, (bk, _braw) in enumerate(blocks):
            if bk != "quote" or block_ids[idx] in processed_qids:
                continue
            qb = bboxes[idx]
            if qb is None:
                processed_qids.add(block_ids[idx])
                continue
            if qb[1] < cand_y0:
                cand_y0 = qb[1]
                cand_qi = idx
        if cand_qi is None:
            break
        qi = cand_qi
        qid = block_ids[qi]
        processed_qids.add(qid)
        qb = bboxes[qi]
        assert qb is not None

        unit_start = qi
        unit_end = qi
        ub = qb
        if qi > 0:
            prev_kind, prev_raw = blocks[qi - 1]
            prev_s = prev_raw.strip()
            is_title_cand = prev_kind == "heading" or (
                prev_kind == "other" and "\n" not in prev_s and len(prev_s) <= 95
            )
            hb = bboxes[qi - 1]
            if (
                is_title_cand
                and hb is not None
                and hb[0] >= qb[0] - 16.0
                and hb[2] <= qb[2] + 16.0
                and hb[3] <= qb[1] + 4.0
                and (qb[1] - hb[3]) <= 36.0
                and not any(
                    k not in (qi - 1, qi)
                    and bboxes[k] is not None
                    and _same_column(hb, bboxes[k])  # type: ignore[arg-type]
                    and bboxes[k][1] < qb[1] - 1.0  # type: ignore[index]
                    and bboxes[k][3] > hb[3] + 1.0  # type: ignore[index]
                    for k in range(len(blocks))
                )
            ):
                unit_start = qi - 1
                ub = (min(hb[0], qb[0]), hb[1], max(hb[2], qb[2]), qb[3])

        # Move upward if an earlier located block in the same column belongs below this unit.
        up_j = next(
            (
                j
                for j in range(unit_start)
                if bboxes[j] is not None
                and _same_column(ub, bboxes[j])  # type: ignore[arg-type]
                and ub[3] <= bboxes[j][1] + 6.0  # type: ignore[index]
            ),
            None,
        )
        if up_j is not None:
            target = up_j
            while target > 0 and bboxes[target - 1] is None and (
                blocks[target - 1][0] == "heading"
                or (
                    "[[FIGURE" in blocks[target - 1][1]
                    and bool(CAPTION_PREFIX_RE.match(blocks[target][1].strip()))
                )
            ):
                target -= 1
            unit_blocks = blocks[unit_start : unit_end + 1]
            unit_words = block_words[unit_start : unit_end + 1]
            unit_ids = block_ids[unit_start : unit_end + 1]
            if unit_start < unit_end and not _quote_has_title_line(unit_blocks[1][1]):
                tkind, traw = unit_blocks[0]
                t_s = traw.strip()
                hm = _MD_HEADING_RE.match(t_s) if tkind == "heading" else None
                title_clean = (
                    hm.group(1).strip().strip("*_")
                    if hm
                    else t_s.strip("*_").strip()
                )
                folded = f"> **{title_clean}**\n>\n{unit_blocks[1][1]}"
                unit_blocks = [("quote", folded)]
                unit_words = [_md_alpha_words(folded)]
                unit_ids = [qid]
            del blocks[unit_start : unit_end + 1]
            del block_words[unit_start : unit_end + 1]
            del block_ids[unit_start : unit_end + 1]
            blocks[target:target] = unit_blocks
            block_words[target:target] = unit_words
            block_ids[target:target] = unit_ids
            changed = True
            continue

        # Move downward if a later located block in the same column belongs above this unit.
        down_j = next(
            (
                j
                for j in range(len(blocks) - 1, unit_end, -1)
                if bboxes[j] is not None
                and _same_column(ub, bboxes[j])  # type: ignore[arg-type]
                and bboxes[j][3] <= ub[1] + 6.0  # type: ignore[index]
            ),
            None,
        )
        if down_j is not None:
            unit_len = unit_end - unit_start + 1
            unit_blocks = blocks[unit_start : unit_end + 1]
            unit_words = block_words[unit_start : unit_end + 1]
            unit_ids = block_ids[unit_start : unit_end + 1]
            del blocks[unit_start : unit_end + 1]
            del block_words[unit_start : unit_end + 1]
            del block_ids[unit_start : unit_end + 1]
            insert_at = down_j + 1 - unit_len
            blocks[insert_at:insert_at] = unit_blocks
            block_words[insert_at:insert_at] = unit_words
            block_ids[insert_at:insert_at] = unit_ids
            changed = True

    return blocks, block_words, changed


def reconcile_vision_callouts(
    md_text: str,
    admonition_specs: list[tuple[str, str, str]] | None = None,
    *,
    is_original: bool = True,
    page_rows: list[tuple[float, float, float, float, str]] | None = None,
) -> str:
    """Deduplicate Vision plain+blockquote callout echoes, enforce icon labels, and wrap missed icon callouts."""
    if not md_text or not md_text.strip():
        return md_text
    blocks = _split_md_blocks(md_text)
    if not blocks:
        return md_text
    block_words = [_md_alpha_words(b[1]) for b in blocks]
    changed = False

    while True:
        found_dup = False
        for qi, (qkind, qraw) in enumerate(blocks):
            if qkind != "quote":
                continue
            bq_words = _quote_body_words(qraw)
            if len(bq_words) < 8:
                continue
            bq_4grams = {tuple(bq_words[k : k + 4]) for k in range(len(bq_words) - 3)}
            best_span: tuple[float, int, int] | None = None
            n_b = len(blocks)
            for s in range(n_b):
                if s == qi or blocks[s][0] in ("quote", "code"):
                    continue
                acc_words: list[str] = []
                for e in range(s, min(n_b, s + 6)):
                    if e == qi or blocks[e][0] in ("quote", "code") or "[[FIGURE" in blocks[e][1]:
                        break
                    acc_words.extend(block_words[e])
                    if len(acc_words) < max(8, int(len(bq_words) * 0.55)):
                        continue
                    if len(acc_words) > int(len(bq_words) * 1.45):
                        break
                    run_4grams = [tuple(acc_words[k : k + 4]) for k in range(len(acc_words) - 3)]
                    if not run_4grams:
                        continue
                    hits = sum(1 for ng in run_4grams if ng in bq_4grams)
                    if hits >= 4:
                        prec = hits / len(run_4grams)
                        rec = hits / max(1, len(bq_4grams))
                        if prec >= 0.65 and rec >= 0.60:
                            score = prec + rec - 0.01 * (e - s)
                            if best_span is None or score > best_span[0]:
                                best_span = (score, s, e)
            if best_span is not None:
                _sc, s, e = best_span
                if s > 0 and s - 1 != qi and (
                    blocks[s - 1][0] == "heading"
                    or (blocks[s - 1][0] == "other" and "\n" not in blocks[s - 1][1].strip() and len(blocks[s - 1][1].strip()) <= 95)
                ):
                    h_words = block_words[s - 1]
                    if h_words and all(w in bq_words[:20] for w in h_words):
                        s -= 1
                if s < qi:
                    blocks = blocks[:s] + [("quote", qraw)] + blocks[e + 1 : qi] + blocks[qi + 1 :]
                    block_words = block_words[:s] + [block_words[qi]] + block_words[e + 1 : qi] + block_words[qi + 1 :]
                else:
                    blocks = blocks[:s] + blocks[e + 1 :]
                    block_words = block_words[:s] + block_words[e + 1 :]
                changed = True
                found_dup = True
                break
        if not found_dup:
            break

    if is_original and admonition_specs:
        for label, _lead, full_text in admonition_specs:
            spec_words = _md_alpha_words(full_text)
            if len(spec_words) < 5:
                continue
            spec_set = set(spec_words)
            spec_4grams = {tuple(spec_words[k : k + 4]) for k in range(max(0, len(spec_words) - 3))}
            matched_qi: int | None = None
            for qi, (qkind, qraw) in enumerate(blocks):
                if qkind != "quote":
                    continue
                qw = _quote_body_words(qraw)
                if not qw:
                    continue
                if spec_4grams and len(qw) >= 4:
                    q4 = [tuple(qw[k : k + 4]) for k in range(len(qw) - 3)]
                    hits = sum(1 for ng in q4 if ng in spec_4grams)
                    if hits >= 3 and (hits / len(spec_4grams)) >= 0.40:
                        matched_qi = qi
                        break
                elif len(spec_words) < 10:
                    qw_set = set(qw)
                    if (sum(1 for w in spec_set if w in qw_set) / max(1, len(spec_set))) >= 0.70:
                        matched_qi = qi
                        break
            if matched_qi is not None:
                fixed_q = _ensure_quote_label(blocks[matched_qi][1], label)
                if fixed_q != blocks[matched_qi][1]:
                    blocks[matched_qi] = ("quote", fixed_q)
                    block_words[matched_qi] = _md_alpha_words(fixed_q)
                    changed = True
                continue

            best_wrap: tuple[float, int, int] | None = None
            n_b = len(blocks)
            for s in range(n_b):
                if blocks[s][0] in ("quote", "code"):
                    continue
                acc_words: list[str] = []
                acc_set: set[str] = set()
                for e in range(s, min(n_b, s + 6)):
                    if blocks[e][0] in ("quote", "code") or "[[FIGURE" in blocks[e][1]:
                        break
                    ew = block_words[e]
                    acc_words.extend(ew)
                    acc_set.update(ew)
                    if len(acc_words) > max(12, int(len(spec_words) * 1.45)):
                        break
                    if spec_4grams and len(acc_words) >= 6:
                        r4 = [tuple(acc_words[k : k + 4]) for k in range(len(acc_words) - 3)]
                        hits = sum(1 for ng in r4 if ng in spec_4grams)
                        if hits >= 3:
                            prec = hits / len(r4)
                            rec = hits / len(spec_4grams)
                            if prec >= 0.55 and rec >= 0.50:
                                score = prec + rec - 0.01 * (e - s)
                                if best_wrap is None or score > best_wrap[0]:
                                    best_wrap = (score, s, e)
                    elif len(spec_words) < 10 and len(acc_words) >= max(4, int(len(spec_words) * 0.65)):
                        ov = sum(1 for w in spec_set if w in acc_set) / max(1, len(spec_set))
                        if ov >= 0.75:
                            score = ov - 0.01 * (e - s)
                            if best_wrap is None or score > best_wrap[0]:
                                best_wrap = (score, s, e)
            if best_wrap is not None:
                _sc, s, e = best_wrap
                wrapped_q = _wrap_blocks_as_callout(blocks[s : e + 1], label)
                blocks = blocks[:s] + [("quote", wrapped_q)] + blocks[e + 1 :]
                block_words = block_words[:s] + [_md_alpha_words(wrapped_q)] + block_words[e + 1 :]
                changed = True

    if is_original and page_rows:
        blocks, block_words, order_changed = _restore_vision_callout_order(blocks, block_words, page_rows)
        if order_changed:
            changed = True

    blocks, json_changed = _fence_unwrapped_json_blocks(blocks)
    if json_changed:
        changed = True

    return "\n\n".join(btxt for _bk, btxt in blocks) if changed else md_text
