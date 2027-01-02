"""Per-book PDF layout profiler: statistical margins, typography, recurring icons, and code-language priors."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import logging
import re
import weakref
from collections import Counter
from dataclasses import dataclass, field

import numpy as np
import pymupdf

from config import PDF_RENDER_DPI, LLMConfig
from llm import llm_classify_conventions_page_async
from models import atomic_write_json, read_json_dict
from pdf_code import infer_book_code_languages
from storage import book_profile_path, cache_write_lock, get_cached_pdf_doc, pdf_doc_lock
from structured_pages import (
    TEXT_ONLY_DICT_FLAGS,
    PageSpan,
    collect_page_spans,
    is_visible_drawing,
    iter_horizontal_rule_rects,
)

logger = logging.getLogger(__name__)

PROFILE_VERSION = 1
_PROFILE_CACHE_MAX = 32
_profile_cache: dict[str, BookProfile] = {}
_conventions_locks: weakref.WeakValueDictionary[tuple[int, str], asyncio.Lock] = weakref.WeakValueDictionary()


def _get_conventions_lock(book_id: str) -> asyncio.Lock:
    """Return a per-(event-loop, book_id) lock to serialize one-shot conventions Vision verification."""
    key = (id(asyncio.get_running_loop()), book_id)
    lock = _conventions_locks.get(key)
    if lock is None:
        lock = asyncio.Lock()
        _conventions_locks[key] = lock
    return lock

MONO_FONT_KEYWORDS = (
    "mono", "courier", "consola", "menlo", "fira", "jetbrains", "inconsolata",
    "sourcecode", "code", "ocr", "typewriter", "fixed", "hack", "iosevka", "andale",
    "cmtt", "lmtt", "ectt", "txtt", "pxtt", "advtt", "bchtt", "pcrr", "pcrb", "pcro",
    "prestige", "lettergothic", "monaco", "cascadia", "pragmata", "anonymous",
)

_MARGIN_PAGE_NUM = r"(?:[A-Z]{1,3}-\d{1,4}|\d{1,4}|[ivxlcdm]{1,7})"
PAGE_NUM_ONLY_RE = re.compile(rf"^(?:[-–—]\s*)?{_MARGIN_PAGE_NUM}(?:\s*[-–—])?$", re.IGNORECASE)
PIPE_RUNNING_MARGIN_RE = re.compile(
    rf"^(?:{_MARGIN_PAGE_NUM}\s*[|¦│•·]\s*\S.*|\S.*\s*[|¦│•·]\s*{_MARGIN_PAGE_NUM})$",
    re.IGNORECASE,
)
RUNNING_MARGIN_NUM_RE = re.compile(
    rf"^(?:{_MARGIN_PAGE_NUM}\s+\S.*|\S.*\s+{_MARGIN_PAGE_NUM})$",
    re.IGNORECASE,
)
_GLUED_ALPHA_WORD_RE = re.compile(r"[A-Za-z]{26,}")
_CONV_WARNING_RE = re.compile(r"\b(?:warning|caution|danger|pitfall|alert|watch\s+out)\b", re.IGNORECASE)
_CONV_TIP_RE = re.compile(r"\b(?:tip|suggestion|hint|best\s+practice|recommendation)\b", re.IGNORECASE)
_CONV_NOTE_RE = re.compile(r"\b(?:note|important|remark|info|information)\b", re.IGNORECASE)


def is_mono_font(font: str, flags: int) -> bool:
    if flags & 8:
        return True
    fl = font.lower()
    return any(kw in fl for kw in MONO_FONT_KEYWORDS)


ADMONITION_BADGE_LABELS = frozenset({"note", "tip", "warning", "caution", "important"})


def is_left_of_icon(rect: pymupdf.Rect, x1: float, y0: float, y1: float) -> bool:
    """Return True if a text box sits immediately left of a candidate margin icon."""
    return x1 <= rect.x0 + 2.0 and y1 >= rect.y0 - 4.0 and y0 <= rect.y1 + 4.0


def is_right_of_icon(
    rect: pymupdf.Rect,
    x0: float,
    y0: float,
    y1: float,
    *,
    max_y1: float | None = None,
) -> bool:
    """Return True if a text box sits immediately right of a candidate margin icon."""
    upper_y = rect.y1 + 20.0 if max_y1 is None else min(rect.y1 + 20.0, max_y1)
    return (
        (rect.x1 - 8.0) <= x0 <= (rect.x1 + 96.0)
        and x0 >= rect.x0 + rect.width * 0.50
        and y1 >= rect.y0 - 12.0
        and y0 <= upper_y
    )


def extract_badge_label_from_spans(spans: list[PageSpan], rect: pymupdf.Rect) -> str:
    """Extract an explicit Note/Tip/Warning/Caution/Important label from already-extracted page spans."""
    pad_rect = rect + (-2, -2, 2, 2)
    parts: list[str] = []
    for sp in spans:
        cx = (sp[0] + sp[2]) * 0.5
        cy = (sp[1] + sp[3]) * 0.5
        if pad_rect.x0 <= cx <= pad_rect.x1 and pad_rect.y0 <= cy <= pad_rect.y1:
            txt = sp[4].strip()
            if txt:
                parts.append(txt)
    if not parts:
        return ""
    norm = "".join(parts).replace(" ", "").rstrip(":!").lower()
    return norm.title() if norm in ADMONITION_BADGE_LABELS else ""


def iter_page_image_rects(
    page: pymupdf.Page,
    *,
    raw_images: list | None = None,
    min_px: int = 20,
) -> list[tuple[pymupdf.Rect, int, int, int]]:
    """Return (clipped_rect, xref_or_0, nat_w, nat_h) for painted images with ZERO pixel decoding.

    Uses `page.get_image_info()` with `hashes=False, xrefs=False` (~0.04 ms/page vs ~150 ms/page for
    `xrefs=True` / `get_image_rects`, which decode every image to a Pixmap and MD5-hash every pixel).
    """
    imgs = page.get_images(full=True) if raw_images is None else raw_images
    if not imgs:
        return []
    # Map unique (width, height) -> xref from PDF metadata alone (0 pixel decoding) for fast icon matching.
    smasks = {int(info[1]) for info in imgs if len(info) > 1 and int(info[1] or 0) > 0}
    dims_to_xref: dict[tuple[int, int], int] = {}
    for info in imgs:
        xr = int(info[0])
        if xr in smasks or len(info) <= 3:
            continue
        key = (int(info[2]), int(info[3]))
        dims_to_xref[key] = 0 if key in dims_to_xref else xr

    pr = page.rect
    out: list[tuple[pymupdf.Rect, int, int, int]] = []
    try:
        painted = page.get_image_info()
    except Exception:
        return out
    for info in painted:
        iw = int(info.get("width") or 0)
        ih = int(info.get("height") or 0)
        if iw < min_px or ih < min_px:
            continue
        vis = pymupdf.Rect(info["bbox"]) & pr
        if not vis.is_empty and vis.width >= 16.0 and vis.height >= 16.0:
            out.append((vis, dims_to_xref.get((iw, ih), 0), iw, ih))
    return out


def effective_dark_pill_rect(d: dict, page_rect: pymupdf.Rect) -> pymupdf.Rect | None:
    """Return the visual Rect of a dark filled box or thick horizontal stroke (e.g. InDesign paragraph-rule pill)."""
    dr = d.get("rect")
    if dr is None:
        return None
    fill = d.get("fill")
    if fill is not None and all(float(c) <= 0.35 for c in fill):
        return pymupdf.Rect(dr) & page_rect
    color = d.get("color")
    stroke_w = float(d.get("width") or 0.0)
    if color is not None and stroke_w >= 7.0 and dr.height <= 3.0 and all(float(c) <= 0.35 for c in color):
        half_w = stroke_w * 0.5
        return pymupdf.Rect(dr.x0, dr.y0 - half_w, dr.x1, dr.y1 + half_w) & page_rect
    return None


def strip_invisible_spans(
    page: pymupdf.Page,
    text_dict: dict,
    *,
    drawings: list[dict] | None = None,
    raw_images: list | None = None,
) -> dict:
    """Remove invisible/hidden PDF spans (render_mode=3/opacity=0, tiny <2.2pt anchors, white-on-white text)."""
    blocks = text_dict.get("blocks")
    if not blocks:
        return text_dict

    has_visible = False
    has_near_white = False
    needs_filter = False
    for blk in blocks:
        if blk.get("type") != 0:
            continue
        for ln in blk.get("lines") or ():
            for sp in ln.get("spans") or ():
                txt = str(sp.get("text") or "")
                if not txt:
                    needs_filter = True
                    continue
                if not txt.strip():
                    continue
                alpha = int(sp.get("alpha", 255))
                sz = float(sp.get("size") or 10.0)
                sb = sp.get("bbox")
                if alpha <= 8 or sz < 2.2 or (sb and ((float(sb[2]) - float(sb[0])) < 0.5 or (float(sb[3]) - float(sb[1])) < 0.5)):
                    needs_filter = True
                else:
                    has_visible = True
                    c = int(sp.get("color", 0))
                    if ((c >> 16) & 255) >= 245 and ((c >> 8) & 255) >= 245 and (c & 255) >= 245:
                        has_near_white = True
                        needs_filter = True

    if not needs_filter:
        return text_dict

    dark_bg_rects: list[pymupdf.Rect] | None = None
    if has_near_white:
        dark_bg_rects = []
        try:
            src_draws = page.get_drawings() if drawings is None else drawings
            for d in src_draws:
                fill = d.get("fill")
                r = d.get("rect")
                if r is not None and fill is not None and any(float(ch) < 0.92 for ch in fill):
                    dark_bg_rects.append(r)
                else:
                    stroke_r = effective_dark_pill_rect(d, page.rect)
                    if stroke_r is not None:
                        dark_bg_rects.append(stroke_r)
        except Exception:
            pass
        try:
            src_imgs = page.get_images(full=True) if raw_images is None else raw_images
            if src_imgs:
                for info in page.get_image_info():
                    dark_bg_rects.append(pymupdf.Rect(info["bbox"]))
        except Exception:
            pass

    for blk in blocks:
        if blk.get("type") != 0:
            continue
        for ln in blk.get("lines") or ():
            spans = ln.get("spans")
            if not spans:
                continue
            kept: list[dict] = []
            for sp in spans:
                txt = str(sp.get("text") or "")
                if not txt:
                    continue
                if txt.strip():
                    alpha = int(sp.get("alpha", 255))
                    if has_visible and alpha <= 8:
                        continue
                    sz = float(sp.get("size") or 10.0)
                    if sz < 2.2:
                        continue
                    sb = sp.get("bbox")
                    if sb and ((float(sb[2]) - float(sb[0])) < 0.5 or (float(sb[3]) - float(sb[1])) < 0.5):
                        continue
                    if dark_bg_rects is not None:
                        c = int(sp.get("color", 0))
                        if ((c >> 16) & 255) >= 245 and ((c >> 8) & 255) >= 245 and (c & 255) >= 245:
                            if sb:
                                cx = (float(sb[0]) + float(sb[2])) * 0.5
                                cy = (float(sb[1]) + float(sb[3])) * 0.5
                                on_dark_bg = any(
                                    r.x0 - 2.0 <= cx <= r.x1 + 2.0 and r.y0 - 2.0 <= cy <= r.y1 + 2.0
                                    for r in dark_bg_rects
                                )
                                if not on_dark_bg:
                                    continue
                kept.append(sp)
            ln["spans"] = kept
    return text_dict


def get_clean_text_dict(
    page: pymupdf.Page,
    *,
    drawings: list[dict] | None = None,
    raw_images: list | None = None,
) -> dict:
    """Prefer TEXT_INHIBIT_SPACES when the PDF has real spaces, avoiding fake kerning splits & image decoding."""
    inhibit = strip_invisible_spans(
        page,
        page.get_text("dict", sort=True, flags=TEXT_ONLY_DICT_FLAGS | pymupdf.TEXT_INHIBIT_SPACES),
        drawings=drawings,
        raw_images=raw_images,
    )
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
    if non_ws == 0:
        return inhibit
    spaces = joined.count(" ")
    if not _GLUED_ALPHA_WORD_RE.search(joined) and (non_ws < 40 or (spaces / non_ws) >= 0.08):
        return inhibit
    return strip_invisible_spans(
        page,
        page.get_text("dict", sort=True, flags=TEXT_ONLY_DICT_FLAGS),
        drawings=drawings,
        raw_images=raw_images,
    )


def group_spans_into_rows(
    spans: list[PageSpan] | None,
    *,
    out_seg_lens: list[int] | None = None,
) -> list[tuple[float, float, float, float, str, float, bool]]:
    """Group page spans into coarse visual rows (x0, y0, x1, y1, text, max_size, all_bold)."""
    rows: list[tuple[float, float, float, float, str, float, bool]] = []
    if not spans:
        return rows
    sorted_spans = sorted((s for s in spans if s[4].strip()), key=lambda s: ((s[1] + s[3]) * 0.5, s[0]))
    buckets: list[list[PageSpan]] = []
    bucket_ysum = 0.0
    bucket_cnt = 0
    for sp in sorted_spans:
        ym = (sp[1] + sp[3]) * 0.5
        if buckets:
            prev_ym = bucket_ysum / bucket_cnt
            tol = max(3.0, min(6.5, sp[5] * 0.45))
            if abs(ym - prev_ym) <= tol:
                buckets[-1].append(sp)
                bucket_ysum += ym
                bucket_cnt += 1
                continue
        buckets.append([sp])
        bucket_ysum = ym
        bucket_cnt = 1

    for grp in buckets:
        grp.sort(key=lambda s: s[0])
        rx0 = min(s[0] for s in grp)
        ry0 = min(s[1] for s in grp)
        rx1 = max(s[2] for s in grp)
        ry1 = max(s[3] for s in grp)
        rsz = max(float(s[5]) for s in grp)
        rbold = all(bool(s[6]) for s in grp)
        parts: list[str] = []
        max_seg = 0
        cur_seg = 0
        prev_x1: float | None = None
        for s in grp:
            st = s[4].strip()
            parts.append(st)
            if prev_x1 is not None and (s[0] - prev_x1) > max(8.0, s[5] * 1.15):
                if cur_seg > max_seg:
                    max_seg = cur_seg
                cur_seg = len(st)
            else:
                cur_seg = (cur_seg + 1 + len(st)) if cur_seg else len(st)
            prev_x1 = max(prev_x1, s[2]) if prev_x1 is not None else s[2]
        if cur_seg > max_seg:
            max_seg = cur_seg
        rows.append((rx0, ry0, rx1, ry1, " ".join(parts), rsz, rbold))
        if out_seg_lens is not None:
            out_seg_lens.append(max_seg)
    return rows


def detect_pdf_margin_rules(
    drawings: list[dict],
    row_bounds: list[tuple[float, float, str, float]],
    pw: float,
    ph: float,
    body_size: float,
) -> tuple[float | None, float | None]:
    """Detect wide horizontal header/footer rules in outer margins (e.g. O'Reilly '68 | Chapter 5: Runners')."""
    top_rule_y: float | None = None
    bot_rule_y: float | None = None
    for rx0, ry0, rx1, ry1 in iter_horizontal_rule_rects(drawings, pw, ph, max_height=3.0):
        if (rx1 - rx0) < pw * 0.45:
            continue
        ry = (ry0 + ry1) * 0.5
        if 0.02 * ph <= ry <= 0.16 * ph:
            above = [r for r in row_bounds if r[1] <= ry + 3.0]
            if 1 <= len(above) <= 2 and all(len(r[2]) <= 95 and r[3] <= body_size * 1.2 for r in above):
                if top_rule_y is None or ry > top_rule_y:
                    top_rule_y = ry
        elif 0.78 * ph <= ry <= 0.97 * ph:
            below = [r for r in row_bounds if r[0] >= ry - 3.0]
            if 1 <= len(below) <= 2 and all(
                len(r[2]) <= 95
                and r[3] <= body_size * 1.2
                and not (len(r[2]) >= 45 and r[2].rstrip().endswith("."))
                for r in below
            ):
                if bot_rule_y is None or ry < bot_rule_y:
                    bot_rule_y = ry
    return top_rule_y, bot_rule_y


def is_running_margin_row(
    plain: str,
    ry0: float,
    ry1: float,
    ph: float,
    *,
    is_first: bool,
    is_last: bool,
    gap_to_body: float,
    max_sz: float,
    body_sz: float,
    all_italic: bool,
    top_rule_y: float | None,
    bot_rule_y: float | None,
    learned_band: MarginBand | None = None,
) -> bool:
    """Return True if a top/bottom margin row is a running page header, footer, or standalone page number."""
    if not plain or len(plain) > 105:
        return False
    y_mid = (ry0 + ry1) * 0.5
    above_top_rule = top_rule_y is not None and ry1 <= top_rule_y + 3.0
    below_bot_rule = bot_rule_y is not None and ry0 >= bot_rule_y - 3.0
    has_margin_num = bool(RUNNING_MARGIN_NUM_RE.match(plain))
    if learned_band is not None:
        band_separated = gap_to_body >= body_sz * 0.70 or has_margin_num or PAGE_NUM_ONLY_RE.match(plain) or PIPE_RUNNING_MARGIN_RE.match(plain)
        if learned_band.top_cutoff_frac > 0.0 and y_mid <= learned_band.top_cutoff_frac * ph:
            if (above_top_rule or (top_rule_y is None and band_separated)) and max_sz <= body_sz * 1.25 and not (len(plain) >= 55 and plain.rstrip().endswith(".")):
                return True
        if learned_band.bottom_cutoff_frac < 1.0 and y_mid >= learned_band.bottom_cutoff_frac * ph:
            if (below_bot_rule or (bot_rule_y is None and band_separated)) and max_sz <= body_sz * 1.25 and not (len(plain) >= 55 and plain.rstrip().endswith(".")):
                return True
    has_learned_top = learned_band is not None and learned_band.top_cutoff_frac > 0.0
    has_learned_bot = learned_band is not None and learned_band.bottom_cutoff_frac < 1.0
    in_top = above_top_rule or (
        top_rule_y is None and (y_mid < ph * 0.145 if is_first else (not has_learned_top and y_mid < ph * 0.105))
    )
    in_bot = below_bot_rule or (
        bot_rule_y is None and (y_mid > ph * 0.82 if is_last else (not has_learned_bot and y_mid > ph * 0.88))
    )
    if not (in_top or in_bot):
        return False
    if PAGE_NUM_ONLY_RE.match(plain) or PIPE_RUNNING_MARGIN_RE.match(plain):
        return True
    if above_top_rule or below_bot_rule:
        return len(plain) <= 95 and max_sz <= body_sz * 1.2 and not (len(plain) >= 45 and plain.rstrip().endswith("."))
    looks_like_running = (
        has_margin_num
        or max_sz <= body_sz * 0.94
        or (plain == plain.upper() and any(ch.isalpha() for ch in plain))
        or (all_italic and len(plain) <= 55)
    )
    max_hdr_sz = body_sz * (1.25 if has_margin_num else 1.05)
    return (
        gap_to_body >= body_sz * 0.85
        and len(plain) <= 85
        and max_sz <= max_hdr_sz
        and looks_like_running
        and not (len(plain) >= 30 and plain.rstrip().endswith("."))
    )


def classify_conventions_label(text: str) -> str | None:
    if _CONV_WARNING_RE.search(text):
        return "Warning"
    if _CONV_TIP_RE.search(text):
        return "Tip"
    if _CONV_NOTE_RE.search(text):
        return "Note"
    return None


def icon_visual_fingerprint(
    page: pymupdf.Page,
    rect: pymupdf.Rect,
    *,
    include_thumb: bool = False,
) -> tuple[bytes, tuple[float, float, float] | None, str, float, str]:
    """Compute (64B ink-density sig, mean chromatic RGB, color_hint, aspect, optional tiny PNG b64)."""
    pix = page.get_pixmap(dpi=72, clip=rect, alpha=False)
    arr = np.frombuffer(pix.samples_mv, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)[:, :, :3]
    ink_mask = np.any(arr < 225, axis=2)
    color_hint = "Note"
    rgb_mean: tuple[float, float, float] | None = None
    if np.any(ink_mask):
        ink = arr[ink_mask]
        sat = ink.max(axis=1).astype(np.int16) - ink.min(axis=1).astype(np.int16)
        colored = ink[sat >= 28]
        if colored.shape[0] >= 12:
            r_m = float(colored[:, 0].mean())
            g_m = float(colored[:, 1].mean())
            b_m = float(colored[:, 2].mean())
            rgb_mean = (r_m, g_m, b_m)
            if r_m >= 145.0 and (r_m - b_m) >= 50.0 and r_m >= g_m * 1.08:
                color_hint = "Warning"
            elif g_m >= 105.0 and (g_m - r_m) >= 22.0 and (g_m - b_m) >= 18.0:
                color_hint = "Tip"
    dark = 255.0 - arr.mean(axis=2)
    ink_ys, ink_xs = np.where(ink_mask)
    if ink_ys.size >= 8:
        dark = dark[int(ink_ys.min()) : int(ink_ys.max()) + 1, int(ink_xs.min()) : int(ink_xs.max()) + 1]
    gh, gw = dark.shape
    aspect = gw / max(1.0, float(gh))
    y_edges = np.linspace(0, gh, 9).astype(int)
    x_edges = np.linspace(0, gw, 9).astype(int)
    cells = np.empty(64, dtype=np.uint8)
    k = 0
    for yi in range(8):
        y0i, y1i = int(y_edges[yi]), max(int(y_edges[yi]) + 1, int(y_edges[yi + 1]))
        for xi in range(8):
            x0i, x1i = int(x_edges[xi]), max(int(x_edges[xi]) + 1, int(x_edges[xi + 1]))
            cells[k] = max(0, min(255, int(dark[y0i:y1i, x0i:x1i].mean())))
            k += 1
    thumb_b64 = ""
    if include_thumb:
        try:
            if max(pix.width, pix.height) <= 48:
                thumb_png = pix.tobytes("png")
            else:
                step = max(2, (max(pix.width, pix.height) + 43) // 44)
                small = np.ascontiguousarray(arr[::step, ::step, :3])
                sh, sw = small.shape[:2]
                thumb_png = pymupdf.Pixmap(pymupdf.csRGB, sw, sh, small.tobytes(), False).tobytes("png")
            thumb_b64 = base64.b64encode(thumb_png).decode("ascii")
        except Exception:
            thumb_b64 = ""
    return cells.tobytes(), rgb_mean, color_hint, aspect, thumb_b64


def is_small_icon_rect(rr: pymupdf.Rect, max_x1: float) -> bool:
    """Return True if `rr` fits standard square margin icons (16..104pt) or horizontal pill badges (18..104 x 7.5..16pt)."""
    return (
        16.0 <= rr.width <= 104.0
        and rr.x1 <= max_x1
        and ((16.0 <= rr.height <= 104.0) or (rr.width >= 18.0 and 7.5 <= rr.height < 16.0))
    )


def extract_small_icon_candidates(
    page: pymupdf.Page,
    *,
    drawings: list[dict] | None = None,
    max_x1_frac: float = 0.56,
) -> list[tuple[pymupdf.Rect, int]]:
    """Find small left-side raster and tightly-clustered vector icon candidates (16..104pt or pill badges) with zero pixel decoding."""
    pw, ph = max(1.0, page.rect.width), max(1.0, page.rect.height)
    max_x1 = pw * max_x1_frac
    cands: list[tuple[pymupdf.Rect, int]] = []
    large_rects: list[pymupdf.Rect] = []
    try:
        for rr, xr, _iw, _ih in iter_page_image_rects(page, min_px=12):
            if is_small_icon_rect(rr, max_x1):
                merged_r = False
                for ci, (cr, cxr) in enumerate(cands):
                    inter = rr & cr
                    if not inter.is_empty and inter.get_area() / min(max(1.0, rr.get_area()), max(1.0, cr.get_area())) >= 0.45:
                        cands[ci] = ((cr | rr) & page.rect, cxr or xr)
                        merged_r = True
                        break
                if not merged_r:
                    cands.append((rr, xr))
            elif (rr.width > 120.0 or rr.height > 120.0) and not (rr.width >= pw * 0.85 and rr.height >= ph * 0.85):
                large_rects.append(rr)
    except Exception:
        pass
    try:
        src_draws = page.get_drawings() if drawings is None else drawings
        for d in src_draws:
            dr = d.get("rect")
            if dr is None or not is_visible_drawing(d, pw, ph):
                continue
            if dr.width > 120.0 and dr.height > 24.0 and not (dr.width >= pw * 0.85 and dr.height >= ph * 0.85):
                large_rects.append(dr)
        # Cluster non-rule drawings across the whole page so frameless grids/diagrams
        # aren't sliced into "small icon" candidates on the left half.
        non_rule_draws = [
            d
            for d in src_draws
            if (dr := d.get("rect")) is not None
            and is_visible_drawing(d, pw, ph)
            and not (dr.width >= pw * 0.45 and dr.height <= 3.0)
            and not (dr.width >= pw * 0.85 and dr.height >= ph * 0.85)
        ]
        if non_rule_draws:
            for rc in page.cluster_drawings(drawings=non_rule_draws, x_tolerance=12, y_tolerance=12):
                rr = pymupdf.Rect(rc) & page.rect
                if (rr.width > 120.0 or rr.height > 120.0) and not (rr.width >= pw * 0.85 and rr.height >= ph * 0.85):
                    large_rects.append(rr)
        # Pre-filter strictly to small left-side drawings BEFORE clustering (avoids clustering complex diagrams/tables).
        v_draws = []
        for d in src_draws:
            dr = d.get("rect")
            if dr is None or not is_visible_drawing(d, pw, ph):
                continue
            pill_r = effective_dark_pill_rect(d, page.rect)
            if pill_r is not None and is_small_icon_rect(pill_r, max_x1) and dr.height <= 3.0:
                if not any(not (pill_r & cr).is_empty for cr, _cxr in cands):
                    cands.append((pill_r, 0))
                continue
            if dr.x1 <= max_x1 + 4.0 and dr.width <= 108.0 and dr.height <= 108.0:
                v_draws.append(d)
            elif d.get("fill") is not None:
                # Unpack small filled pill rects batched into a larger compound drawing.
                for it in d.get("items") or ():
                    if it and it[0] == "re" and len(it) >= 2:
                        rr = pymupdf.Rect(it[1]) & page.rect
                        if is_small_icon_rect(rr, max_x1):
                            if not any(not (rr & cr).is_empty for cr, _cxr in cands):
                                cands.append((rr, 0))
        if v_draws:
            for rc in page.cluster_drawings(drawings=v_draws, x_tolerance=10, y_tolerance=10):
                rr = pymupdf.Rect(rc) & page.rect
                if is_small_icon_rect(rr, max_x1):
                    merged_v = False
                    for ci, (cr, xr) in enumerate(cands):
                        if not (rr & cr).is_empty:
                            cands[ci] = ((cr | rr) & page.rect, xr)
                            merged_v = True
                            break
                    if not merged_v:
                        cands.append((rr, 0))
    except Exception:
        pass
    if large_rects:
        cands = [
            (cr, xr)
            for cr, xr in cands
            if not any(
                not (cr & lr).is_empty and (cr & lr).get_area() >= cr.get_area() * 0.25
                for lr in large_rects
            )
        ]
    cands.sort(key=lambda item: (item[0].y0, item[0].x0))
    return cands


def _icons_match_score(
    sig: bytes,
    rgb: tuple[float, float, float] | None,
    aspect: float,
    c_sig: bytes,
    c_rgb: tuple[float, float, float] | None,
    c_aspect: float,
) -> float:
    """Return cosine similarity in [0..1] if chromatic RGB + aspect gates pass, else -1.0."""
    if abs(aspect - c_aspect) > 0.40:
        return -1.0
    if rgb is not None and c_rgb is not None:
        rgb_dist = abs(rgb[0] - c_rgb[0]) + abs(rgb[1] - c_rgb[1]) + abs(rgb[2] - c_rgb[2])
        if rgb_dist > 85.0:
            return -1.0
    elif (rgb is None) != (c_rgb is None):
        return -1.0
    v1 = np.frombuffer(sig, dtype=np.uint8).astype(np.float32)
    v2 = np.frombuffer(c_sig, dtype=np.uint8).astype(np.float32)
    n1, n2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
    if n1 <= 1e-3 or n2 <= 1e-3:
        return -1.0
    cos_sim = float(np.dot(v1, v2) / (n1 * n2))
    min_sim = 0.78 if rgb is not None else 0.86
    return cos_sim if cos_sim >= min_sim else -1.0


@dataclass(slots=True)
class MarginBand:
    top_cutoff_frac: float = 0.0
    bottom_cutoff_frac: float = 1.0

    def to_dict(self) -> dict:
        return {
            "top_cutoff_frac": round(self.top_cutoff_frac, 4),
            "bottom_cutoff_frac": round(self.bottom_cutoff_frac, 4),
        }

    @classmethod
    def from_dict(cls, data: dict) -> MarginBand:
        return cls(
            top_cutoff_frac=float(data.get("top_cutoff_frac") or 0.0),
            bottom_cutoff_frac=float(data.get("bottom_cutoff_frac", 1.0)),
        )


@dataclass(slots=True)
class IconEntry:
    icon_id: str
    role: str  # "Note" | "Tip" | "Warning" | "Ignore"
    source: str  # "conventions" | "conventions-vision" | "recurring" | "user"
    xrefs: list[int] = field(default_factory=list)
    sig_b64: str = ""
    rgb: list[float] | None = None
    color_hint: str = "Note"
    aspect: float = 1.0
    occurrences: int = 1
    thumb_b64: str = ""
    _sig_cache: bytes | None = field(default=None, repr=False, compare=False)

    def sig_bytes(self) -> bytes:
        if self._sig_cache is None:
            self._sig_cache = base64.b64decode(self.sig_b64) if self.sig_b64 else b""
        return self._sig_cache

    def rgb_tuple(self) -> tuple[float, float, float] | None:
        if self.rgb and len(self.rgb) == 3:
            return (float(self.rgb[0]), float(self.rgb[1]), float(self.rgb[2]))
        return None

    def to_dict(self) -> dict:
        return {
            "icon_id": self.icon_id,
            "role": self.role,
            "source": self.source,
            "xrefs": self.xrefs,
            "sig_b64": self.sig_b64,
            "rgb": [round(c, 1) for c in self.rgb] if self.rgb else None,
            "color_hint": self.color_hint,
            "aspect": round(self.aspect, 3),
            "occurrences": self.occurrences,
            "thumb_b64": self.thumb_b64,
        }

    @classmethod
    def from_dict(cls, data: dict) -> IconEntry:
        raw_rgb = data.get("rgb")
        rgb = [float(c) for c in raw_rgb] if isinstance(raw_rgb, list) and len(raw_rgb) == 3 else None
        return cls(
            icon_id=str(data.get("icon_id") or ""),
            role=str(data.get("role") or "Note"),
            source=str(data.get("source") or "recurring"),
            xrefs=[int(x) for x in (data.get("xrefs") or ()) if int(x) > 0],
            sig_b64=str(data.get("sig_b64") or ""),
            rgb=rgb,
            color_hint=str(data.get("color_hint") or "Note"),
            aspect=float(data.get("aspect") or 1.0),
            occurrences=int(data.get("occurrences") or 1),
            thumb_b64=str(data.get("thumb_b64") or ""),
        )


@dataclass(slots=True)
class BookProfile:
    book_id: str
    page_count: int
    body_size: float = 10.5
    even_body_x0: float = 72.0
    odd_body_x0: float = 72.0
    even_margins: MarginBand = field(default_factory=MarginBand)
    odd_margins: MarginBand = field(default_factory=MarginBand)
    icons: list[IconEntry] = field(default_factory=list)
    conventions_pages: list[int] = field(default_factory=list)
    conventions_vision_checked: bool = False
    primary_code_langs: list[str] = field(default_factory=list)
    structured_pages: dict[str, list[int]] | None = None

    def margin_band_for(self, page_idx: int) -> MarginBand:
        return self.even_margins if (page_idx % 2 == 0) else self.odd_margins

    def body_x0_for(self, page_idx: int) -> float:
        return self.even_body_x0 if (page_idx % 2 == 0) else self.odd_body_x0

    def match_icon(
        self,
        page: pymupdf.Page,
        rect: pymupdf.Rect,
        xref: int = 0,
    ) -> tuple[IconEntry | None, str]:
        """Match a candidate icon against learned book icons via xref or RGB+aspect+cosine similarity."""
        if xref > 0:
            for entry in self.icons:
                if xref in entry.xrefs:
                    return entry, entry.color_hint
        try:
            sig, rgb_mean, color_hint, aspect, _thumb = icon_visual_fingerprint(page, rect)
        except Exception:
            return None, "Note"
        best_entry: IconEntry | None = None
        best_sim = -1.0
        for entry in self.icons:
            c_sig = entry.sig_bytes()
            if not c_sig:
                continue
            sim = _icons_match_score(sig, rgb_mean, aspect, c_sig, entry.rgb_tuple(), entry.aspect)
            if sim > best_sim:
                best_sim = sim
                best_entry = entry
        if best_entry is not None:
            if xref > 0 and xref not in best_entry.xrefs:
                best_entry.xrefs.append(xref)
            return best_entry, color_hint
        return None, color_hint

    def needs_conventions_vision(self) -> bool:
        """True if the book has a Conventions page with icons not yet confirmed deterministically or via Vision."""
        if not self.conventions_pages or self.conventions_vision_checked:
            return False
        if not self.icons:
            return True
        return any(ic.source == "recurring" for ic in self.icons)

    def to_dict(self) -> dict:
        return {
            "version": PROFILE_VERSION,
            "book_id": self.book_id,
            "page_count": self.page_count,
            "body_size": round(self.body_size, 2),
            "even_body_x0": round(self.even_body_x0, 1),
            "odd_body_x0": round(self.odd_body_x0, 1),
            "even_margins": self.even_margins.to_dict(),
            "odd_margins": self.odd_margins.to_dict(),
            "icons": [ic.to_dict() for ic in self.icons],
            "conventions_pages": self.conventions_pages,
            "conventions_vision_checked": self.conventions_vision_checked,
            "primary_code_langs": self.primary_code_langs,
            "structured_pages": self.structured_pages,
        }

    @classmethod
    def from_dict(cls, data: dict) -> BookProfile | None:
        if int(data.get("version") or 0) != PROFILE_VERSION:
            return None
        raw_sp = data.get("structured_pages")
        sp_clean: dict[str, list[int]] | None = None
        if isinstance(raw_sp, dict):
            sp_clean = {
                k: [int(p) for p in (raw_sp.get(k) or ())]
                for k in ("toc", "index", "glossary")
            }
        return cls(
            book_id=str(data.get("book_id") or ""),
            page_count=int(data.get("page_count") or 0),
            body_size=float(data.get("body_size") or 10.5),
            even_body_x0=float(data.get("even_body_x0") or 72.0),
            odd_body_x0=float(data.get("odd_body_x0") or 72.0),
            even_margins=MarginBand.from_dict(data.get("even_margins") or {}),
            odd_margins=MarginBand.from_dict(data.get("odd_margins") or {}),
            icons=[IconEntry.from_dict(ic) for ic in (data.get("icons") or ())],
            conventions_pages=[int(p) for p in (data.get("conventions_pages") or ())],
            conventions_vision_checked=bool(data.get("conventions_vision_checked", False)),
            primary_code_langs=[str(lang) for lang in (data.get("primary_code_langs") or ())],
            structured_pages=sp_clean,
        )


def _store_profile_in_mem(profile: BookProfile) -> None:
    if len(_profile_cache) >= _PROFILE_CACHE_MAX and profile.book_id not in _profile_cache:
        _profile_cache.pop(next(iter(_profile_cache)), None)
    _profile_cache[profile.book_id] = profile


def invalidate_book_profile(book_id: str) -> None:
    _profile_cache.pop(book_id, None)


def load_book_profile(book_id: str) -> BookProfile | None:
    cached = _profile_cache.get(book_id)
    if cached is not None:
        return cached
    raw = read_json_dict(book_profile_path(book_id))
    if raw is None:
        return None
    try:
        prof = BookProfile.from_dict(raw)
        if prof is not None:
            _store_profile_in_mem(prof)
        return prof
    except Exception:
        return None


def save_book_profile(profile: BookProfile) -> None:
    _store_profile_in_mem(profile)
    path = book_profile_path(profile.book_id)
    with cache_write_lock:
        atomic_write_json(path, profile.to_dict(), indent=2)


def _fit_margin_band(
    samples: list[tuple[list[tuple[float, float, str, float]], float | None, float | None, float]],
    body_size: float,
) -> MarginBand:
    """Statistically discover recurring running header/footer Y-bands from sampled pages of one parity."""
    n = len(samples)
    if n < 3:
        return MarginBand()

    def _looks_like_margin_text(
        txt: str,
        sz: float,
        gap_to_adj: float,
        outside_rule: bool,
    ) -> bool:
        if not txt or len(txt) > 105 or sz > body_size * 1.25:
            return False
        if PAGE_NUM_ONLY_RE.match(txt) or PIPE_RUNNING_MARGIN_RE.match(txt):
            return True
        if outside_rule:
            return len(txt) <= 95 and not (len(txt) >= 48 and txt.rstrip().endswith("."))
        if gap_to_adj < max(8.0, body_size * 0.90):
            return False
        has_num = bool(RUNNING_MARGIN_NUM_RE.match(txt))
        is_small_or_caps = sz <= body_size * 0.94 or (txt == txt.upper() and any(ch.isalpha() for ch in txt))
        return has_num or (is_small_or_caps and len(txt) <= 65)

    top_hits: list[tuple[float, float, str]] = []  # (y_mid_frac, y1_frac, text)
    bot_hits: list[tuple[float, float, str]] = []  # (y_mid_frac, y0_frac, text)
    top_rules: list[float] = []
    bot_rules: list[float] = []

    for rows, tr, br, ph in samples:
        if tr is not None:
            top_rules.append(tr / ph)
        if br is not None:
            bot_rules.append(br / ph)
        if not rows:
            continue
        first_y0, first_y1, first_txt, first_sz = rows[0]
        top_gap = (rows[1][0] - first_y1) if len(rows) >= 2 else 99.0
        above_tr = tr is not None and first_y1 <= tr + 3.0
        if (first_y0 + first_y1) * 0.5 < ph * 0.16 and _looks_like_margin_text(first_txt, first_sz, top_gap, above_tr):
            top_hits.append(((first_y0 + first_y1) * 0.5 / ph, first_y1 / ph, first_txt))
        last_y0, last_y1, last_txt, last_sz = rows[-1]
        bot_gap = (last_y0 - rows[-2][1]) if len(rows) >= 2 else 99.0
        below_br = br is not None and last_y0 >= br - 3.0
        if (last_y0 + last_y1) * 0.5 > ph * 0.78 and _looks_like_margin_text(last_txt, last_sz, bot_gap, below_br):
            bot_hits.append(((last_y0 + last_y1) * 0.5 / ph, last_y0 / ph, last_txt))

    min_count = max(3, int(n * 0.35))
    top_cutoff = 0.0
    if len(top_hits) >= min_count:
        buckets: Counter[int] = Counter(round(h[0] * 50) for h in top_hits)
        mode_b, cnt = buckets.most_common(1)[0]
        if cnt >= min_count:
            cluster = [h for h in top_hits if abs(round(h[0] * 50) - mode_b) <= 1]
            top_cutoff = max(h[1] for h in cluster) + 0.006
    if len(top_rules) >= min_count:
        r_med = sorted(top_rules)[len(top_rules) // 2]
        top_cutoff = max(top_cutoff, r_med + 0.004)

    bot_cutoff = 1.0
    if len(bot_hits) >= min_count:
        buckets = Counter(round(h[0] * 50) for h in bot_hits)
        mode_b, cnt = buckets.most_common(1)[0]
        if cnt >= min_count:
            cluster = [h for h in bot_hits if abs(round(h[0] * 50) - mode_b) <= 1]
            bot_cutoff = min(h[1] for h in cluster) - 0.006
    if len(bot_rules) >= min_count:
        r_med = sorted(bot_rules)[len(bot_rules) // 2]
        bot_cutoff = min(bot_cutoff, r_med - 0.004)

    # Guard against unrealistic cutoffs encroaching on body text.
    if top_cutoff > 0.175:
        top_cutoff = 0.0
    if bot_cutoff < 0.77:
        bot_cutoff = 1.0
    return MarginBand(
        top_cutoff_frac=top_cutoff,
        bottom_cutoff_frac=bot_cutoff,
    )


def _find_matching_icon(
    icons: list[IconEntry],
    xref: int,
    sig: bytes,
    rgb_mean: tuple[float, float, float] | None,
    aspect: float,
) -> IconEntry | None:
    """Find the first IconEntry in `icons` matching by PDF xref or visual fingerprint."""
    for ex in icons:
        if (xref > 0 and xref in ex.xrefs) or _icons_match_score(
            sig, rgb_mean, aspect, ex.sig_bytes(), ex.rgb_tuple(), ex.aspect
        ) >= 0.0:
            return ex
    return None


def _make_icon_entry(
    *,
    role: str,
    source: str,
    xref: int,
    sig: bytes,
    rgb_mean: tuple[float, float, float] | None,
    color_hint: str,
    aspect: float,
    thumb_b64: str,
) -> IconEntry:
    """Construct a canonical IconEntry with a deterministic content-based icon_id."""
    icon_id = "ic_" + hashlib.sha1(sig + (f"{rgb_mean}" if rgb_mean else "").encode()).hexdigest()[:8]
    return IconEntry(
        icon_id=icon_id,
        role=role,
        source=source,
        xrefs=[xref] if xref > 0 else [],
        sig_b64=base64.b64encode(sig).decode("ascii"),
        rgb=list(rgb_mean) if rgb_mean is not None else None,
        color_hint=color_hint,
        aspect=aspect,
        occurrences=1,
        thumb_b64=thumb_b64,
        _sig_cache=sig,
    )


def _scan_conventions_icons(
    doc: pymupdf.Document,
) -> tuple[list[IconEntry], list[int], dict[int, tuple[list[PageSpan], list]]]:
    """Scan front-matter Conventions pages and assign each explanation row strictly to its nearest icon."""
    learned: list[IconEntry] = []
    conv_pages: list[int] = []
    cached_rows: dict[int, tuple[list[PageSpan], list]] = {}
    scan_limit = min(45, len(doc))
    conv_anchor: int | None = None
    last_hit: int | None = None

    for p_idx in range(scan_limit):
        if last_hit is not None and p_idx > last_hit + 1:
            break
        p = doc[p_idx]
        lo_txt = (p.get_text("text") or "").lower()
        if "convention" in lo_txt or "icons used in this book" in lo_txt:
            conv_anchor = p_idx
        in_window = (
            "convention" in lo_txt
            or "this element signifies" in lo_txt
            or "this element indicates" in lo_txt
            or "this icon signifies" in lo_txt
            or "this icon indicates" in lo_txt
            or (conv_anchor is not None and p_idx <= conv_anchor + 2)
        )
        if not in_window or not any(kw in lo_txt for kw in ("note", "warning", "caution", "tip")):
            continue
        conv_pages.append(p_idx)
        p_spans = collect_page_spans(p)
        p_rows = group_spans_into_rows(p_spans)
        if not p_rows:
            continue
        cached_rows[p_idx] = (p_spans, p_rows)
        cands = extract_small_icon_candidates(p, max_x1_frac=0.48)
        if not cands:
            continue
        # Assign each explanatory text row strictly to its SINGLE nearest icon vertically so adjacent icons never mix!
        assigned_rows: dict[int, list[str]] = {ci: [] for ci in range(len(cands))}
        for row in p_rows:
            r_mid_y = (row[1] + row[3]) * 0.5
            best_ci: int | None = None
            best_dy = 999.0
            for ci, (g_rect, _xr) in enumerate(cands):
                if not is_right_of_icon(g_rect, row[0], row[1], row[3]):
                    continue
                dy = abs(r_mid_y - (g_rect.y0 + g_rect.y1) * 0.5)
                if dy < best_dy:
                    best_dy = dy
                    best_ci = ci
            if best_ci is not None:
                assigned_rows[best_ci].append(row[4])

        for ci, (g_rect, xref) in enumerate(cands):
            texts = assigned_rows[ci]
            if not texts:
                continue
            label = classify_conventions_label(" ".join(texts))
            if label is None:
                continue
            try:
                sig, rgb_mean, color_hint, aspect, thumb_b64 = icon_visual_fingerprint(p, g_rect, include_thumb=True)
            except Exception:
                continue
            # Merge with any existing identical icon entry
            matched_existing = _find_matching_icon(learned, xref, sig, rgb_mean, aspect)
            if matched_existing is not None:
                if xref > 0 and xref not in matched_existing.xrefs:
                    matched_existing.xrefs.append(xref)
                continue
            learned.append(
                _make_icon_entry(
                    role=label,
                    source="conventions",
                    xref=xref,
                    sig=sig,
                    rgb_mean=rgb_mean,
                    color_hint=color_hint,
                    aspect=aspect,
                    thumb_b64=thumb_b64,
                )
            )
            last_hit = p_idx
    return learned, conv_pages, cached_rows


def build_book_profile(
    doc: pymupdf.Document,
    book_id: str,
    *,
    title: str = "",
    toc_titles: list[str] = (),  # type: ignore[assignment]
    persist: bool = True,
) -> BookProfile:
    """Analyze a PDF once (~100-180ms) to learn margins, typography, recurring icons, and code languages."""
    n_pages = len(doc)
    learned_icons, conv_pages, conv_cached_rows = _scan_conventions_icons(doc)

    # Sample up to 16 evenly spaced body pages for typography/margins, plus up to 64 pages for recurring margin icons.
    if n_pages <= 18:
        sample_indices = list(range(min(1, n_pages), n_pages))
        icon_sample_indices = list(sample_indices)
    else:
        start = max(1, int(n_pages * 0.05))
        end = max(start + 1, int(n_pages * 0.94))
        step = max(1.0, (end - start) / 16.0)
        sample_indices = sorted({min(n_pages - 1, int(round(start + i * step))) for i in range(16)})
        icon_step = max(1.0, (end - start) / 64.0)
        icon_sample_indices = sorted({min(n_pages - 1, int(round(start + i * icon_step))) for i in range(64)})

    font_chars: Counter[float] = Counter()
    even_x0s: list[float] = []
    odd_x0s: list[float] = []
    even_margin_samples: list[tuple[list[tuple[float, float, str, float]], float | None, float | None, float]] = []
    odd_margin_samples: list[tuple[list[tuple[float, float, str, float]], float | None, float | None, float]] = []
    code_samples: list[list[str]] = []
    recurring_unseen: list[IconEntry] = []
    recurring_first_page: dict[str, int] = {}

    def _scan_page_recurring_icons(
        p: pymupdf.Page,
        p_idx: int,
        p_rows: list,
        p_spans: list[PageSpan],
        drawings: list[dict],
        cands: list[tuple[pymupdf.Rect, int]] | None = None,
    ) -> None:
        if cands is None:
            cands = extract_small_icon_candidates(p, drawings=drawings, max_x1_frac=0.52)
        for g_rect, xref in cands:
            has_left_txt = any(is_left_of_icon(g_rect, r[2], r[1], r[3]) for r in p_rows)
            has_right_txt = any(len(r[4]) >= 12 and is_right_of_icon(g_rect, r[0], r[1], r[3]) for r in p_rows)
            if has_left_txt or not has_right_txt:
                continue
            if xref > 0:
                matched_xref = next((ex for ex in learned_icons if xref in ex.xrefs), None) or next(
                    (ex for ex in recurring_unseen if xref in ex.xrefs), None
                )
                if matched_xref is not None:
                    matched_xref.occurrences += 1
                    continue
            try:
                sig, rgb_mean, color_hint, aspect, thumb_b64 = icon_visual_fingerprint(p, g_rect, include_thumb=True)
            except Exception:
                continue
            # Check if the badge itself contains an explicit label (e.g. "NOTE", "TIP", "WARNING")
            # before merging by visual fingerprint so distinct text badges don't collapse together.
            badge_lbl = extract_badge_label_from_spans(p_spans, g_rect)
            matched = _find_matching_icon(learned_icons, xref, sig, rgb_mean, aspect) or _find_matching_icon(
                recurring_unseen, xref, sig, rgb_mean, aspect
            )
            if matched is not None and (not badge_lbl or matched.role == badge_lbl):
                matched.occurrences += 1
                if xref > 0 and xref not in matched.xrefs:
                    matched.xrefs.append(xref)
                continue
            entry = _make_icon_entry(
                role=badge_lbl or color_hint,
                source="recurring-text" if badge_lbl else "recurring",
                xref=xref,
                sig=sig,
                rgb_mean=rgb_mean,
                color_hint=color_hint,
                aspect=aspect,
                thumb_b64=thumb_b64,
            )
            recurring_unseen.append(entry)
            recurring_first_page[entry.icon_id] = p_idx

    sample_set = set(sample_indices)
    for p_idx in icon_sample_indices:
        p = doc[p_idx]
        pw, ph = max(1.0, p.rect.width), max(1.0, p.rect.height)
        try:
            drawings = p.get_drawings()
        except Exception:
            drawings = []
        if p_idx not in sample_set:
            # Fast icon-only probe: skip text extraction unless a small left-side graphic candidate exists.
            probe_cands = extract_small_icon_candidates(p, drawings=drawings, max_x1_frac=0.52)
            if not probe_cands:
                continue
            cached = conv_cached_rows.get(p_idx)
            if cached is not None:
                p_spans, p_rows = cached
            else:
                p_spans = collect_page_spans(p)
                p_rows = group_spans_into_rows(p_spans)
            if p_rows:
                _scan_page_recurring_icons(p, p_idx, p_rows, p_spans, drawings, cands=probe_cands)
            continue

        td = p.get_text("dict", flags=TEXT_ONLY_DICT_FLAGS)
        spans = collect_page_spans(p, text_dict=td)
        if not spans:
            continue
        p_rows = group_spans_into_rows(spans)
        if not p_rows:
            continue

        # Collect typography + monospace code samples from raw text dict
        page_mono_runs: list[str] = []
        for blk in td.get("blocks") or ():
            if blk.get("type") != 0:
                continue
            for ln in blk.get("lines") or ():
                l_spans = ln.get("spans") or ()
                l_txt = "".join(str(sp.get("text") or "") for sp in l_spans).strip()
                if not l_txt:
                    continue
                mono_c = 0
                tot_c = 0
                for sp in l_spans:
                    st = str(sp.get("text") or "").strip()
                    if not st:
                        continue
                    fname = str(sp.get("font") or "")
                    fflags = int(sp.get("flags") or 0)
                    fsz = round(float(sp.get("size") or 10.0), 1)
                    is_m = is_mono_font(fname, fflags)
                    if is_m:
                        mono_c += len(st)
                    else:
                        font_chars[fsz] += len(st)
                    tot_c += len(st)
                if tot_c >= 4 and (mono_c / tot_c) >= 0.80:
                    page_mono_runs.append(l_txt)
                elif page_mono_runs:
                    if len(page_mono_runs) >= 2:
                        code_samples.append(page_mono_runs)
                    page_mono_runs = []
        if len(page_mono_runs) >= 2:
            code_samples.append(page_mono_runs)

        # Collect margin rule & outer-row stats per parity
        row_bounds = [(r[1], r[3], r[4].strip(), r[5]) for r in p_rows]
        est_sz = sorted(r[5] for r in p_rows)[len(p_rows) // 2]
        tr, br = detect_pdf_margin_rules(drawings, row_bounds, pw, ph, est_sz)
        bucket = even_margin_samples if (p_idx % 2 == 0) else odd_margin_samples
        bucket.append((row_bounds, tr, br, ph))

        # Collect body left margins (strictly inside middle 70% of page)
        x0_bucket = even_x0s if (p_idx % 2 == 0) else odd_x0s
        for r in p_rows:
            if 0.15 * ph <= r[1] <= 0.80 * ph and len(r[4]) >= 28:
                x0_bucket.append(r[0])

        # Cross-book recurring icon scan (catches repeating Note/Tip/Warning icons even without a Conventions page)
        _scan_page_recurring_icons(p, p_idx, p_rows, spans, drawings)

    # Promote icons that repeated >= 2 times across sampled pages (or explicit text-labeled margin badges on 1+ hit).
    for ic in recurring_unseen:
        if ic.occurrences >= 2 or ic.source == "recurring-text":
            learned_icons.append(ic)
            # If the book has no Conventions page and this icon has no text label, queue its sample page for 1-shot Vision classification.
            if ic.source == "recurring" and ic.icon_id in recurring_first_page:
                sp_idx = recurring_first_page[ic.icon_id]
                if sp_idx not in conv_pages and len(conv_pages) < 2:
                    conv_pages.append(sp_idx)

    body_size = font_chars.most_common(1)[0][0] if font_chars else 10.5
    even_x0s.sort()
    odd_x0s.sort()
    even_body_x0 = even_x0s[max(0, int(len(even_x0s) * 0.15))] if even_x0s else 72.0
    odd_body_x0 = odd_x0s[max(0, int(len(odd_x0s) * 0.15))] if odd_x0s else even_body_x0

    even_margins = _fit_margin_band(even_margin_samples, body_size)
    odd_margins = _fit_margin_band(odd_margin_samples, body_size)
    primary_langs = infer_book_code_languages(code_samples, title=title, toc_titles=list(toc_titles))

    profile = BookProfile(
        book_id=book_id,
        page_count=n_pages,
        body_size=body_size,
        even_body_x0=even_body_x0,
        odd_body_x0=odd_body_x0,
        even_margins=even_margins,
        odd_margins=odd_margins,
        icons=learned_icons,
        conventions_pages=conv_pages,
        conventions_vision_checked=False,
        primary_code_langs=primary_langs,
    )
    if persist:
        save_book_profile(profile)
    else:
        _store_profile_in_mem(profile)
    logger.info(
        "Built BookProfile for %s (%d pages): body=%.1fpt, icons=%d, langs=%s, even_m=(%.2f..%.2f), odd_m=(%.2f..%.2f)",
        book_id[:12],
        n_pages,
        body_size,
        len(learned_icons),
        primary_langs,
        even_margins.top_cutoff_frac,
        even_margins.bottom_cutoff_frac,
        odd_margins.top_cutoff_frac,
        odd_margins.bottom_cutoff_frac,
    )
    return profile


def get_or_build_book_profile(
    doc: pymupdf.Document,
    book_id: str,
    *,
    title: str = "",
    toc_titles: list[str] = (),  # type: ignore[assignment]
    persist: bool = True,
) -> BookProfile:
    prof = load_book_profile(book_id)
    if prof is not None and prof.page_count == len(doc):
        return prof
    return build_book_profile(doc, book_id, title=title, toc_titles=list(toc_titles), persist=persist)


def override_icon_role(book_id: str, icon_id: str, new_role: str) -> BookProfile | None:
    """Persist a user override ('Note'|'Tip'|'Warning'|'Ignore') for a learned icon in the BookProfile."""
    if new_role not in ("Note", "Tip", "Warning", "Ignore"):
        return None
    prof = load_book_profile(book_id)
    if prof is None:
        return None
    for ic in prof.icons:
        if ic.icon_id == icon_id:
            ic.role = new_role
            ic.source = "user"
            save_book_profile(prof)
            return prof
    return None


async def maybe_verify_conventions_with_vision_async(
    profile: BookProfile,
    pdf_bytes: bytes | None,
    *,
    llm_config: LLMConfig | None = None,
) -> BookProfile:
    """One-shot Vision verification on the Conventions page if icons remain ambiguous (cached permanently per book)."""
    if not profile.needs_conventions_vision():
        return profile

    cfg = llm_config or LLMConfig()
    async with _get_conventions_lock(profile.book_id):
        if not profile.needs_conventions_vision():
            return profile

        def _prepare_conv_pages() -> list[tuple[bytes, list[tuple[int, pymupdf.Rect, int, bytes, tuple[float, float, float] | None, str, float, str]], list[str]]]:
            jobs = []
            with pdf_doc_lock:
                doc = get_cached_pdf_doc(profile.book_id, pdf_bytes=pdf_bytes)
                if doc is None:
                    return jobs
                for p_idx in profile.conventions_pages[:2]:
                    if not (0 <= p_idx < len(doc)):
                        continue
                    p = doc[p_idx]
                    cands = extract_small_icon_candidates(p, max_x1_frac=0.48)
                    if not cands:
                        continue
                    ph = max(1.0, p.rect.height)
                    items = []
                    descs = []
                    for idx, (g_rect, xr) in enumerate(cands, start=1):
                        try:
                            sig, rgb_mean, chint, aspect, thumb_b64 = icon_visual_fingerprint(p, g_rect, include_thumb=True)
                        except Exception:
                            continue
                        pct = max(0, min(100, round(((g_rect.y0 + g_rect.y1) * 0.5) / ph * 100)))
                        items.append((idx, g_rect, xr, sig, rgb_mean, chint, aspect, thumb_b64))
                        descs.append(f"Icon {idx}: left margin, ~{pct}% down page")
                    if items:
                        jpg = p.get_pixmap(dpi=PDF_RENDER_DPI, alpha=False).tobytes("jpeg", jpg_quality=85)
                        jobs.append((jpg, items, descs))
            return jobs

        jobs = await asyncio.to_thread(_prepare_conv_pages)
        if not jobs:
            profile.conventions_vision_checked = True
            save_book_profile(profile)
            return profile

        try:
            for jpg, items, descs in jobs:
                roles = await llm_classify_conventions_page_async(jpg, descs, llm_config=cfg)
                for idx, _g_rect, xr, sig, rgb_mean, chint, aspect, thumb_b64 in items:
                    role = roles.get(idx)
                    if not role:
                        continue
                    matched = _find_matching_icon(profile.icons, xr, sig, rgb_mean, aspect)
                    if matched is not None:
                        if matched.source != "user":
                            matched.role = role
                            matched.source = "conventions-vision"
                        if xr > 0 and xr not in matched.xrefs:
                            matched.xrefs.append(xr)
                    elif role != "Ignore":
                        profile.icons.append(
                            _make_icon_entry(
                                role=role,
                                source="conventions-vision",
                                xref=xr,
                                sig=sig,
                                rgb_mean=rgb_mean,
                                color_hint=chint,
                                aspect=aspect,
                                thumb_b64=thumb_b64,
                            )
                        )
            profile.conventions_vision_checked = True
            save_book_profile(profile)
        except Exception as exc:
            logger.debug("Optional Vision conventions check skipped for %s: %s", profile.book_id[:12], exc)
            profile.conventions_vision_checked = True
            save_book_profile(profile)
        return profile
