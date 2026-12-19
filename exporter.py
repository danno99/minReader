"""Exporters for reading annotations (.md) and parsed books (.md / reflowable .epub)."""

from __future__ import annotations

import html
import io
import re

from bs4 import BeautifulSoup, NavigableString
from ebooklib import epub

from models import Book, Chapter
from storage import book_cover_path, is_safe_book_id

_WS_RE = re.compile(r"\s+")
_WORD_SPAN_RE = re.compile(r'<span class="w" id="w\d+-\d+">([^<]*)</span>')
_LI_BLOCK_TAGS = frozenset({"ul", "ol", "p", "pre", "blockquote"})

_EXPORT_EPUB_CSS = (
    "body{font-family:Georgia,serif;line-height:1.65;margin:1.2em;}"
    "h1,h2,h3,h4{font-family:sans-serif;line-height:1.25;margin-top:1.4em;}"
    "pre{background:#f4f4f5;padding:.8em 1em;border-radius:6px;overflow-x:auto;font-family:monospace;font-size:.86em;}"
    "code{font-family:monospace;font-size:.9em;}"
    ".code-block-title{font-family:monospace;font-size:.8em;font-weight:bold;margin-bottom:.2em;}"
    "blockquote{border-left:3px solid #999;margin:1em 0;padding:.4em 1em;}"
    "figure{text-align:center;margin:1.2em 0;}figure img{max-width:100%;height:auto;}"
    "figcaption{font-size:.85em;font-style:italic;color:#555;margin-top:.4em;}"
    "table{border-collapse:collapse;width:100%;margin:1em 0;font-size:.9em;}"
    "th,td{border:1px solid #ccc;padding:.4em .6em;text-align:left;}"
    ".toc-row-item{display:flex;justify-content:space-between;margin:.2em 0;}"
    ".toc-lvl-1{margin-left:1.2em;}.toc-lvl-2{margin-left:2.4em;}.toc-lvl-3{margin-left:3.4em;}"
    ".toc-row-item.is-heading{font-weight:bold;margin-top:.8em;border-bottom:1px solid #ddd;}"
    ".idx-letter{font-weight:bold;margin-top:.8em;border-bottom:1px solid #ddd;}"
    ".idx-lvl-1{margin-left:1.2em;}.idx-lvl-2{margin-left:2.4em;}"
)


def _collapse_ws(text: str) -> str:
    return _WS_RE.sub(" ", text).strip()


def export_annotations_markdown(book_title: str, annotations: dict) -> str:
    """Render a book's bookmarks and highlights (including personal notes) as a clean Markdown document."""
    lines: list[str] = [f"# {book_title or 'Reading Notes'}", ""]
    bookmarks = sorted(annotations.get("bookmarks") or [], key=lambda b: int(b.get("chapter_idx") or 0))
    highlights = sorted(
        annotations.get("highlights") or [],
        key=lambda h: (int(h.get("chapter_idx") or 0), int(h.get("start_wid") or 0)),
    )
    if bookmarks:
        lines.extend(["## Bookmarks", ""])
        for bm in bookmarks:
            label = str(bm.get("label") or f"Section {int(bm.get('chapter_idx') or 0) + 1}")
            note = _collapse_ws(str(bm.get("note") or ""))
            lines.append(f"- {label} — {note}" if note else f"- {label}")
        lines.append("")
    if highlights:
        lines.extend(["## Highlights", ""])
        for hl in highlights:
            loc = str(hl.get("label") or f"Section {int(hl.get('chapter_idx') or 0) + 1}")
            quote = str(hl.get("text") or "").strip().replace("\n", "\n> ")
            lines.extend([f"### {loc}", "", f"> {quote}"])
            note = str(hl.get("note") or "").strip()
            if note:
                lines.extend(["", note])
            lines.append("")
    if not bookmarks and not highlights:
        lines.append("_No bookmarks or highlights saved yet._")
    return "\n".join(lines).rstrip() + "\n"


def _iter_export_sections(book: Book) -> list[tuple[str, list[Chapter]]]:
    """Group parsed chapters into logical export sections (merges PDF pages sharing group_title)."""
    sections: list[tuple[str, list[Chapter]]] = []
    for ch in book.chapters:
        if not ch.is_parsed or not (ch.rendered_html or "").strip():
            continue
        if book.source_format == "pdf":
            sec_title = (ch.group_title or ch.title or f"Page {ch.chapter_id + 1}").strip()
            if sections and sections[-1][0] == sec_title:
                sections[-1][1].append(ch)
            else:
                sections.append((sec_title, [ch]))
        else:
            sections.append((ch.title or f"Chapter {ch.chapter_id + 1}", [ch]))
    return sections


def _clean_export_soup(raw_html: str) -> BeautifulSoup:
    """Strip minReader TTS word spans, page dividers, and interactive JS attributes for clean export."""
    # Pre-strip word spans via regex before BS4 parsing (avoids instantiating thousands of <span> Tag nodes).
    stripped = _WORD_SPAN_RE.sub(r"\1", raw_html)
    soup = BeautifulSoup(stripped, "html.parser")
    for h in soup.find_all("h1", class_="reader-chapter-title"):
        h.decompose()
    for w in soup.find_all("span", class_="w"):
        w.unwrap()
    for el in soup.find_all(attrs={"data-jump-page": True}):
        del el.attrs["data-jump-page"]
        el.attrs.pop("title", None)
        if el.name == "a":
            el.name = "span"
    return soup


def _inline_node_to_md(node) -> str:
    if isinstance(node, NavigableString):
        return str(node)
    name = getattr(node, "name", None)
    if not name:
        return ""
    if name == "br":
        return "\n"
    cls = set(node.get("class") or ())
    if "reader-inline-math" in cls:
        return node.get_text()
    inner = "".join(_inline_node_to_md(c) for c in node.children)
    if name in ("strong", "b"):
        s = inner.strip()
        return f"**{s}**" if s else ""
    if name in ("em", "i"):
        s = inner.strip()
        return f"*{s}*" if s else ""
    if name == "code":
        raw = node.get_text()
        return f"`` {raw} ``" if "`" in raw else f"`{raw}`"
    if name in ("del", "s"):
        s = inner.strip()
        return f"~~{s}~~" if s else ""
    if name == "a":
        href = str(node.get("href") or "").strip()
        return f"[{inner.strip()}]({href})" if href else inner
    return inner


def _block_nodes_to_md(nodes, list_depth: int = 0) -> list[str]:
    out: list[str] = []
    for node in nodes:
        if isinstance(node, NavigableString):
            txt = _collapse_ws(str(node))
            if txt:
                out.append(txt)
            continue
        name = getattr(node, "name", None)
        if not name:
            continue
        cls = set(node.get("class") or ())
        if name in ("h1", "h2", "h3", "h4", "h5", "h6"):
            lvl = int(name[1])
            txt = _collapse_ws("".join(_inline_node_to_md(c) for c in node.children))
            if txt:
                out.append(f"{'#' * lvl} {txt}")
        elif name == "p":
            txt = _collapse_ws("".join(_inline_node_to_md(c) for c in node.children))
            if txt:
                out.append(txt)
        elif name == "pre":
            lang = str(node.get("data-lang") or "").strip()
            code_el = node.find("code")
            raw_code = (code_el.get_text() if code_el else node.get_text()).strip("\n")
            fence = "````" if "```" in raw_code else "```"
            out.append(f"{fence}{lang}\n{raw_code}\n{fence}")
        elif name == "div" and "code-block-wrap" in cls:
            t_div = node.find("div", class_="code-block-title")
            pre = node.find("pre")
            if t_div:
                out.append(f"`{t_div.get_text(strip=True)}`")
            if pre:
                out.extend(_block_nodes_to_md([pre], list_depth))
        elif name == "div" and "reader-math" in cls:
            out.append(node.get_text().strip())
        elif name == "div" and "reader-toc-page" in cls:
            toc_lines: list[str] = []
            for row in node.find_all("div", class_="toc-row-item", recursive=False):
                r_cls = row.get("class") or ()
                lvl = next((int(c[8:]) for c in r_cls if c.startswith("toc-lvl-") and c[8:].isdigit()), 0)
                lbl = row.find(class_="toc-label")
                pg = row.find(class_="toc-page")
                t = lbl.get_text(" ", strip=True) if lbl else ""
                p = pg.get_text(strip=True) if pg else ""
                if t:
                    suffix = f" — {p}" if p else ""
                    toc_lines.append(f"{'  ' * lvl}- {t}{suffix}")
            if toc_lines:
                out.append("\n".join(toc_lines))
        elif name == "div" and "reader-index" in cls:
            idx_lines: list[str] = []
            for child in node.find_all("div", recursive=False):
                c_cls = child.get("class") or ()
                if "idx-letter" in c_cls:
                    idx_lines.append(f"\n### {child.get_text(strip=True)}")
                elif "idx-entry" in c_cls:
                    lvl = next((int(c[8:]) for c in c_cls if c.startswith("idx-lvl-") and c[8:].isdigit()), 0)
                    txt = _collapse_ws(child.get_text("", strip=False))
                    if txt:
                        idx_lines.append(f"{'  ' * lvl}- {txt}")
            if idx_lines:
                out.append("\n".join(idx_lines).strip())
        elif name == "blockquote":
            inner_blocks = _block_nodes_to_md(node.children, list_depth)
            if inner_blocks:
                quoted = "\n".join(f"> {ln}" if ln else ">" for ln in "\n\n".join(inner_blocks).splitlines())
                out.append(quoted)
        elif name in ("ul", "ol"):
            li_lines: list[str] = []
            for idx_i, li in enumerate(node.find_all("li", recursive=False), start=1):
                prefix = f"{idx_i}. " if name == "ol" else "- "
                indent = "  " * list_depth
                inline_parts: list[str] = []
                nested_blocks: list = []
                for c in li.children:
                    if getattr(c, "name", None) in _LI_BLOCK_TAGS:
                        nested_blocks.append(c)
                    else:
                        inline_parts.append(_inline_node_to_md(c))
                lead = _collapse_ws("".join(inline_parts))
                if not lead and nested_blocks and getattr(nested_blocks[0], "name", None) == "p":
                    lead = _collapse_ws("".join(_inline_node_to_md(c) for c in nested_blocks[0].children))
                    nested_blocks = nested_blocks[1:]
                li_lines.append(f"{indent}{prefix}{lead}".rstrip())
                if nested_blocks:
                    li_lines.extend(_block_nodes_to_md(nested_blocks, list_depth + 1))
            if li_lines:
                out.append("\n".join(li_lines))
        elif name == "table":
            rows_md: list[str] = []
            for r_idx, tr in enumerate(node.find_all("tr")):
                cells = [
                    _collapse_ws("".join(_inline_node_to_md(c) for c in td.children)).replace("|", "\\|")
                    for td in tr.find_all(["th", "td"])
                ]
                if not cells:
                    continue
                rows_md.append("| " + " | ".join(cells) + " |")
                if r_idx == 0:
                    rows_md.append("| " + " | ".join("---" for _ in cells) + " |")
            if rows_md:
                out.append("\n".join(rows_md))
        elif name == "figure":
            cap = node.find("figcaption")
            cap_txt = _collapse_ws(cap.get_text(" ", strip=True)) if cap else ""
            if cap_txt:
                out.append(f"*{cap_txt}*")
        elif name == "hr":
            out.append("---")
        else:
            out.extend(_block_nodes_to_md(node.children, list_depth))
    return out


def export_book_markdown(book: Book) -> str:
    """Export all parsed pages/chapters of a Book as a clean, reflowable Markdown document."""
    parts: list[str] = [f"# {book.title or 'Exported Book'}"]
    sections = _iter_export_sections(book)
    if not sections:
        parts.append("_No parsed pages available to export yet._")
        return "\n\n".join(parts) + "\n"

    for sec_title, chapters in sections:
        sec_blocks: list[str] = []
        for ch in chapters:
            soup = _clean_export_soup(ch.rendered_html)
            sec_blocks.extend(_block_nodes_to_md(soup.contents))
        if not sec_blocks:
            continue
        if sec_blocks[0].lstrip("# ").strip().lower() != sec_title.strip().lower():
            parts.append(f"## {sec_title}")
        parts.extend(sec_blocks)
    return "\n\n".join(parts).rstrip() + "\n"


def export_book_epub(book: Book) -> bytes:
    """Build a valid, reflowable EPUB 3 archive from all parsed chapters and embedded figures."""
    eb = epub.EpubBook()
    eb.set_identifier(f"minreader-{book.book_id or 'book'}")
    eb.set_title(book.title or "Exported Book")
    eb.set_language("en")

    cover_path = book_cover_path(book.book_id) if is_safe_book_id(book.book_id) else None
    if cover_path is not None and cover_path.exists():
        try:
            eb.set_cover("cover.jpg", cover_path.read_bytes())
        except Exception:
            pass

    style_item = epub.EpubItem(
        uid="reader_style",
        file_name="style/reader.css",
        media_type="text/css",
        content=_EXPORT_EPUB_CSS.encode("utf-8"),
    )
    eb.add_item(style_item)

    sections = _iter_export_sections(book)
    epub_chapters: list[epub.EpubHtml] = []
    added_media: set[str] = set()

    for idx, (sec_title, chapters) in enumerate(sections, start=1):
        body_chunks: list[str] = []
        first_soup: BeautifulSoup | None = None
        for ch in chapters:
            soup = _clean_export_soup(ch.rendered_html)
            for img in list(soup.find_all("img")):
                src = str(img.get("src") or "")
                if src.startswith("/api/media/"):
                    mid = src[len("/api/media/") :]
                    media_item = book.media.get(mid)
                    if media_item is None:
                        img.decompose()
                        continue
                    rel_name = f"images/{mid}.{media_item.extension}"
                    if mid in added_media:
                        img["src"] = rel_name
                        continue
                    img_bytes = media_item.data
                    if img_bytes:
                        added_media.add(mid)
                        eb.add_item(
                            epub.EpubItem(
                                uid=f"img_{len(added_media)}",
                                file_name=rel_name,
                                media_type=media_item.mime_type,
                                content=img_bytes,
                            )
                        )
                        img["src"] = rel_name
                    else:
                        img.decompose()
            chunk = "".join(str(c) for c in soup.contents).strip()
            if chunk:
                if first_soup is None:
                    first_soup = soup
                body_chunks.append(chunk)
        if not body_chunks:
            continue
        body_html = "\n".join(body_chunks)
        first_h = first_soup.find(["h1", "h2"]) if first_soup is not None else None
        has_matching_h = bool(
            first_h is not None and _collapse_ws(first_h.get_text(" ", strip=True)).lower() == sec_title.lower()
        )
        heading_html = "" if has_matching_h else f"<h1>{html.escape(sec_title)}</h1>\n"
        c_item = epub.EpubHtml(title=sec_title, file_name=f"chap_{idx:04d}.xhtml", lang="en")
        c_item.add_item(style_item)
        c_item.content = f"<html><body>{heading_html}{body_html}</body></html>"
        eb.add_item(c_item)
        epub_chapters.append(c_item)

    if not epub_chapters:
        empty = epub.EpubHtml(title="Empty", file_name="chap_0001.xhtml", lang="en")
        empty.content = "<html><body><p>No parsed pages available to export yet.</p></body></html>"
        eb.add_item(empty)
        epub_chapters.append(empty)

    eb.toc = tuple(epub_chapters)
    eb.add_item(epub.EpubNcx())
    eb.add_item(epub.EpubNav())
    eb.spine = ["nav", *epub_chapters]

    buf = io.BytesIO()
    epub.write_epub(buf, eb)
    return buf.getvalue()
