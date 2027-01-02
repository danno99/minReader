"""Sidebar TOC, in-book search, bookmarks, highlights, inline personal notes, and exports."""

from __future__ import annotations

import asyncio
import bisect
import html
import json
import time
import uuid
from urllib.parse import quote

from nicegui import ui

from config import chapter_divider_label, safe_filename_slug
from exporter import export_annotations_markdown
from models import Book
from storage import apply_annotation_deltas, diff_annotations, get_book_generation

_HL_COLORS = ("amber", "green", "blue", "pink")


def highlight_snippet(text: str, query: str) -> str:
    """Return an HTML-escaped snippet around the first match of query wrapped in <mark>."""
    lo = text.lower()
    q_lo = query.lower()
    pos = lo.find(q_lo)
    if pos < 0:
        return html.escape(text[:140])
    start = max(0, pos - 42)
    end = min(len(text), pos + len(query) + 78)
    prefix = "…" if start > 0 else ""
    suffix = "…" if end < len(text) else ""
    before = html.escape(text[start:pos])
    match = html.escape(text[pos : pos + len(query)])
    after = html.escape(text[pos + len(query) : end])
    return f"{prefix}{before}<mark>{match}</mark>{after}{suffix}"


def group_progress_caption(book: Book, p_start: int, p_end: int) -> tuple[str, bool]:
    """Build a sidebar accordion caption showing start page and parsed progress."""
    total = max(1, p_end - p_start)
    parsed = sum(1 for c in book.chapters[p_start:p_end] if c.is_parsed)
    if parsed == 0:
        return f"p. {p_start + 1}", False
    if parsed >= total:
        return f"p. {p_start + 1} · ✓", True
    return f"p. {p_start + 1} · {parsed}/{total}", True


class AnnotationsMixin:
    """Manages sidebar TOC, in-book search, bookmarks, highlights, inline notes, and exports."""

    def _build_sidebar(self) -> None:
        with ui.left_drawer(value=False, fixed=True).props(f"width={self.state.sidebar_width}").classes(
            "reader-drawer p-0"
        ) as self.drawer:
            ui.element("div").classes("sidebar-resizer").props('title="Drag to resize (double-click to reset)"')
            with ui.column().classes("sidebar-shell w-full p-3.5 gap-2.5"):
                with ui.row().classes("w-full items-center justify-between gap-2 no-wrap"):
                    with ui.element("div").classes("control-pill"):
                        self.contents_tab_btn = ui.button(
                            "Contents", on_click=lambda: self.set_sidebar_tab("contents")
                        ).props("flat dense no-caps").classes("mode-btn active-mode")
                        self.notes_tab_btn = ui.button(
                            "Notes", on_click=lambda: self.set_sidebar_tab("notes")
                        ).props("flat dense no-caps").classes("mode-btn")
                    ui.button("✦ Recap", on_click=self.on_recap_chapter).props(
                        "flat dense no-caps size=sm"
                    ).classes("recap-btn").tooltip("Summarize current chapter")

                self.search_input = (
                    ui.input(placeholder="Search book… (/)", on_change=self.on_search_change)
                    .props("dense outlined clearable debounce=160")
                    .classes("w-full text-xs book-search-input")
                )

                with ui.element("div").classes("sidebar-scroll w-full"):
                    self.search_results_container = ui.column().classes("w-full gap-1 pb-6")
                    self.search_results_container.set_visibility(False)
                    self.chapter_list_container = ui.column().classes("w-full gap-0.5 pb-6")
                    with ui.column().classes("w-full gap-2 pb-6") as self.notes_panel_container:
                        with ui.row().classes("w-full items-center gap-1.5 no-wrap"):
                            ui.button("Bookmark", icon="bookmark_add", on_click=self.toggle_bookmark).props(
                                "flat dense no-caps size=sm"
                            ).classes("control-pill flex-1 text-xs")
                            ui.button("Export .md", icon="download", on_click=self._export_notes_md).props(
                                "flat dense no-caps size=sm"
                            ).classes("control-pill flex-1 text-xs")
                        self.notes_list_container = ui.column().classes("w-full gap-1.5")
                    self.notes_panel_container.set_visibility(False)

    def _set_active_chapter_button(self, idx: int) -> None:
        try:
            self._sync_page_jump(idx)
        except Exception:
            pass
        self._update_reading_progress(idx)
        self._update_bookmark_btn()
        self._sync_pdf_preview(idx)
        if not self.toc_entries:
            return
        pos = bisect.bisect_right(self.toc_entry_pages, idx) - 1
        chosen = self.toc_entries[max(0, pos)]
        _page, new_el, new_exp = chosen
        if new_el is self.active_toc_el and new_exp is self.active_toc_exp:
            return
        if self.active_toc_el is not None and self.active_toc_el is not new_el:
            try:
                self.active_toc_el.classes(remove="active-chapter")
            except Exception:
                pass
        prev_exp = self.active_toc_exp
        self.active_toc_el = new_el
        self.active_toc_exp = new_exp
        try:
            new_el.classes(add="active-chapter")
        except Exception:
            pass
        opened_new_group = new_exp is not None and new_exp is not prev_exp
        if opened_new_group:
            try:
                new_exp.open()
            except Exception:
                pass
        delay_ms = 220 if opened_new_group else 30
        self.js(f"window.minReader.scrollSidebarToActive({delay_ms});")

    def _refresh_toc_parsed_state(self, book: Book, page_idx: int) -> None:
        if book.source_format != "pdf":
            return
        for row in self.toc_rows_by_page.get(page_idx, ()):
            try:
                row.classes(remove="is-unparsed", add="is-parsed")
            except Exception:
                pass
        for p_start, p_end, exp in self.toc_group_expansions:
            if p_start <= page_idx < p_end:
                cap, any_parsed = group_progress_caption(book, p_start, p_end)
                try:
                    exp.props(f'caption="{cap}"')
                    if any_parsed:
                        exp.classes(remove="is-unparsed", add="is-parsed")
                except Exception:
                    pass
                break

    def _clear_toc_state(self) -> None:
        self.chapter_list_container.clear()
        self.toc_entries.clear()
        self.toc_entry_pages: list[int] = []
        self.toc_rows_by_page.clear()
        self.toc_group_expansions.clear()
        self.active_toc_el = None
        self.active_toc_exp = None

    def refresh_chapter_list(self) -> None:
        self._clear_toc_state()
        total_pages = len(self.state.book.chapters)
        is_pdf = self.state.book.source_format == "pdf"

        def _add_toc_row(
            label: str,
            page_idx: int,
            *,
            show_page: bool = False,
            extra_cls: str = "",
            parent_exp: ui.expansion | None = None,
        ) -> None:
            parsed_cls = ""
            if is_pdf and 0 <= page_idx < total_pages:
                parsed_cls = "is-parsed" if self.state.book.chapters[page_idx].is_parsed else "is-unparsed"
            cls = f"toc-row {extra_cls} {parsed_cls}".strip()
            row = ui.element("div").classes(cls)
            row.on("click", lambda _e, i=page_idx: self.render_chapter(i))
            with row:
                ui.label(label).classes("toc-row-title")
                if show_page:
                    ui.label(str(page_idx + 1)).classes("toc-row-page")
            self.toc_entries.append((page_idx, row, parent_exp))
            if is_pdf:
                self.toc_rows_by_page.setdefault(page_idx, []).append(row)

        with self.chapter_list_container:
            if not is_pdf:
                for idx, ch in enumerate(self.state.book.chapters):
                    _add_toc_row(ch.title, idx)
            elif self.state.book.toc:
                groups: list[tuple[str, int, list[tuple[str, int]]]] = []
                for lvl, title, page_idx in self.state.book.toc:
                    if lvl == 1 or not groups:
                        groups.append((title, page_idx, []))
                    else:
                        groups[-1][2].append((title, page_idx))

                for g_idx, (g_title, g_page, children) in enumerate(groups):
                    next_g_page = groups[g_idx + 1][1] if g_idx + 1 < len(groups) else total_pages
                    p_end = max(g_page + 1, next_g_page)
                    if len(children) < 2:
                        _add_toc_row(g_title, g_page, show_page=True)
                        continue
                    is_current_group = g_page <= self.state.chapter_idx < p_end
                    cap, any_parsed = group_progress_caption(self.state.book, g_page, p_end)
                    exp_cls = "w-full chapter-expansion " + ("is-parsed" if any_parsed else "is-unparsed")
                    with ui.expansion(
                        g_title,
                        caption=cap,
                        value=is_current_group,
                    ).props("dense switch-toggle-side").classes(exp_cls) as exp:
                        self.toc_group_expansions.append((g_page, p_end, exp))
                        with ui.column().classes("w-full gap-0.5 pl-2 pb-1"):
                            if children[0][1] > g_page:
                                _add_toc_row(
                                    "Overview",
                                    g_page,
                                    show_page=True,
                                    extra_cls="toc-sub toc-overview",
                                    parent_exp=exp,
                                )
                            for c_title, c_page in children:
                                _add_toc_row(c_title, c_page, show_page=True, extra_cls="toc-sub", parent_exp=exp)
            else:
                last_group: str | None = None
                for idx, ch in enumerate(self.state.book.chapters):
                    g_title = ch.group_title or f"Page {idx + 1}"
                    if g_title != last_group:
                        last_group = g_title
                        _add_toc_row(g_title, idx, show_page=True)

        self.toc_entries.sort(key=lambda entry: entry[0])
        self.toc_entry_pages = [entry[0] for entry in self.toc_entries]
        self._set_active_chapter_button(self.state.chapter_idx)
        self._update_pdf_preview_availability()

    async def _jump_to_search_hit(self, ch_idx: int, word_id: int) -> None:
        if not (0 <= ch_idx < len(self.state.book.chapters)):
            return
        ch = self.state.book.chapters[ch_idx]
        sent_id = ch.find_sentence_for_word(word_id)
        target_wid = word_id if sent_id is not None else 0
        target_sent = sent_id if sent_id is not None else 0

        if not self.state.continuous_scroll:
            await self.render_chapter(ch_idx)
        else:
            self._record_nav_jump(self.state.chapter_idx, ch_idx)
            self.state.chapter_idx = ch_idx
            self._stop_playback()
            self._set_active_chapter_button(ch_idx)

        self.state.sentence_idx = target_sent
        self.state.word_id = target_wid
        self.js(f"window.minReader.jumpToWord({ch_idx}, {target_wid});")

    def invalidate_search_cache(self, ch_idx: int | None = None) -> None:
        """Invalidate cached normalized search text for one chapter or the entire book."""
        cache = getattr(self, "_search_text_cache", None)
        if cache is None:
            return
        if ch_idx is None:
            cache.clear()
        else:
            cache.pop(ch_idx, None)

    def _get_chapter_search_entry(self, book_id: str, ch_idx: int, ch) -> tuple[str, list[tuple[object, str]]]:
        """Return cached (joined_lower, [(sent, sent_lower), ...]) for a parsed chapter, safe against object ID reuse."""
        lang = getattr(self.state, "target_language", "")
        scope = (book_id, lang)
        if getattr(self, "_search_cache_scope", None) != scope:
            self._search_cache_scope = scope
            self._search_text_cache: dict[int, tuple[object, str, list[tuple[object, str]]]] = {}
        cached = self._search_text_cache.get(ch_idx)
        if cached is not None and cached[0] is ch:
            return cached[1], cached[2]
        pairs = [(sent, sent.text.lower()) for sent in ch.sentences]
        joined = "\n".join(s_lo for _, s_lo in pairs)
        self._search_text_cache[ch_idx] = (ch, joined, pairs)
        return joined, pairs

    def on_search_change(self, e) -> None:
        query = (e.value or "").strip()
        if not query:
            self.search_results_container.clear()
            self.search_results_container.set_visibility(False)
            self.chapter_list_container.set_visibility(True)
            return
        if len(query) < 2:
            self.chapter_list_container.set_visibility(False)
            self.search_results_container.set_visibility(True)
            self.search_results_container.clear()
            with self.search_results_container:
                ui.label("Type at least 2 characters…").classes("subtle-meta px-2 py-2")
            return

        q_lower = query.lower()
        book_id = self.state.book.book_id
        hits: list[tuple[int, int, str, str]] = []
        has_more = False
        max_shown = 50
        for ch_idx, ch in enumerate(self.state.book.chapters):
            if not ch.is_parsed or not ch.sentences:
                continue
            ch_lower, sent_pairs = self._get_chapter_search_entry(book_id, ch_idx, ch)
            if q_lower not in ch_lower:
                continue
            label: str | None = None
            for sent, sent_lower in sent_pairs:
                if q_lower in sent_lower:
                    if len(hits) >= max_shown:
                        has_more = True
                        break
                    if label is None:
                        label = chapter_divider_label(ch)
                    first_wid = sent.w0
                    for i, tok in enumerate(sent_lower.split()):
                        if q_lower in tok:
                            first_wid = sent.w0 + i
                            break
                    hits.append((ch_idx, first_wid, label, sent.text))
            if has_more:
                break

        self.chapter_list_container.set_visibility(False)
        self.search_results_container.set_visibility(True)
        self.search_results_container.clear()
        with self.search_results_container:
            if not hits:
                ui.label("No matches in parsed pages.").classes("subtle-meta px-2 py-2")
                return
            summary = f"{max_shown}+ matches (showing first {max_shown})" if has_more else f"{len(hits)} match{'es' if len(hits) != 1 else ''}"
            ui.label(summary).classes("subtle-meta px-2 pb-1")
            for ch_idx, wid, label, sent_text in hits:
                snippet = highlight_snippet(sent_text, query)
                with ui.element("div").classes("search-result-item").on(
                    "click", lambda _ev, c=ch_idx, w=wid: self._jump_to_search_hit(c, w)
                ):
                    ui.label(label).classes("search-result-meta")
                    ui.html(f'<div class="search-result-snippet">{snippet}</div>', sanitize=False)

    def on_open_search(self, _e=None) -> None:
        if self.in_library:
            return
        self.set_sidebar_tab("contents")
        self.drawer.show()
        self.js("window.minReader.focusSearchInput();")

    def _current_location_label(self, ch_idx: int) -> str:
        if 0 <= ch_idx < len(self.state.book.chapters):
            return chapter_divider_label(self.state.book.chapters[ch_idx])
        return f"Page {ch_idx + 1}"

    def _rebuild_bookmark_index(self) -> None:
        self._bookmarked_chapters = {int(b.get("chapter_idx", -1)) for b in self.book_annotations["bookmarks"]}

    def _is_bookmarked(self, ch_idx: int) -> bool:
        return ch_idx in self._bookmarked_chapters

    def _update_bookmark_btn(self) -> None:
        if self.in_library or not self.state.book.book_id:
            return
        active = self._is_bookmarked(self.state.chapter_idx)
        if active == self._last_bookmark_active:
            return
        self._last_bookmark_active = active
        try:
            self.bookmark_btn.props(f'icon={"bookmark" if active else "bookmark_add"}')
            self._set_toggle_cls(self.bookmark_btn, active, "is-active-toggle")
        except Exception:
            pass

    def _push_highlights_to_client(self) -> None:
        self.js(f"window.minReader.applyHighlights({json.dumps(self.book_annotations['highlights'])});")

    def set_sidebar_tab(self, tab: str) -> None:
        self.sidebar_tab = tab
        is_contents = tab == "contents"
        self._set_toggle_cls(self.contents_tab_btn, is_contents)
        self._set_toggle_cls(self.notes_tab_btn, not is_contents)
        self.search_input.set_visibility(is_contents)
        self.notes_panel_container.set_visibility(not is_contents)
        if is_contents:
            has_q = bool((self.search_input.value or "").strip())
            self.search_results_container.set_visibility(has_q)
            self.chapter_list_container.set_visibility(not has_q)
        else:
            self.search_results_container.set_visibility(False)
            self.chapter_list_container.set_visibility(False)
            if self._notes_panel_dirty:
                self._refresh_notes_panel(force=True)

    async def _flush_annotations_saves(self) -> None:
        """Apply accumulated per-book bookmark/highlight deltas with bounded automatic retries and failure isolation."""
        retry_counts: dict[str, int] = {}
        max_retries = 3
        try:
            while True:
                pending_map: dict = getattr(self, "_pending_annotations_saves", None) or {}
                if not pending_map:
                    break
                retryable_books: list[str] = []
                # Snapshot keys so one failing book never blocks other books in the same flush pass.
                for book_id in list(pending_map.keys()):
                    entry = pending_map.pop(book_id, None)
                    if entry is None:
                        continue
                    up_bms, del_bms, up_hls, del_hls, gen = entry
                    # Discard deltas from an obsolete book generation (e.g. deleted & reimported book).
                    if get_book_generation(book_id) != gen:
                        retry_counts.pop(book_id, None)
                        continue
                    try:
                        merged = await asyncio.to_thread(
                            apply_annotation_deltas,
                            book_id,
                            upsert_bookmarks=up_bms,
                            delete_bookmarks=del_bms,
                            upsert_highlights=up_hls,
                            delete_highlights=del_hls,
                            expected_generation=gen,
                        )
                    except Exception as exc:
                        # Only re-queue if this book generation is still current.
                        if get_book_generation(book_id) != gen:
                            retry_counts.pop(book_id, None)
                            continue
                        cur_entry = pending_map.get(book_id)
                        if cur_entry is None:
                            pending_map[book_id] = (up_bms, del_bms, up_hls, del_hls, gen)
                        elif cur_entry[4] == gen:
                            n_up_b, n_del_b, n_up_h, n_del_h, n_gen = cur_entry
                            for k, v in up_bms.items():
                                if k not in n_up_b and k not in n_del_b:
                                    n_up_b[k] = v
                            for k in del_bms:
                                if k not in n_up_b:
                                    n_del_b.add(k)
                            for k, v in up_hls.items():
                                if k not in n_up_h and k not in n_del_h:
                                    n_up_h[k] = v
                            for k in del_hls:
                                if k not in n_up_h:
                                    n_del_h.add(k)
                            pending_map[book_id] = (n_up_b, n_del_b, n_up_h, n_del_h, n_gen)
                        attempts = retry_counts.get(book_id, 0) + 1
                        retry_counts[book_id] = attempts
                        if attempts <= max_retries:
                            retryable_books.append(book_id)
                        else:
                            try:
                                ui.notify(f"Could not save annotations ({exc}); will retry on next edit.", type="warning")
                            except Exception:
                                pass
                        continue

                    retry_counts.pop(book_id, None)
                    if self.state.book.book_id == book_id and book_id not in pending_map:
                        merged_copy = {
                            "bookmarks": [dict(b) for b in merged.get("bookmarks", ())],
                            "highlights": [dict(h) for h in merged.get("highlights", ())],
                        }
                        self.book_annotations = merged_copy
                        self._annotations_base_snap = {
                            "bookmarks": [dict(b) for b in merged_copy["bookmarks"]],
                            "highlights": [dict(h) for h in merged_copy["highlights"]],
                        }
                        self._annotations_base_book_id = book_id
                        self._rebuild_bookmark_index()

                # Check if any newly queued (non-exhausted) books remain; if only retryable failures remain, back off briefly.
                has_fresh = any(bid not in retry_counts for bid in pending_map)
                if has_fresh:
                    continue
                if retryable_books and any(bid in pending_map for bid in retryable_books):
                    min_attempt = min(retry_counts.get(bid, 1) for bid in retryable_books if bid in pending_map)
                    await asyncio.sleep(min(1.0, 0.05 * (2 ** (min_attempt - 1))))
                    continue
                break
        finally:
            self._annotations_save_task = None

    def _save_and_refresh_notes(self, *, highlights_changed: bool = True) -> None:
        self._rebuild_bookmark_index()
        book_id = self.state.book.book_id
        if book_id:
            cur_bms = [dict(b) for b in self.book_annotations["bookmarks"]]
            cur_hls = [dict(h) for h in self.book_annotations["highlights"]]
            prev = (
                getattr(self, "_annotations_base_snap", None)
                if getattr(self, "_annotations_base_book_id", book_id) == book_id
                else None
            )
            if prev is None:
                prev = {"bookmarks": [], "highlights": []}

            step_up_bms, step_del_bms, step_up_hls, step_del_hls = diff_annotations(
                prev,
                {"bookmarks": cur_bms, "highlights": cur_hls},
            )

            # Advance local baseline immediately so subsequent edits diff strictly against this tab's own state.
            self._annotations_base_snap = {"bookmarks": cur_bms, "highlights": cur_hls}
            self._annotations_base_book_id = book_id

            pending_map = getattr(self, "_pending_annotations_saves", None)
            if pending_map is None:
                pending_map = {}
                self._pending_annotations_saves = pending_map
            cur_gen = get_book_generation(book_id)
            existing = pending_map.get(book_id)
            if existing is not None and existing[4] == cur_gen:
                up_bms, del_bms, up_hls, del_hls, _ = existing
            else:
                up_bms, del_bms, up_hls, del_hls = {}, set(), {}, set()

            for k in step_del_bms:
                up_bms.pop(k, None)
                del_bms.add(k)
            for k, v in step_up_bms.items():
                del_bms.discard(k)
                up_bms[k] = v
            for k in step_del_hls:
                up_hls.pop(k, None)
                del_hls.add(k)
            for k, v in step_up_hls.items():
                del_hls.discard(k)
                up_hls[k] = v

            pending_map[book_id] = (up_bms, del_bms, up_hls, del_hls, cur_gen)
            task = getattr(self, "_annotations_save_task", None)
            if task is None or task.done():
                self._annotations_save_task = asyncio.create_task(self._flush_annotations_saves())
        self._update_bookmark_btn()
        if highlights_changed:
            self._push_highlights_to_client()
        self._refresh_notes_panel()

    def _remove_bookmark(self, ch_idx: int) -> None:
        if self.editing_note_key == ("bm", ch_idx):
            self.editing_note_key = None
        self.book_annotations["bookmarks"] = [
            b for b in self.book_annotations["bookmarks"] if int(b.get("chapter_idx", -1)) != ch_idx
        ]

    def toggle_bookmark(self, _e=None) -> None:
        if self.in_library or not self.state.book.book_id or not self.state.book.chapters:
            return
        idx = self.state.chapter_idx
        bms = self.book_annotations["bookmarks"]
        if self._is_bookmarked(idx):
            self._remove_bookmark(idx)
            ui.notify("Bookmark removed", type="info", timeout=1400)
        else:
            lbl = self._current_location_label(idx)
            bms.append({"chapter_idx": idx, "label": lbl, "created_at": time.time()})
            ui.notify(f"Bookmarked {lbl}", type="positive", timeout=1600)
        self._save_and_refresh_notes(highlights_changed=False)

    def on_add_highlight(self, e) -> None:
        if self.in_library or not self.state.book.book_id:
            return
        text = str(e.args.get("text") or "").strip()
        if not text:
            return
        ch_idx = e.args.get("chapter_idx")
        ch_idx = int(ch_idx) if isinstance(ch_idx, int) else self.state.chapter_idx
        start_wid = e.args.get("start_wid")
        end_wid = e.args.get("end_wid")
        self.book_annotations["highlights"].append({
            "id": uuid.uuid4().hex[:10],
            "chapter_idx": ch_idx,
            "start_wid": int(start_wid) if isinstance(start_wid, int) else None,
            "end_wid": int(end_wid) if isinstance(end_wid, int) else None,
            "label": self._current_location_label(ch_idx),
            "text": text[:2000],
            "color": str(e.args.get("color") or "amber"),
            "created_at": time.time(),
        })
        self._save_and_refresh_notes()
        ui.notify("Highlight saved", type="positive", timeout=1400)

    def _delete_bookmark(self, ch_idx: int) -> None:
        self._remove_bookmark(ch_idx)
        self._save_and_refresh_notes(highlights_changed=False)

    def _delete_highlight(self, hl_id: str) -> None:
        if self.editing_note_key == ("hl", hl_id):
            self.editing_note_key = None
        self.book_annotations["highlights"] = [
            h for h in self.book_annotations["highlights"] if h.get("id") != hl_id
        ]
        self._save_and_refresh_notes()

    def _edit_note(self, key: tuple[str, str | int] | None) -> None:
        self.editing_note_key = key
        self._refresh_notes_panel()

    def _save_note(self, key: tuple[str, str | int], text: str) -> None:
        kind, item_id = key
        cleaned = (text or "").strip()
        items = self.book_annotations["bookmarks"] if kind == "bm" else self.book_annotations["highlights"]
        for item in items:
            matched = int(item.get("chapter_idx", -1)) == item_id if kind == "bm" else item.get("id") == item_id
            if matched:
                if cleaned:
                    item["note"] = cleaned
                else:
                    item.pop("note", None)
                break
        self.editing_note_key = None
        self._save_and_refresh_notes(highlights_changed=False)

    def _cycle_highlight_color(self, hl_id: str) -> None:
        for h in self.book_annotations["highlights"]:
            if h.get("id") == hl_id:
                cur = str(h.get("color") or "amber")
                idx = _HL_COLORS.index(cur) if cur in _HL_COLORS else 0
                h["color"] = _HL_COLORS[(idx + 1) % len(_HL_COLORS)]
                break
        self._save_and_refresh_notes()

    def _export_notes_md(self) -> None:
        if not self.state.book.book_id:
            return
        md = export_annotations_markdown(self.state.book.title, self.book_annotations)
        fname = f"{safe_filename_slug(self.state.book.title, fallback='notes')}_notes.md"
        self.js(f"window.minReader.downloadTextFile({json.dumps(fname)}, {json.dumps(md)});")
        ui.notify(f"Exported {fname}", type="positive", timeout=1800)

    def _export_current_book(self, fmt: str) -> None:
        if self.in_library or not self.state.book.book_id:
            return
        parsed_cnt = sum(1 for c in self.state.book.chapters if c.is_parsed)
        if parsed_cnt == 0:
            ui.notify("No parsed pages to export yet.", type="warning")
            return
        url = f"/api/export/{quote(self.state.book.book_id)}/{fmt}?lang={quote(self.state.target_language)}"
        self.js(f"window.minReader.downloadUrl({json.dumps(url)});")
        total_cnt = len(self.state.book.chapters)
        if self.state.book.source_format == "pdf" and parsed_cnt < total_cnt:
            ui.notify(f"Exporting {parsed_cnt}/{total_cnt} parsed pages as .{fmt}", type="info", timeout=2400)
        else:
            ui.notify(f"Exporting book as .{fmt}", type="positive", timeout=1800)

    def _refresh_notes_panel(self, *, force: bool = False) -> None:
        total_notes = len(self.book_annotations["bookmarks"]) + len(self.book_annotations["highlights"])
        self.notes_tab_btn.set_text(f"Notes ({total_notes})" if total_notes else "Notes")
        if not force and self.sidebar_tab != "notes":
            self._notes_panel_dirty = True
            return
        self._notes_panel_dirty = False
        bms = sorted(self.book_annotations["bookmarks"], key=lambda b: int(b.get("chapter_idx", 0)))
        hls = sorted(
            self.book_annotations["highlights"],
            key=lambda h: (int(h.get("chapter_idx", 0)), int(h.get("start_wid") or 0)),
        )
        sig = (
            self.editing_note_key,
            tuple((int(b.get("chapter_idx", 0)), str(b.get("note") or "")) for b in bms),
            tuple(
                (
                    str(h.get("id") or ""),
                    int(h.get("chapter_idx", 0)),
                    int(h.get("start_wid") or 0),
                    str(h.get("color") or ""),
                    str(h.get("text") or ""),
                    str(h.get("note") or ""),
                )
                for h in hls
            ),
        )
        if not force and sig == getattr(self, "_notes_panel_sig", None):
            return
        self._notes_panel_sig = sig
        self.notes_list_container.clear()
        with self.notes_list_container:
            if not bms and not hls:
                ui.label(
                    "No bookmarks or highlights yet. Press B to bookmark a page or select text → Highlight."
                ).classes("subtle-meta text-xs w-full leading-relaxed py-4 px-1")
                return
            def _add_note_btn(note_key: tuple[str, str | int], note_txt: str) -> None:
                note_b = (
                    ui.button(icon="edit_note")
                    .props("flat round dense size=xs")
                    .classes("opacity-60")
                    .tooltip("Edit note" if note_txt else "Add note")
                )
                note_b.on(
                    "click.stop",
                    lambda _e, k=note_key: self._edit_note(None if self.editing_note_key == k else k),
                )

            def _render_inline_note(note_key: tuple[str, str | int], note_txt: str) -> None:
                if self.editing_note_key == note_key:
                    with ui.element("div").classes("w-full note-edit-input").on("click.stop", lambda: None):
                        inp = (
                            ui.input(value=note_txt, placeholder="Add a note… (Enter to save)")
                            .props("dense outlined autofocus")
                            .classes("w-full text-xs")
                        )
                        done_flag = [False]

                        def _commit_note(_e=None, _key=note_key, _inp=inp, _flag=done_flag) -> None:
                            if _flag[0]:
                                return
                            _flag[0] = True
                            self._save_note(_key, str(_inp.value or ""))

                        def _cancel_note(_e=None, _flag=done_flag) -> None:
                            if _flag[0]:
                                return
                            _flag[0] = True
                            self._edit_note(None)

                        inp.on("keydown.enter", _commit_note)
                        inp.on("blur", _commit_note)
                        inp.on("keydown.escape.stop", _cancel_note)
                elif note_txt:
                    ui.label(note_txt).classes("note-card-comment").on(
                        "click.stop", lambda _e, k=note_key: self._edit_note(k)
                    ).tooltip("Click to edit note")

            if bms:
                ui.label("Bookmarks").classes("aa-section-label mt-1")
                for bm in bms:
                    ch_i = int(bm.get("chapter_idx", 0))
                    bm_key: tuple[str, str | int] = ("bm", ch_i)
                    note_txt = str(bm.get("note") or "").strip()
                    lbl = str(bm.get("label") or self._current_location_label(ch_i))
                    with ui.element("div").classes("note-card").on("click", lambda _e, c=ch_i: self.render_chapter(c)):
                        with ui.row().classes("w-full items-center justify-between no-wrap gap-1"):
                            ui.label(lbl).classes("text-xs font-medium truncate flex-1")
                            with ui.row().classes("items-center gap-0.5 no-wrap"):
                                _add_note_btn(bm_key, note_txt)
                                del_b = ui.button(icon="close").props("flat round dense size=xs").classes("opacity-60")
                                del_b.on("click.stop", lambda _e, c=ch_i: self._delete_bookmark(c))
                        _render_inline_note(bm_key, note_txt)
            if hls:
                ui.label("Highlights").classes("aa-section-label mt-2")
                for hl in hls:
                    hid = str(hl.get("id") or "")
                    hl_key: tuple[str, str | int] = ("hl", hid)
                    ch_i = int(hl.get("chapter_idx", 0))
                    wid = hl.get("start_wid")
                    col = str(hl.get("color") or "amber")
                    note_txt = str(hl.get("note") or "").strip()
                    lbl = str(hl.get("label") or self._current_location_label(ch_i))
                    card_cls = f"note-card hl-{col}" if col != "amber" else "note-card"
                    jump_fn = (
                        (lambda _e, c=ch_i, w=int(wid): self._jump_to_search_hit(c, w))
                        if isinstance(wid, int)
                        else (lambda _e, c=ch_i: self.render_chapter(c))
                    )
                    with ui.element("div").classes(card_cls).on("click", jump_fn):
                        with ui.row().classes("w-full items-center justify-between no-wrap gap-1 mb-0.5"):
                            ui.label(lbl).classes("search-result-meta m-0 truncate flex-1")
                            with ui.row().classes("items-center gap-0.5 no-wrap"):
                                _add_note_btn(hl_key, note_txt)
                                col_b = (
                                    ui.button(icon="palette")
                                    .props("flat round dense size=xs")
                                    .classes("opacity-60")
                                    .tooltip("Cycle color")
                                )
                                col_b.on("click.stop", lambda _e, h_id=hid: self._cycle_highlight_color(h_id))
                                del_h = ui.button(icon="close").props("flat round dense size=xs").classes("opacity-60")
                                del_h.on("click.stop", lambda _e, h_id=hid: self._delete_highlight(h_id))
                        ui.label(str(hl.get("text") or "")).classes("note-card-quote")
                        _render_inline_note(hl_key, note_txt)
