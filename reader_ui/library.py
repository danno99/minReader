"""Library landing page, book search/filter/sort, upload, and book open/close transitions."""

from __future__ import annotations

import asyncio
import html
import logging
from pathlib import Path

from nicegui import ui

from hardcover import load_hardcover_link, map_hc_page_to_chapter_idx
from models import Book
from parser import discover_structured_pdf_pages, parse_book_bytes, refine_book_toc_with_llm_async
from routes import clear_session_book, register_media_items, tts_engine
from storage import (
    delete_cached_book,
    has_pdf_source,
    list_cached_books,
    load_annotations,
    load_cached_book_or_default,
    load_reading_position,
)

logger = logging.getLogger(__name__)

BookDisplay = tuple[str, float | None, float, str, str, str]


def compute_book_display(meta: dict) -> BookDisplay:
    """Compute (count_label, bar_pct, read_pct, sub_prog, status_pill, bucket) for a library card."""
    fmt = str(meta.get("source_format") or "pdf").upper()
    total_ch = int(meta.get("total_chapters") or 0)
    parsed_ch = int(meta.get("parsed_chapters") or 0)
    hc_pages = meta.get("hc_pages")
    hc_prog = meta.get("hc_progress_pages")
    hc_status = meta.get("hc_status_id")
    last_ch_idx = int(meta.get("last_chapter_idx") or 0)

    if fmt == "PDF":
        count_label = f"{parsed_ch}/{total_ch} parsed" if parsed_ch < total_ch else f"{total_ch} pages"
    else:
        count_label = f"{total_ch} chapters"

    status_pill = ""
    bucket = "unread"
    pct: float | None = None
    read_pct = 0.0
    sub_prog = ""
    if hc_status == 3:
        status_pill = "Finished"
        bucket = "finished"
        pct = 100.0
        read_pct = 100.0
        sub_prog = f"{hc_pages} pages" if hc_pages else "Completed"
    elif hc_prog and hc_pages:
        pct = min(100.0, max(0.0, (float(hc_prog) / float(hc_pages)) * 100.0))
        read_pct = pct
        status_pill = "Finished" if pct >= 100.0 else "Reading"
        bucket = "finished" if pct >= 100.0 else "reading"
        sub_prog = f"p.{hc_prog} / {hc_pages} · {round(pct)}%"
    elif hc_status == 2:
        status_pill = "Reading"
        bucket = "reading"
        read_pct = 1.0
    elif last_ch_idx > 0 and total_ch > 0:
        pct = min(100.0, max(0.0, ((last_ch_idx + 1) / total_ch) * 100.0))
        read_pct = pct
        status_pill = "Finished" if last_ch_idx + 1 >= total_ch else "Reading"
        bucket = "finished" if last_ch_idx + 1 >= total_ch else "reading"
        unit_short = "p." if fmt == "PDF" else "ch."
        sub_prog = f"{unit_short}{last_ch_idx + 1} / {total_ch} · {round(pct)}%"
    elif fmt == "PDF" and total_ch > 0 and parsed_ch < total_ch:
        pct = min(100.0, max(0.0, (parsed_ch / total_ch) * 100.0))

    return count_label, pct, read_pct, sub_prog, status_pill, bucket


def filter_and_sort_books(
    books: list[dict],
    *,
    query: str = "",
    status_filter: str = "all",
    sort_by: str = "recent",
) -> list[tuple[dict, BookDisplay]]:
    """Filter cached books by search query & status bucket, then sort cleanly."""
    q = (query or "").strip().lower()
    prepared: list[tuple[dict, BookDisplay]] = []
    for meta in books:
        disp = compute_book_display(meta)
        if status_filter != "all" and disp[5] != status_filter:
            continue
        if q:
            haystack = f"{meta.get('title') or ''} {meta.get('authors') or ''} {meta.get('source_format') or ''}".lower()
            if q not in haystack:
                continue
        prepared.append((meta, disp))

    if sort_by == "title":
        prepared.sort(key=lambda item: str(item[0].get("title") or "").lower())
    elif sort_by == "progress":
        prepared.sort(key=lambda item: (-item[1][2], -float(item[0].get("updated_at") or 0.0)))
    else:
        prepared.sort(key=lambda item: -float(item[0].get("updated_at") or 0.0))
    return prepared


class LibraryMixin:
    """Library landing view, toolbar controls, upload handling, and open/close lifecycle."""

    def _build_library_view(self) -> None:
        self.lib_filter_btns: dict[str, ui.button] = {}
        with ui.column().classes("library-view") as self.library_view:
            ui.label("Library").classes("text-2xl font-bold tracking-tight")

            self.library_uploader = ui.upload(
                label="Click or drop a PDF or EPUB here to start reading",
                auto_upload=True,
                on_upload=self.handle_upload,
            ).props('accept=".pdf,.epub" flat bordered hide-upload-btn').classes("w-full compact-upload")

            with ui.element("div").classes("library-toolbar") as self.library_toolbar:
                ui.input(
                    placeholder="Search library…",
                    on_change=self._on_lib_query_change,
                ).props("dense outlined clearable debounce=120").classes("library-search-input text-xs")
                with ui.element("div").classes("library-toolbar-controls"):
                    with ui.element("div").classes("control-pill"):
                        for f_key, f_lbl in (("all", "All"), ("reading", "Reading"), ("finished", "Finished")):
                            btn = ui.button(
                                f_lbl, on_click=lambda k=f_key: self._set_lib_filter(k)
                            ).props("flat dense no-caps").classes(
                                "mode-btn active-mode" if f_key == "all" else "mode-btn"
                            )
                            self.lib_filter_btns[f_key] = btn
                    ui.select(
                        options={"recent": "Recent", "title": "Title", "progress": "Progress"},
                        value="recent",
                        on_change=self._on_lib_sort_change,
                    ).props("dense outlined options-dense").classes("library-sort-select text-xs")
            self.library_toolbar.set_visibility(False)

            self.library_grid = ui.element("div").classes("library-grid")

    def _hide_library(self) -> None:
        self.in_library = False
        self.library_view.set_visibility(False)
        self._set_reader_chrome(True)
        self.js("window.minReader.setInLibrary(false);")

    def _set_lib_filter(self, val: str) -> None:
        if self.lib_filter == val:
            return
        self.lib_filter = val
        for key, btn in self.lib_filter_btns.items():
            self._set_toggle_cls(btn, key == val)
        self.refresh_library_grid()

    def _on_lib_query_change(self, e) -> None:
        self.lib_query = str(e.value or "").strip().lower()
        self.refresh_library_grid()

    def _on_lib_sort_change(self, e) -> None:
        if e.value:
            self.lib_sort = str(e.value)
            self.refresh_library_grid()

    def refresh_library_grid(self) -> None:
        books = self.library_books_cache
        self.library_toolbar.set_visibility(bool(books))
        sig = (
            self.lib_query,
            self.lib_filter,
            self.lib_sort,
            tuple(
                (
                    str(m.get("book_id") or ""),
                    m.get("updated_at"),
                    m.get("parsed_chapters"),
                    m.get("last_chapter_idx"),
                    m.get("hc_status_id"),
                    m.get("local_cover"),
                )
                for m in books
            ),
        )
        if sig == getattr(self, "_library_grid_sig", None):
            return
        self._library_grid_sig = sig
        self.library_grid.clear()
        with self.library_grid:
            if not books:
                ui.label("No cached books yet — drop a PDF or EPUB above to start reading.").classes(
                    "subtle-meta py-8 col-span-full text-center"
                )
                return

            prepared = filter_and_sort_books(
                books,
                query=self.lib_query,
                status_filter=self.lib_filter,
                sort_by=self.lib_sort,
            )
            if not prepared:
                ui.label("No books match your filter.").classes("subtle-meta py-8 col-span-full text-center")
                return

            for meta, (count_label, pct, _read_pct, sub_prog, status_pill, _bucket) in prepared:
                bid = str(meta["book_id"])
                title = str(meta.get("title") or "Untitled")
                fmt = str(meta.get("source_format") or "pdf").upper()
                authors = str(meta.get("authors") or "")
                cover_url = f"/api/cover/{bid}" if meta.get("local_cover") else str(meta.get("cover_url") or "")

                with ui.element("div").classes("library-card").on(
                    "click", lambda _ev, b_id=bid: self.open_cached_book(b_id)
                ):
                    with ui.element("div").classes("library-cover"):
                        if cover_url:
                            ui.html(
                                f'<img src="{html.escape(cover_url)}" alt="" class="library-cover-img" loading="lazy" />',
                                sanitize=False,
                            )
                        else:
                            with ui.element("div").classes("library-cover-placeholder"):
                                ui.icon("menu_book", size="1.45rem").classes("opacity-55")
                                ui.label(fmt).classes("library-cover-fmt")

                    with ui.element("div").classes("library-card-body"):
                        with ui.row().classes("w-full items-center justify-between no-wrap gap-1.5"):
                            with ui.row().classes("items-center gap-1.5 no-wrap min-w-0"):
                                ui.label(fmt).classes("library-badge")
                                if status_pill:
                                    ui.label(status_pill).classes(
                                        "library-status-pill is-done" if status_pill == "Finished" else "library-status-pill"
                                    )
                            del_btn = (
                                ui.button(icon="close")
                                .props("flat round dense size=xs")
                                .classes("library-delete-btn")
                                .tooltip("Remove from cache")
                            )
                            del_btn.on("click.stop", lambda _ev, b_id=bid, t=title: self._confirm_remove_cached_book(b_id, t))

                        ui.label(title).classes("library-card-title")
                        if authors:
                            ui.label(authors).classes("library-card-author")

                        with ui.element("div").classes("library-card-footer"):
                            meta_line = f"{count_label} · {sub_prog}" if sub_prog else count_label
                            ui.label(meta_line).classes("subtle-meta text-xs truncate")
                            if pct is not None:
                                with ui.element("div").classes("library-progress-track"):
                                    ui.element("div").classes("library-progress-fill").style(f"width: {pct:.1f}%;")

    def show_library(self) -> None:
        self.book_generation += 1
        self.parse_paused = False
        self._bootstrap_done_book_id = None
        self._maybe_schedule_hc_sync()
        self._cancel_all_work()
        prev_prefetch = getattr(self, "_pdf_preview_prefetch_task", None)
        if prev_prefetch is not None and not prev_prefetch.done():
            prev_prefetch.cancel()
        self._pdf_preview_prefetch_task = None
        self._persist_reading_pos_bg()
        self.on_close_lookup()
        self.drawer.hide()
        self.in_library = True
        self.last_saved_pos = None
        self._last_page_jump_sig = None
        self._last_bookmark_active = None
        self.editing_note_key = None
        self.nav_back.clear()
        self.nav_forward.clear()
        clear_session_book(self.client.id)
        self.book_annotations = {"bookmarks": [], "highlights": []}
        self._annotations_base_snap = None
        self._annotations_base_book_id = None
        self._bookmarked_chapters: set[int] = set()
        if hasattr(self, "invalidate_search_cache"):
            self.invalidate_search_cache()
        self._search_cache_scope = None
        self.js(
            "window.minReader.clearCanvas();"
            "window.minReader.setProgress(0);"
            "window.minReader.setInLibrary(true);"
        )
        self.state.book = Book(book_id="", title="", source_format="epub")
        self.state.hardcover_book = None
        self.search_input.set_value("")
        self._clear_toc_state()
        self._refresh_notes_panel()
        self._set_reader_chrome(False)
        self.hc_btn.set_visibility(False)
        self._update_header_status(force=True)
        self.book_title_label.set_text("Library")
        self.library_view.set_visibility(True)
        asyncio.create_task(self._refresh_library_grid_async())

    async def _refresh_library_grid_async(self) -> None:
        self._lib_refresh_gen = getattr(self, "_lib_refresh_gen", 0) + 1
        my_gen = self._lib_refresh_gen
        target_lang = self.state.target_language
        books = await asyncio.to_thread(list_cached_books, target_lang)
        if my_gen != getattr(self, "_lib_refresh_gen", 0):
            return
        self.library_books_cache = books
        if self.in_library:
            self.refresh_library_grid()

    def _confirm_remove_cached_book(self, book_id: str, title: str) -> None:
        with ui.dialog() as dlg, ui.card().classes("p-5 max-w-sm"):
            ui.label(f"Remove “{title}”?").classes("text-base font-semibold")
            ui.label(
                "This deletes cached pages, bookmarks, highlights, and notes for this book."
            ).classes("subtle-meta text-sm mt-1")
            with ui.row().classes("w-full justify-end gap-2 mt-4"):
                ui.button("Cancel", on_click=dlg.close).props("flat dense no-caps")

                async def _do_delete() -> None:
                    dlg.close()
                    await self.remove_cached_book_async(book_id, title)

                ui.button("Remove", on_click=_do_delete).props("unelevated dense no-caps color=negative")
        dlg.open()

    async def remove_cached_book_async(self, book_id: str, title: str) -> None:
        await asyncio.to_thread(delete_cached_book, book_id)
        ui.notify(f"Removed “{title}” from cache", type="info")
        await self._refresh_library_grid_async()

    async def _open_book(self, book: Book, from_cache: bool, expected_gen: int) -> None:
        self.parse_paused = False
        self._bootstrap_done_book_id = None
        self.editing_note_key = None
        self._last_bookmark_active = None
        self.nav_back.clear()
        self.nav_forward.clear()
        self._cancel_hc_sync_debounce()
        register_media_items(book.media)
        self.state.book = book
        def _load_book_state() -> tuple[object, tuple[int, int], dict, bool]:
            hc = load_hardcover_link(book.book_id)
            pos = load_reading_position(book.book_id)
            ann = load_annotations(book.book_id)
            pdf_ok = book.source_format == "pdf" and has_pdf_source(book)
            return hc, pos, ann, pdf_ok

        hc_link, (pos_ch, pos_sent), loaded_ann, pdf_has_src = await asyncio.to_thread(_load_book_state)
        if expected_gen != self.book_generation:
            return
        self.state.hardcover_book = hc_link  # type: ignore[assignment]
        resume_sent = 0
        if (
            self.state.hardcover_token.strip()
            and self.state.hardcover_auto_sync
            and self.state.hardcover_book is not None
            and self.state.hardcover_book.progress_pages
        ):
            resume_ch = map_hc_page_to_chapter_idx(
                self.state.hardcover_book.progress_pages,
                self.state.hardcover_book.pages,
                len(book.chapters),
            )
        else:
            resume_ch, resume_sent = pos_ch, pos_sent
        resume_ch = min(resume_ch, max(0, len(book.chapters) - 1))
        self.state.chapter_idx = resume_ch
        self.opened_chapter_idx = resume_ch
        self.last_saved_pos = (book.book_id, resume_ch)
        logger.info(
            "Opened %r (%s, resume=%d/%d, cached=%s)",
            book.title,
            book.source_format,
            resume_ch + 1,
            len(book.chapters),
            from_cache,
        )
        self.book_annotations = loaded_ann
        self._annotations_base_book_id = book.book_id
        self._annotations_base_snap = {
            "bookmarks": [dict(b) for b in self.book_annotations["bookmarks"]],
            "highlights": [dict(h) for h in self.book_annotations["highlights"]],
        }
        self.invalidate_search_cache()
        self._rebuild_bookmark_index()
        self._hide_library()
        self.book_title_label.set_text(book.title)
        self.library_uploader.reset()
        self.search_input.set_value("")
        self.set_sidebar_tab("contents")
        self.refresh_chapter_list()
        self._refresh_notes_panel()
        if self.state.sidebar_open:
            self.drawer.show()
        else:
            self.drawer.hide()
        self._update_hc_visibility()
        if self.state.hardcover_token.strip() and book.book_id:
            if self.state.hardcover_book:
                asyncio.create_task(self._refresh_hc_state_bg(book.book_id))
            elif self.state.hardcover_auto_sync:
                asyncio.create_task(self._auto_link_hc_bg(book.book_id, book.title))

        prev_boot = getattr(self, "_bootstrap_task", None)
        if prev_boot is not None and not prev_boot.done():
            prev_boot.cancel()
        self._bootstrap_task = None
        if pdf_has_src:
            self._bootstrap_task = asyncio.create_task(self._bootstrap_structured_pages_bg(book))

        tts_engine.warmup_in_background(self.state.voice)

        await self.render_book_view(resume_ch)
        if expected_gen != self.book_generation:
            return
        if resume_sent > 0 and 0 <= resume_ch < len(book.chapters):
            resumed_ch = book.chapters[resume_ch]
            if resumed_ch.is_parsed and resumed_ch.sentences:
                clamped_sent = min(resume_sent, len(resumed_ch.sentences) - 1)
                self.state.sentence_idx = clamped_sent
                self.state.word_id = resumed_ch.sentences[clamped_sent].w0
                self.js(f"window.minReader.jumpToWord({resume_ch}, {self.state.word_id});")
        self._push_highlights_to_client()
        self._update_header_status("cached" if from_cache else "")

    async def _bootstrap_structured_pages_bg(self, book: Book) -> None:
        """Discover TOC, Index, and Glossary pages on book open, parse them first, and refine the sidebar TOC."""
        try:
            found = await asyncio.to_thread(discover_structured_pdf_pages, book)
            if self.state.book is not book:
                return
            toc_pages = found.get("toc") or []
            glossary_pages = found.get("glossary") or []
            index_pages = found.get("index") or []
            priority = [*toc_pages, *glossary_pages, *index_pages]
            if not priority:
                self._bootstrap_done_book_id = book.book_id
                return
            logger.info(
                "Prioritizing structured pages for %r: toc=%d, glossary=%d, index=%d",
                book.title,
                len(toc_pages),
                len(glossary_pages),
                len(index_pages),
            )
            self._set_priority_structured_pages(book, priority)
            if toc_pages and self.state.llm_config.url and not self.parse_paused:
                async def _queue_parse_toc(b: Book, p_idx: int) -> None:
                    if self.parse_paused or self.state.book is not b:
                        return
                    await self._parse_page(b, p_idx)

                updated = await refine_book_toc_with_llm_async(
                    book,
                    toc_pages,
                    llm_config=self.state.llm_config,
                    target_language=self.state.target_language,
                    should_stop=lambda: self.parse_paused or self.state.book is not book,
                    parse_page_fn=_queue_parse_toc,
                )
                if updated and self.state.book is book:
                    self.refresh_chapter_list()
            if not self.parse_paused and self.state.book is book:
                self._bootstrap_done_book_id = book.book_id
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.debug("Structured page bootstrap skipped for %r: %s", book.title, exc)
        finally:
            if getattr(self, "_bootstrap_task", None) is asyncio.current_task():
                self._bootstrap_task = None

    async def open_cached_book(self, book_id: str) -> None:
        self.book_generation += 1
        my_gen = self.book_generation
        self._cancel_all_work()
        book = await asyncio.to_thread(load_cached_book_or_default, book_id, self.state.target_language)
        if my_gen != self.book_generation:
            return
        if book is None or not book.chapters:
            ui.notify("Could not load cached book.", type="warning")
            await self._refresh_library_grid_async()
            return
        await self._open_book(book, from_cache=True, expected_gen=my_gen)

    async def handle_upload(self, e) -> None:
        self.book_generation += 1
        my_gen = self.book_generation
        self._cancel_all_work()
        try:
            filename = e.file.name
            self.header_spinner.set_visibility(True)
            self.book_title_label.set_text(f"Opening {Path(filename).stem}…")
            data = await e.file.read()

            book, from_cache = await asyncio.to_thread(
                parse_book_bytes,
                data,
                filename,
                self.state.target_language,
            )
            if my_gen != self.book_generation:
                return
            if not book.chapters:
                ui.notify("No readable text found in this document.", type="warning")
                return
            await self._open_book(book, from_cache=from_cache, expected_gen=my_gen)
        except asyncio.CancelledError:
            return
        except Exception as exc:
            if my_gen != self.book_generation:
                return
            logger.exception("Upload parse failed")
            ui.notify(f"Could not open file: {exc}", type="negative")
        finally:
            if my_gen == self.book_generation:
                if self.inflight_llm_count == 0:
                    self.header_spinner.set_visibility(False)
                if self.in_library:
                    self.book_title_label.set_text("Library")
