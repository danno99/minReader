"""Overlays & popovers: Lookup/Recap card, Hardcover sync, Original PDF preview, Appearance, Settings, Shortcuts."""

from __future__ import annotations

import asyncio
import html
import json
import logging

from nicegui import ui

from config import (
    ASSIST_PRESETS,
    COLOR_OVERLAY_OPTIONS,
    DEFAULT_LLM_URL,
    FONT_PRESETS,
    LANGUAGE_OPTIONS,
    LIGHT_THEMES,
    PDF_PREVIEW_DPI,
    THEME_OPTIONS,
    TTS_FOLLOW_OPTIONS,
    TTS_PACING_OPTIONS,
    font_css,
    save_settings,
)
from hardcover import (
    HardcoverBook,
    delete_hardcover_link,
    fetch_user_book_state_async,
    map_hc_page_to_chapter_idx,
    map_progress_to_hc_page,
    save_hardcover_link,
    search_books_async,
    sync_progress_async,
    verify_token_async,
)
from llm import ask_lookup_followup_async, explain_selection_async, summarize_chapter_async
from pdf_profile import build_book_profile, invalidate_book_profile, load_book_profile, override_icon_role
from routes import tts_engine
from storage import get_cached_pdf_doc, has_pdf_source, pdf_doc_lock, render_pdf_page_image, save_reading_position
from tts import verify_hf_token_async

logger = logging.getLogger(__name__)


class PanelsMixin:
    """Lookup/Recap overlay, Hardcover integration, Original PDF side-by-side preview, and popovers."""

    # --- Original PDF Side-by-Side Preview ---
    def _has_source_pdf(self) -> bool:
        return not self.in_library and self.state.book.source_format == "pdf" and has_pdf_source(self.state.book)

    def _update_pdf_preview_availability(self) -> None:
        avail = self._has_source_pdf()
        self.pdf_preview_btn.set_visibility(avail)
        self.reparse_page_btn.set_visibility(avail)
        if not avail and self.pdf_preview_open:
            self._set_pdf_preview_open(False)

    def _sync_pdf_preview(self, page_idx: int | None = None) -> None:
        if not self.pdf_preview_open or not self._has_source_pdf():
            return
        idx = self.state.chapter_idx if page_idx is None else page_idx
        if not (0 <= idx < len(self.state.book.chapters)):
            return
        key = (self.state.book.book_id, idx)
        if self.pdf_preview_shown == key:
            return
        self.pdf_preview_shown = key
        self.pdf_preview_title.set_text(f"Original PDF · Page {idx + 1} / {len(self.state.book.chapters)}")
        src = f"/api/pdf-page/{html.escape(self.state.book.book_id)}/{idx}"
        self.pdf_preview_body.set_content(
            f'<img src="{src}" alt="Original PDF page {idx + 1}" class="pdf-preview-img" />'
        )
        # Debounce speculative next-page 150-DPI pre-render so rapid scrolling doesn't spawn an unbounded render storm.
        prev_task = self._pdf_preview_prefetch_task
        if prev_task is not None and not prev_task.done():
            prev_task.cancel()
        if idx + 1 < len(self.state.book.chapters):
            book_id = self.state.book.book_id
            next_idx = idx + 1

            async def _prefetch_preview() -> None:
                await asyncio.sleep(0.25)
                if self.pdf_preview_open and self.state.book.book_id == book_id:
                    await asyncio.to_thread(render_pdf_page_image, book_id, next_idx, PDF_PREVIEW_DPI)

            self._pdf_preview_prefetch_task = asyncio.create_task(_prefetch_preview())

    def _set_pdf_preview_open(self, open_state: bool) -> None:
        if open_state and not self._has_source_pdf():
            open_state = False
        self.pdf_preview_open = open_state
        self.pdf_preview_card.set_visibility(open_state)
        self._set_toggle_cls(self.pdf_preview_btn, open_state, "is-active-toggle")
        if open_state:
            vw = self.state.pdf_preview_width_vw
            self.pdf_preview_card.style(f"flex-basis: {vw}vw; width: {vw}vw;")
            self._sync_pdf_preview()
        else:
            prev_task = getattr(self, "_pdf_preview_prefetch_task", None)
            if prev_task is not None and not prev_task.done():
                prev_task.cancel()
            self._pdf_preview_prefetch_task = None
            self.pdf_preview_shown = None

    def toggle_pdf_preview(self, _e=None) -> None:
        self._set_pdf_preview_open(not self.pdf_preview_open)

    def on_pdf_preview_resize(self, e) -> None:
        try:
            vw = int(round(float(e.args.get("width_vw", 32))))
        except (TypeError, ValueError):
            return
        self.state.pdf_preview_width_vw = max(22, min(62, vw))
        self.pdf_preview_card.style(f"flex-basis: {self.state.pdf_preview_width_vw}vw; width: {self.state.pdf_preview_width_vw}vw;")
        save_settings(self.state)

    # --- Dictionary / Explain / Chapter Recap Card ---
    def on_close_lookup(self, _e=None) -> None:
        self.lookup_generation += 1
        self.lookup_card.set_visibility(False)

    def on_escape_key(self, _e=None) -> None:
        if self.shortcuts_dialog.value:
            self.shortcuts_dialog.close()
        elif self.lookup_card.visible:
            self.on_close_lookup()
        elif self.pdf_preview_open:
            self._set_pdf_preview_open(False)

    def toggle_shortcuts(self, _e=None) -> None:
        if self.shortcuts_dialog.value:
            self.shortcuts_dialog.close()
        else:
            self.shortcuts_dialog.open()

    def _copy_lookup(self) -> None:
        self.js("window.minReader.copyLookupBody();")
        ui.notify("Copied explanation", type="positive", timeout=1500)

    def _open_lookup_session(self, title: str) -> int:
        self.lookup_generation += 1
        self.lookup_history = []
        self.lookup_html_parts = []
        self.lookup_title.set_text(title)
        self.lookup_body_html.set_content("")
        self.lookup_followup_input.set_value("")
        self.lookup_card.set_visibility(True)
        return self.lookup_generation

    def _set_lookup_html(self, html_chunk: str, *, append: bool) -> None:
        if append:
            self.lookup_html_parts.append(html_chunk)
            self.lookup_body_html.set_content("".join(self.lookup_html_parts))
        else:
            self.lookup_html_parts = [html_chunk]
            self.lookup_body_html.set_content(html_chunk)

    async def _run_lookup_call(self, my_gen: int, coro, *, append: bool) -> None:
        self.lookup_loading_row.set_visibility(True)
        self.lookup_inflight += 1
        try:
            await self._preempt_background_pages()
            answer_html, _raw_md, history = await coro
        except Exception as exc:
            if my_gen != self.lookup_generation:
                return
            self._set_lookup_html(f"<p><em>{html.escape(str(exc))}</em></p>", append=append)
            self.lookup_loading_row.set_visibility(False)
            return
        finally:
            self.lookup_inflight = max(0, self.lookup_inflight - 1)
            if self.lookup_inflight == 0:
                self._pump_queue(self.state.book)
        if my_gen != self.lookup_generation:
            return
        self.lookup_history = history
        self._set_lookup_html(answer_html, append=append)
        self.lookup_loading_row.set_visibility(False)

    async def on_lookup_request(self, e) -> None:
        sel = str(e.args.get("text") or "").strip()
        ctx = str(e.args.get("context") or "").strip()
        if not sel:
            return
        label = sel if len(sel) <= 90 else sel[:87] + "…"
        my_gen = self._open_lookup_session(f"“{label}”")
        await self._run_lookup_call(
            my_gen,
            explain_selection_async(
                sel,
                context=ctx,
                target_language=self.state.target_language,
                llm_config=self.state.llm_config,
            ),
            append=False,
        )

    async def on_lookup_followup(self, _e=None) -> None:
        q = str(self.lookup_followup_input.value or "").strip()
        if not q or not self.lookup_card.visible or self.lookup_inflight > 0:
            return
        self.lookup_followup_input.set_value("")
        ch = self.state.current_chapter
        page_ctx = " ".join(s.text for s in ch.sentences[:25]) if ch and ch.sentences else ""
        self.lookup_html_parts.append(f'<div class="lookup-followup-q">{html.escape(q)}</div>')
        self.lookup_body_html.set_content("".join(self.lookup_html_parts))
        await self._run_lookup_call(
            self.lookup_generation,
            ask_lookup_followup_async(
                self.lookup_history,
                q,
                page_context=page_ctx,
                llm_config=self.state.llm_config,
            ),
            append=True,
        )

    async def on_recap_chapter(self, _e=None) -> None:
        if self.in_library or not self.state.book.chapters:
            return
        ch = self.state.current_chapter
        if not ch:
            return
        total_in_group = 1
        parsed_in_group = 0
        if self.state.book.source_format == "pdf" and ch.group_title:
            g = ch.group_title
            chapters = self.state.book.chapters
            lo = self.state.chapter_idx
            while lo > 0 and chapters[lo - 1].group_title == g:
                lo -= 1
            hi = self.state.chapter_idx
            while hi + 1 < len(chapters) and chapters[hi + 1].group_title == g:
                hi += 1
            group_pages = chapters[lo : hi + 1]
            total_in_group = len(group_pages)
            parsed_pages = [c for c in group_pages if c.is_parsed and c.sentences]
            parsed_in_group = len(parsed_pages)
            chap_name = g
            chapter_text = "\n\n".join(" ".join(s.text for s in c.sentences) for c in parsed_pages)
        else:
            chap_name = ch.title
            chapter_text = " ".join(s.text for s in ch.sentences) if ch.is_parsed else ""
            parsed_in_group = 1 if chapter_text.strip() else 0

        if not chapter_text.strip():
            ui.notify("No parsed pages in this chapter to recap yet.", type="info")
            return

        short_name = chap_name if len(chap_name) <= 68 else chap_name[:65] + "…"
        suffix = f" ({parsed_in_group}/{total_in_group}p)" if total_in_group > 1 and parsed_in_group < total_in_group else ""
        logger.info("Recapping chapter %r (%d/%d pages)", chap_name, parsed_in_group, total_in_group)
        my_gen = self._open_lookup_session(f"✦ Recap: {short_name}{suffix}")
        await self._run_lookup_call(
            my_gen,
            summarize_chapter_async(
                chap_name,
                chapter_text,
                target_language=self.state.target_language,
                llm_config=self.state.llm_config,
            ),
            append=False,
        )

    # --- Hardcover.app Integration ---
    def _cancel_hc_sync_debounce(self) -> None:
        if self.hc_sync_debounce_task is not None and not self.hc_sync_debounce_task.done():
            self.hc_sync_debounce_task.cancel()
        self.hc_sync_debounce_task = None

    def _maybe_schedule_hc_sync(self, *, delay: float = 0.0) -> None:
        if not (
            self.state.hardcover_token.strip()
            and self.state.hardcover_book
            and self.state.hardcover_auto_sync
            and self.state.book.book_id
        ):
            return
        self._cancel_hc_sync_debounce()
        snap = (
            self.state.hardcover_token,
            self.state.hardcover_book,
            self.state.chapter_idx,
            len(self.state.book.chapters),
            self.state.book.book_id,
        )
        if delay <= 0:
            asyncio.create_task(self._auto_sync_hc(*snap))
            return

        async def _delayed() -> None:
            await asyncio.sleep(delay)
            await self._auto_sync_hc(*snap)

        self.hc_sync_debounce_task = asyncio.create_task(_delayed())

    def _update_hc_visibility(self) -> None:
        show = bool(self.state.hardcover_token.strip()) and bool(self.state.book.book_id) and not self.in_library
        try:
            self.hc_btn.set_visibility(show)
            if show:
                self.hc_btn.props(f'icon={"cloud_done" if self.state.hardcover_book else "cloud_queue"}')
        except Exception:
            pass

    async def _maybe_auto_jump_hc(self, expected_book_id: str, hc_book: HardcoverBook) -> None:
        if (
            not self.state.hardcover_auto_sync
            or self.state.book.book_id != expected_book_id
            or self.state.chapter_idx != self.opened_chapter_idx
            or self.state.is_playing
            or not hc_book.progress_pages
        ):
            return
        target_idx = map_hc_page_to_chapter_idx(
            hc_book.progress_pages, hc_book.pages, len(self.state.book.chapters)
        )
        if target_idx != self.state.chapter_idx:
            self.opened_chapter_idx = target_idx
            self.last_saved_pos = (expected_book_id, target_idx)
            await asyncio.to_thread(save_reading_position, expected_book_id, target_idx, 0)
            await self.render_chapter(target_idx, record_history=False)
            unit = "Page" if self.state.book.source_format == "pdf" else "Chapter"
            with self.client:
                ui.notify(f"Synced from Hardcover: {unit} {target_idx + 1}", type="info")

    async def _auto_link_hc_bg(self, expected_book_id: str, title: str) -> None:
        if not self.state.hardcover_token.strip() or not title.strip():
            return
        try:
            matches = await search_books_async(self.state.hardcover_token, title, limit=5)
            if not matches or self.state.book.book_id != expected_book_id or self.state.hardcover_book is not None:
                return
            t_words = {w for w in title.lower().replace("-", " ").split() if len(w) >= 3}
            best = matches[0]
            for m in matches:
                mt = m.title.lower()
                if mt == title.lower() or title.lower() in mt or mt in title.lower():
                    best = m
                    break
            m_words = {w for w in best.title.lower().replace("-", " ").split() if len(w) >= 3}
            if t_words and m_words and not (t_words & m_words):
                return
            try:
                best = await fetch_user_book_state_async(self.state.hardcover_token, best)
            except Exception:
                pass
            if self.state.book.book_id != expected_book_id:
                return
            self.state.hardcover_book = best
            save_hardcover_link(expected_book_id, best)
            self._update_hc_visibility()
            if best.progress_pages and best.progress_pages > 1:
                await self._maybe_auto_jump_hc(expected_book_id, best)
            else:
                with self.client:
                    ui.notify(f"Hardcover: linked “{best.title}”", type="info")
        except Exception as exc:
            logger.debug("Hardcover auto-link skipped: %s", exc)

    async def _refresh_hc_state_bg(self, expected_book_id: str) -> None:
        if not self.state.hardcover_token.strip() or not self.state.hardcover_book:
            return
        try:
            updated = await fetch_user_book_state_async(self.state.hardcover_token, self.state.hardcover_book)
            if self.state.book.book_id == expected_book_id:
                self.state.hardcover_book = updated
                save_hardcover_link(expected_book_id, updated)
                await self._maybe_auto_jump_hc(expected_book_id, updated)
        except Exception as exc:
            logger.debug("Hardcover background state refresh skipped: %s", exc)

    async def _auto_sync_hc(
        self,
        token: str,
        hc_book: HardcoverBook,
        chapter_idx: int,
        total_chapters: int,
        book_sha: str,
    ) -> None:
        if not token.strip() or not hc_book:
            return
        hc_page_est, _ = map_progress_to_hc_page(chapter_idx, total_chapters, hc_book.pages)
        if hc_book.progress_pages == hc_page_est:
            return
        try:
            updated, hc_page, pct = await sync_progress_async(token, hc_book, chapter_idx, total_chapters)
            save_hardcover_link(book_sha, updated)
            if self.state.book.book_id == book_sha:
                self.state.hardcover_book = updated
            logger.info("Auto-synced Hardcover: p.%d (%d%%)", hc_page, pct)
        except Exception as exc:
            logger.warning("Hardcover auto-sync failed: %s", exc)

    async def _sync_hc_now(self, mark_finished: bool = False) -> None:
        if not self.state.hardcover_token.strip() or not self.state.hardcover_book:
            return
        try:
            updated, hc_page, pct = await sync_progress_async(
                self.state.hardcover_token,
                self.state.hardcover_book,
                self.state.chapter_idx,
                len(self.state.book.chapters),
                mark_finished=mark_finished,
                force_refresh=True,
            )
            self.state.hardcover_book = updated
            save_hardcover_link(self.state.book.book_id, updated)
            total_str = f"/{updated.pages}" if updated.pages else ""
            verb = "Marked finished" if mark_finished else f"Synced p.{hc_page}{total_str} ({pct}%)"
            ui.notify(f"Hardcover: {verb}", type="positive")
            self._refresh_hc_menu()
        except Exception as exc:
            ui.notify(f"Hardcover sync failed: {exc}", type="negative")

    async def _link_hc_book(self, hc_book: HardcoverBook) -> None:
        try:
            hc_book = await fetch_user_book_state_async(self.state.hardcover_token, hc_book)
        except Exception:
            pass
        self.state.hardcover_book = hc_book
        save_hardcover_link(self.state.book.book_id, hc_book)
        self._update_hc_visibility()
        ui.notify(f"Linked to “{hc_book.title}” on Hardcover", type="positive")
        self._refresh_hc_menu()

    def _unlink_hc_book(self) -> None:
        delete_hardcover_link(self.state.book.book_id)
        self.state.hardcover_book = None
        self._update_hc_visibility()
        self._refresh_hc_menu()

    async def _jump_to_hc_progress(self) -> None:
        hc_book = self.state.hardcover_book
        if not hc_book or not hc_book.progress_pages:
            return
        target_idx = map_hc_page_to_chapter_idx(
            hc_book.progress_pages, hc_book.pages, len(self.state.book.chapters)
        )
        await self.render_chapter(target_idx)

    def _refresh_hc_menu(self) -> None:
        self.hc_menu_container.clear()
        with self.hc_menu_container:
            ui.label("Hardcover.app").classes("aa-section-label m-0")
            hc_book = self.state.hardcover_book
            if hc_book is not None:
                ui.link(hc_book.title, hc_book.url, new_tab=True).classes(
                    "text-sm font-semibold no-underline hover:underline"
                ).style("color: var(--accent);")
                meta_parts = [p for p in (hc_book.authors, f"{hc_book.pages} pages" if hc_book.pages else "") if p]
                if meta_parts:
                    ui.label(" · ".join(meta_parts)).classes("subtle-meta")
                is_finished = hc_book.status_id == 3
                if is_finished:
                    ui.label("Status: Finished on Hardcover").classes("subtle-meta")
                elif hc_book.progress_pages:
                    total_s = f" / {hc_book.pages}" if hc_book.pages else ""
                    ui.label(f"Saved on Hardcover: p.{hc_book.progress_pages}{total_s}").classes("subtle-meta")

                with ui.row().classes("w-full gap-1.5 pt-1"):
                    if is_finished:
                        ui.button(
                            "Resume Reading", icon="undo", on_click=lambda: self._sync_hc_now(False)
                        ).props("unelevated dense no-caps size=sm color=primary").classes("flex-1 text-xs")
                    else:
                        ui.button(
                            "Sync Now", icon="sync", on_click=lambda: self._sync_hc_now(False)
                        ).props("unelevated dense no-caps size=sm color=primary").classes("flex-1 text-xs")
                        ui.button(
                            "Finished", icon="check", on_click=lambda: self._sync_hc_now(True)
                        ).props("flat dense no-caps size=sm").classes("control-pill px-2.5 text-xs")

                if hc_book.progress_pages:
                    ui.button(
                        f"Jump to Hardcover (p.{hc_book.progress_pages})",
                        icon="shortcut",
                        on_click=self._jump_to_hc_progress,
                    ).props("flat dense no-caps size=sm").classes("w-full control-pill text-xs")

                ui.button("Unlink book", on_click=self._unlink_hc_book).props(
                    "flat dense no-caps size=xs"
                ).classes("subtle-meta self-end")
            else:
                hc_results = ui.column().classes("w-full gap-1 max-h-56 overflow-y-auto")

                async def _do_hc_search() -> None:
                    q = (hc_search_inp.value or "").strip()
                    if not q:
                        return
                    hc_results.clear()
                    with hc_results:
                        ui.label("Searching Hardcover…").classes("subtle-meta")
                    try:
                        matches = await search_books_async(self.state.hardcover_token, q, limit=6)
                    except Exception as exc:
                        hc_results.clear()
                        with hc_results:
                            ui.label(str(exc)).classes("text-xs text-red-400")
                        return
                    hc_results.clear()
                    with hc_results:
                        if not matches:
                            ui.label("No matching books found.").classes("subtle-meta")
                            return
                        for m in matches:
                            sub = " · ".join(p for p in (m.authors, f"{m.pages}p" if m.pages else "") if p)
                            with ui.element("div").classes("search-result-item").on(
                                "click", lambda _ev, b=m: self._link_hc_book(b)
                            ):
                                ui.label(m.title).classes("text-xs font-semibold leading-tight")
                                if sub:
                                    ui.label(sub).classes("subtle-meta")

                with ui.row().classes("w-full items-center gap-1 no-wrap"):
                    hc_search_inp = (
                        ui.input(value=self.state.book.title, placeholder="Search title on Hardcover…")
                        .props("dense outlined")
                        .classes("flex-1 text-xs")
                    )
                    hc_search_inp.on("keydown.enter", _do_hc_search)
                    ui.button(icon="search", on_click=_do_hc_search).props("flat round dense size=sm")
                hc_results.move(self.hc_menu_container)

    # --- Typography, Themes & Settings Popovers ---
    def set_theme(self, theme: str) -> None:
        self.state.theme = theme
        save_settings(self.state)
        if theme not in LIGHT_THEMES:
            self.dark_mode.enable()
        else:
            self.dark_mode.disable()
        for name, dot_btn in self.theme_dots.items():
            self._set_toggle_cls(dot_btn, name == theme, "active-theme")
        self.js(f"window.minReader.applyTheme({json.dumps(theme)});")

    def _apply_typography(self) -> None:
        s = self.state
        self._set_toggle_cls(self.canvas_html, s.para_style == "indented", "para-indented")
        self._set_toggle_cls(self.canvas_html, bool(s.two_column), "two-column")
        self.js(
            f"window.minReader.applyTypography("
            f"{json.dumps(font_css(s.font_name))}, "
            f"{s.font_size}, "
            f"{json.dumps(s.max_width)}, "
            f"{s.line_height:.2f}, "
            f"{json.dumps(s.text_align)});"
        )
        self.js(f"window.minReader.setTtsFollowStyle({json.dumps(s.tts_follow_style)});")
        self.js(
            f"window.minReader.applyReadingAssist("
            f"{{bionic:{'true' if s.bionic_reading else 'false'},"
            f"letterSpacing:{s.letter_spacing:.3f},"
            f"wordSpacing:{s.word_spacing:.3f},"
            f"cursorRuler:{'true' if s.cursor_ruler else 'false'},"
            f"colorOverlay:{json.dumps(s.color_overlay)},"
            f"textContrast:{json.dumps(s.text_contrast)},"
            f"revealDim:{json.dumps(s.reveal_dim)},"
            f"dimImages:{'true' if s.dim_images else 'false'},"
            f"warmth:{int(s.warmth)}}});"
        )

    def on_tts_follow_change(self, e) -> None:
        if getattr(self, "_syncing_assist", False) or not e.value:
            return
        self.state.tts_follow_style = str(e.value)
        save_settings(self.state)
        self.js(f"window.minReader.setTtsFollowStyle({json.dumps(self.state.tts_follow_style)});")

    def on_assist_toggle(self, attr: str, value: bool) -> None:
        if getattr(self, "_syncing_assist", False):
            return
        setattr(self.state, attr, bool(value))
        save_settings(self.state)
        self._apply_typography()

    def apply_assist_preset(self, preset_key: str) -> None:
        preset = ASSIST_PRESETS.get(preset_key)
        if not preset:
            return
        self._syncing_assist = True
        try:
            for k, v in preset.items():
                if k != "label":
                    setattr(self.state, k, v)
            if preset_key == "dyslexia" and "Lexend (Assist)" in FONT_PRESETS:
                self.state.font_name = "Lexend (Assist)"
                if hasattr(self, "font_select"):
                    self.font_select.set_value(self.state.font_name)
            if hasattr(self, "_sync_assist_controls"):
                self._sync_assist_controls()
        finally:
            self._syncing_assist = False
        save_settings(self.state)
        self._apply_typography()

    def on_font_change(self, e) -> None:
        if getattr(self, "_syncing_assist", False) or not e.value:
            return
        self.state.font_name = str(e.value)
        save_settings(self.state)
        self._apply_typography()

    async def load_local_fonts(self, silent_only: bool = False) -> None:
        flag = "true" if silent_only else "false"
        try:
            res = await self.client.run_javascript(f"window.minReader.loadLocalFonts({flag});", timeout=15.0)
        except Exception:
            return
        if not isinstance(res, dict) or not res.get("supported"):
            if not silent_only:
                ui.notify("Local font discovery requires a Chromium browser (Chrome, Edge, Brave).", type="info")
            return
        families = res.get("families") or []
        if not families:
            if not silent_only:
                msg = res.get("error") or "No local fonts returned (permission may have been denied)."
                ui.notify(msg, type="warning")
            return
        merged = list(FONT_PRESETS.keys()) + [f for f in families if f not in FONT_PRESETS]
        if self.state.font_name not in merged:
            merged.append(self.state.font_name)
        self.font_select.set_options(merged, value=self.state.font_name)
        if not silent_only:
            ui.notify(f"Loaded {len(families)} local system fonts", type="positive")

    def adjust_font_size(self, delta: int) -> None:
        self.state.font_size = max(14, min(30, self.state.font_size + delta))
        self.font_size_label.set_text(f"{self.state.font_size}px")
        save_settings(self.state)
        self._apply_typography()

    def _build_appearance_popover(self) -> None:
        assist_seg_syncs: list = []

        def _is_seg_active(current: object, opt_val: object) -> bool:
            return (
                abs(current - opt_val) < 0.01
                if isinstance(opt_val, float) and isinstance(current, (int, float))
                else current == opt_val
            )

        def _add_segmented_control(
            title: str,
            attr: str,
            options: tuple[tuple[str, object], ...],
            *,
            apply_ui: bool = True,
            register_sync: list | None = None,
        ) -> None:
            btns: list[tuple[object, ui.button]] = []

            def _sync_btns() -> None:
                cur = getattr(self.state, attr)
                for opt_val, b in btns:
                    self._set_toggle_cls(b, _is_seg_active(cur, opt_val))

            def _select(val: object) -> None:
                setattr(self.state, attr, val)
                _sync_btns()
                save_settings(self.state)
                if apply_ui:
                    self._apply_typography()

            current = getattr(self.state, attr)
            with ui.column().classes("w-full gap-1"):
                ui.label(title).classes("aa-section-label")
                with ui.element("div").classes("control-pill w-full justify-between"):
                    for label, val in options:
                        cls = "mode-btn flex-1 active-mode" if _is_seg_active(current, val) else "mode-btn flex-1"
                        btn = ui.button(label, on_click=lambda v=val: _select(v)).props("flat dense no-caps").classes(cls)
                        btns.append((val, btn))
            if register_sync is not None:
                register_sync.append(_sync_btns)

        self.theme_dots: dict[str, ui.element] = {}
        with ui.button("Aa").props("flat dense no-caps").classes(
            "control-pill px-3 py-1 text-xs font-semibold"
        ).tooltip("Appearance (Typography & Themes)"):
            with ui.menu().props('anchor="bottom right" self="top right"').classes("aa-menu"):
                def _set_aa_tab(which: str) -> None:
                    self._set_toggle_cls(aa_text_tab_btn, which == "text")
                    self._set_toggle_cls(aa_theme_tab_btn, which == "themes")
                    self._set_toggle_cls(aa_assist_tab_btn, which == "assist")
                    aa_text_panel.set_visibility(which == "text")
                    aa_theme_panel.set_visibility(which == "themes")
                    aa_assist_panel.set_visibility(which == "assist")

                with ui.column().classes("w-full gap-3"):
                    with ui.element("div").classes("control-pill w-full justify-between"):
                        aa_text_tab_btn = ui.button(
                            "Typography", on_click=lambda: _set_aa_tab("text")
                        ).props("flat dense no-caps").classes("mode-btn flex-1 active-mode")
                        aa_theme_tab_btn = ui.button(
                            "Themes", on_click=lambda: _set_aa_tab("themes")
                        ).props("flat dense no-caps").classes("mode-btn flex-1")
                        aa_assist_tab_btn = ui.button(
                            "Assist", on_click=lambda: _set_aa_tab("assist")
                        ).props("flat dense no-caps").classes("mode-btn flex-1")

                    with ui.column().classes("w-full gap-3") as aa_text_panel:
                        initial_fonts = list(FONT_PRESETS.keys())
                        if self.state.font_name not in initial_fonts:
                            initial_fonts.append(self.state.font_name)
                        with ui.column().classes("w-full gap-1"):
                            ui.label("Font").classes("aa-section-label")
                            with ui.row().classes("w-full items-center gap-1 no-wrap"):
                                self.font_select = ui.select(
                                    options=initial_fonts,
                                    value=self.state.font_name,
                                    on_change=self.on_font_change,
                                ).props("dense outlined options-dense").classes("flex-1 text-xs")
                                ui.button(icon="font_download", on_click=lambda: self.load_local_fonts(False)).props(
                                    "flat round dense size=sm"
                                ).tooltip("Load local system fonts")

                        with ui.row().classes("w-full items-center justify-between"):
                            ui.label("Size").classes("aa-section-label m-0")
                            with ui.element("div").classes("control-pill gap-1"):
                                ui.button("A-", on_click=lambda: self.adjust_font_size(-1)).props(
                                    "flat dense no-caps"
                                ).classes("mode-btn")
                                self.font_size_label = ui.label(f"{self.state.font_size}px").classes(
                                    "subtle-meta px-1.5 font-medium"
                                )
                                ui.button("A+", on_click=lambda: self.adjust_font_size(1)).props(
                                    "flat dense no-caps"
                                ).classes("mode-btn")

                        _add_segmented_control("Width", "max_width", (("Narrow", "50cqi"), ("Medium", "66cqi"), ("Wide", "82cqi"), ("Full", "98cqi")))
                        _add_segmented_control("Line Spacing", "line_height", (("Compact", 1.5), ("Normal", 1.78), ("Airy", 2.05)))
                        _add_segmented_control("Alignment", "text_align", (("Left", "left"), ("Justify", "justify")))
                        _add_segmented_control("Paragraphs", "para_style", (("Spaced", "spaced"), ("Book Indent", "indented")))
                        _add_segmented_control("Layout", "two_column", (("Single", False), ("2-Page Spread", True)))

                    with ui.column().classes("w-full gap-2.5") as aa_theme_panel:
                        for section_label, want_dark in (("Dark", True), ("Light", False)):
                            ui.label(section_label).classes("aa-section-label m-0")
                            with ui.element("div").classes("theme-grid"):
                                for t_name, t_label, is_dark, t_bg, t_surf, t_fg, t_acc in THEME_OPTIONS:
                                    if is_dark != want_dark:
                                        continue
                                    active_cls = "theme-card active-theme" if self.state.theme == t_name else "theme-card"
                                    with ui.element("div").classes(active_cls).style(
                                        f"background-color: {t_bg}; color: {t_fg};"
                                    ).on("click", lambda _ev, n=t_name: self.set_theme(n)) as card:
                                        with ui.element("div").classes("theme-card-top"):
                                            ui.label(t_label).classes("theme-card-name").style(f"color: {t_fg};")
                                            ui.label("Aa").classes("theme-card-aa").style(
                                                f"background-color: {t_surf}; color: {t_acc};"
                                            )
                                        with ui.element("div").classes("theme-card-dots"):
                                            for hex_c in (t_surf, t_fg, t_acc):
                                                ui.element("span").classes("theme-card-dot").style(
                                                    f"background-color: {hex_c};"
                                                )
                                    self.theme_dots[t_name] = card
                    aa_theme_panel.set_visibility(False)

                    with ui.column().classes("w-full gap-3") as aa_assist_panel:
                        with ui.column().classes("w-full gap-1"):
                            ui.label("Quick Presets").classes("aa-section-label")
                            with ui.row().classes("w-full gap-1 flex-wrap"):
                                for p_key, p_cfg in ASSIST_PRESETS.items():
                                    ui.button(
                                        str(p_cfg["label"]),
                                        on_click=lambda _ev, pk=p_key: self.apply_assist_preset(pk),
                                    ).props("flat dense no-caps").classes("mode-btn")

                        with ui.column().classes("w-full gap-1"):
                            ui.label("Read-Along Style").classes("aa-section-label")
                            assist_follow_sel = ui.select(
                                options=dict(TTS_FOLLOW_OPTIONS),
                                value=self.state.tts_follow_style,
                                on_change=self.on_tts_follow_change,
                            ).props("dense outlined options-dense").classes("w-full text-xs")

                        _add_segmented_control(
                            "Comfort Pacing",
                            "tts_pacing",
                            tuple((lbl, k) for k, lbl, _ in TTS_PACING_OPTIONS),
                            apply_ui=False,
                            register_sync=assist_seg_syncs,
                        )

                        _add_segmented_control(
                            "Letter Spacing",
                            "letter_spacing",
                            (("Normal", 0.0), ("Wide", 0.04), ("Wider", 0.08)),
                            register_sync=assist_seg_syncs,
                        )
                        _add_segmented_control(
                            "Word Spacing",
                            "word_spacing",
                            (("Normal", 0.0), ("Wide", 0.12), ("Wider", 0.24)),
                            register_sync=assist_seg_syncs,
                        )

                        overlay_btns: list[tuple[str, ui.button]] = []

                        def _select_overlay(val: str) -> None:
                            self.state.color_overlay = val
                            for opt_val, b in overlay_btns:
                                self._set_toggle_cls(b, opt_val == val)
                            save_settings(self.state)
                            self._apply_typography()

                        with ui.column().classes("w-full gap-1"):
                            ui.label("Color Overlay").classes("aa-section-label")
                            with ui.row().classes("w-full gap-1 flex-wrap"):
                                for o_key, o_label, o_bg in COLOR_OVERLAY_OPTIONS:
                                    is_act = self.state.color_overlay == o_key
                                    cls = "mode-btn active-mode" if is_act else "mode-btn"
                                    btn = ui.button(
                                        o_label,
                                        on_click=lambda _ev, v=o_key: _select_overlay(v),
                                    ).props("flat dense no-caps").classes(cls)
                                    if o_key != "off":
                                        swatch = o_bg.rsplit(",", 1)[0] + ", 0.75)"
                                        btn.style(f"border-bottom: 3px solid {swatch};")
                                    overlay_btns.append((o_key, btn))

                        _add_segmented_control(
                            "Text Contrast",
                            "text_contrast",
                            (("Full", "full"), ("Soft", "soft"), ("Muted", "muted")),
                            register_sync=assist_seg_syncs,
                        )
                        _add_segmented_control(
                            "Reveal Dim",
                            "reveal_dim",
                            (("Subtle", "subtle"), ("Medium", "medium"), ("Strong", "strong")),
                            register_sync=assist_seg_syncs,
                        )

                        with ui.column().classes("w-full gap-1"):
                            with ui.row().classes("w-full items-center justify-between"):
                                ui.label("Warmth").classes("aa-section-label m-0")
                                warmth_lbl = ui.label(f"{int(self.state.warmth)}%").classes("subtle-meta text-xs")

                            def _on_warmth_change(e) -> None:
                                if getattr(self, "_syncing_assist", False):
                                    return
                                val = max(0, min(100, int(e.value or 0)))
                                self.state.warmth = val
                                warmth_lbl.set_text(f"{val}%")
                                save_settings(self.state)
                                self._apply_typography()

                            warmth_slider = ui.slider(
                                min=0, max=100, step=5, value=int(self.state.warmth), on_change=_on_warmth_change
                            ).props("dense").classes("w-full")

                        with ui.column().classes("w-full gap-2 pt-1"):
                            bionic_sw = ui.switch(
                                "Bionic Anchor (bold word starts)",
                                value=bool(self.state.bionic_reading),
                                on_change=lambda e: self.on_assist_toggle("bionic_reading", e.value),
                            ).props("dense").classes("text-xs")
                            cursor_sw = ui.switch(
                                "Cursor Reading Ruler",
                                value=bool(self.state.cursor_ruler),
                                on_change=lambda e: self.on_assist_toggle("cursor_ruler", e.value),
                            ).props("dense").classes("text-xs")
                            dim_sw = ui.switch(
                                "Dim Images & PDF Preview",
                                value=bool(self.state.dim_images),
                                on_change=lambda e: self.on_assist_toggle("dim_images", e.value),
                            ).props("dense").classes("text-xs")

                        def _sync_assist_ui() -> None:
                            assist_follow_sel.set_value(self.state.tts_follow_style)
                            bionic_sw.set_value(bool(self.state.bionic_reading))
                            cursor_sw.set_value(bool(self.state.cursor_ruler))
                            dim_sw.set_value(bool(self.state.dim_images))
                            warmth_slider.set_value(int(self.state.warmth))
                            warmth_lbl.set_text(f"{int(self.state.warmth)}%")
                            for opt_val, b in overlay_btns:
                                self._set_toggle_cls(b, opt_val == self.state.color_overlay)
                            for sync_fn in assist_seg_syncs:
                                sync_fn()

                        self._sync_assist_controls = _sync_assist_ui
                    aa_assist_panel.set_visibility(False)

    def _build_settings_popover(self) -> None:
        def _bind_setting(attr: str, transform, after=None):
            def _handler(e) -> None:
                setattr(self.state, attr, transform(e.value))
                save_settings(self.state)
                if after:
                    after()
            return _handler

        def _after_bg_parse() -> None:
            if not self.in_library and self.state.book.source_format == "pdf":
                if self.state.background_parse:
                    self._enqueue_full_book(self.state.book)
                else:
                    self.pending_pages.clear()
                    self._update_header_status()

        def _after_hf_token() -> None:
            tts_engine.set_hf_token(self.state.hf_token)
            self.state.loaded_synth = None

        async def _test_hc_token() -> None:
            try:
                username = await verify_token_async(self.state.hardcover_token)
                ui.notify(f"Connected to Hardcover as @{username}", type="positive")
            except Exception as exc:
                ui.notify(f"Hardcover error: {exc}", type="negative")

        async def _test_hf_token() -> None:
            try:
                username, has_cloning = await verify_hf_token_async(self.state.hf_token)
                if has_cloning is True:
                    ui.notify(f"Connected to Hugging Face as @{username} (voice cloning unlocked)", type="positive")
                elif has_cloning is False:
                    ui.notify(
                        f"Connected as @{username}, but accept kyutai/pocket-tts terms on Hugging Face to enable voice cloning",
                        type="warning",
                        timeout=8000,
                    )
                else:
                    ui.notify(f"Connected to Hugging Face as @{username}", type="positive")
            except Exception as exc:
                ui.notify(f"Hugging Face error: {exc}", type="negative")

        def _strip(v) -> str:
            return (v or "").strip()

        with ui.button(icon="tune", on_click=self._refresh_book_profile_panel).props("flat round dense size=sm").tooltip("Settings"):
            with ui.menu().props('anchor="bottom right" self="top right"').classes("aa-menu settings-menu"):
                with ui.column().classes("w-full gap-2"):
                    ui.label("LLM API & Translation").classes("aa-section-label m-0")
                    ui.input(
                        label="Base URL",
                        value=self.state.llm_url,
                        on_change=_bind_setting("llm_url", lambda v: _strip(v) or DEFAULT_LLM_URL),
                    ).props("dense outlined debounce=300").classes("w-full text-xs")

                    ui.input(
                        label="Model (optional)",
                        value=self.state.llm_model,
                        on_change=_bind_setting("llm_model", _strip),
                    ).props("dense outlined debounce=300").classes("w-full text-xs")

                    ui.input(
                        label="API Key (optional)",
                        value=self.state.llm_api_key,
                        password=True,
                        password_toggle_button=True,
                        on_change=_bind_setting("llm_api_key", _strip),
                    ).props("dense outlined debounce=300").classes("w-full text-xs")

                    ui.select(
                        label="PDF Translation",
                        options=LANGUAGE_OPTIONS,
                        value=self.state.target_language,
                        on_change=self.on_language_change,
                    ).props("dense outlined options-dense").classes("w-full text-xs")

                    ui.switch(
                        "Background-parse full book",
                        value=self.state.background_parse,
                        on_change=_bind_setting("background_parse", bool, _after_bg_parse),
                    ).props("dense size=xs color=primary").classes("text-xs opacity-85")

                    ui.switch(
                        "Smart hybrid PDF parsing (faster)",
                        value=self.state.smart_hybrid,
                        on_change=_bind_setting("smart_hybrid", bool),
                    ).props("dense size=xs color=primary").classes("text-xs opacity-85").tooltip(
                        "Direct zero-LLM Markdown on prose, code, figures & callouts; table-only Vision on tables; full Vision on scans/math"
                    )

                    ui.separator().classes("my-1 opacity-20")
                    ui.label("Hardcover.app").classes("aa-section-label m-0")

                    with ui.row().classes("w-full items-center gap-1 no-wrap"):
                        ui.input(
                            label="API Token (optional)",
                            value=self.state.hardcover_token,
                            password=True,
                            password_toggle_button=True,
                            on_change=_bind_setting("hardcover_token", _strip, self._update_hc_visibility),
                        ).props("dense outlined debounce=300").classes("flex-1 text-xs")
                        ui.button("Test", on_click=_test_hc_token).props(
                            "flat dense no-caps size=sm"
                        ).classes("control-pill px-2 text-xs")

                    ui.switch(
                        "Auto-link & sync",
                        value=self.state.hardcover_auto_sync,
                        on_change=_bind_setting("hardcover_auto_sync", bool),
                    ).props("dense size=xs color=primary").classes("text-xs opacity-85")

                    ui.separator().classes("my-1 opacity-20")
                    ui.label("Pocket TTS").classes("aa-section-label m-0")

                    with ui.row().classes("w-full items-center gap-1 no-wrap"):
                        ui.input(
                            label="HF Token (optional)",
                            value=self.state.hf_token,
                            password=True,
                            password_toggle_button=True,
                            on_change=_bind_setting("hf_token", _strip, _after_hf_token),
                        ).props("dense outlined debounce=300").classes("flex-1 text-xs").tooltip("Only needed for voice cloning")
                        ui.button("Test", on_click=_test_hf_token).props(
                            "flat dense no-caps size=sm"
                        ).classes("control-pill px-2 text-xs")

                    with ui.column().classes("w-full gap-1.5") as self.book_profile_section:
                        ui.separator().classes("my-1 opacity-20")
                        with ui.row().classes("w-full items-center justify-between no-wrap"):
                            ui.label("PDF Book Profile").classes("aa-section-label m-0")
                            ui.button(
                                "Rebuild",
                                icon="refresh",
                                on_click=self._rebuild_book_profile_and_reparse,
                            ).props("flat dense no-caps size=xs").classes("control-pill px-2 text-xs")
                        self.book_profile_summary = ui.label("").classes("text-xs opacity-75 leading-snug")
                        self.book_profile_icons_box = ui.column().classes("w-full gap-1")
                    self.book_profile_section.set_visibility(False)

                    with ui.column().classes("w-full gap-1.5") as self.export_book_section:
                        ui.separator().classes("my-1 opacity-20")
                        ui.label("Export Book").classes("aa-section-label m-0")
                        with ui.row().classes("w-full items-center gap-1.5 no-wrap"):
                            ui.button(
                                "Markdown (.md)",
                                icon="description",
                                on_click=lambda: self._export_current_book("md"),
                            ).props("flat dense no-caps size=sm").classes("control-pill flex-1 text-xs")
                            ui.button(
                                "EPUB (.epub)",
                                icon="auto_stories",
                                on_click=lambda: self._export_current_book("epub"),
                            ).props("flat dense no-caps size=sm").classes("control-pill flex-1 text-xs")
                    self.export_book_section.set_visibility(False)

                    ui.separator().classes("my-1 opacity-20")
                    ui.button("Keyboard Shortcuts (?)", icon="keyboard", on_click=self.toggle_shortcuts).props(
                        "flat dense no-caps size=sm"
                    ).classes("w-full control-pill text-xs")

    def _refresh_book_profile_panel(self) -> None:
        """Populate the compact PDF Book Profile summary and learned-icon role overrides in Settings."""
        book = self.state.book
        is_pdf = bool(not self.in_library and book.book_id and book.source_format == "pdf" and has_pdf_source(book))
        self.book_profile_section.set_visibility(is_pdf)
        if not is_pdf:
            return
        prof = load_book_profile(book.book_id)
        if prof is None:
            self.book_profile_summary.set_text("Profile builds automatically on first page parse.")
            self.book_profile_icons_box.clear()
            return
        parts = [f"Body {prof.body_size:.1f}pt"]
        hdr_f = max(prof.even_margins.top_cutoff_frac, prof.odd_margins.top_cutoff_frac)
        ftr_f = min(prof.even_margins.bottom_cutoff_frac, prof.odd_margins.bottom_cutoff_frac)
        if hdr_f > 0.0:
            parts.append(f"Header top {round(hdr_f * 100)}%")
        if ftr_f < 1.0:
            parts.append(f"Footer bottom {round((1.0 - ftr_f) * 100)}%")
        if prof.primary_code_langs:
            parts.append("Code: " + ", ".join(prof.primary_code_langs))
        self.book_profile_summary.set_text(" · ".join(parts))

        self.book_profile_icons_box.clear()
        with self.book_profile_icons_box:
            if not prof.icons:
                ui.label("No recurring margin icons detected.").classes("text-xs opacity-55")
            else:
                for ic in prof.icons[:8]:
                    with ui.row().classes("w-full items-center justify-between gap-2 no-wrap"):
                        if ic.thumb_b64:
                            ui.html(
                                f'<img src="data:image/png;base64,{ic.thumb_b64}" '
                                'style="width:24px;height:24px;object-fit:contain;background:#fff;border-radius:4px;padding:1px;" />',
                                sanitize=False,
                            )
                        ui.label(f"{ic.source} ({ic.occurrences}×)").classes("text-xs opacity-75 flex-1 truncate")

                        def _on_role(e, _icon_id: str = ic.icon_id) -> None:
                            new_role = str(e.value or "Note")
                            if override_icon_role(book.book_id, _icon_id, new_role) is not None:
                                ui.notify(f"Icon updated to {new_role}. Re-parsing page…", type="positive")
                                asyncio.create_task(self._reparse_current_smart())

                        ui.select(
                            ["Note", "Tip", "Warning", "Ignore"],
                            value=ic.role,
                            on_change=_on_role,
                        ).props("dense borderless options-dense").classes("text-xs w-24")

    async def _reparse_current_smart(self) -> None:
        """Re-parse the current PDF page using the BookProfile + smart hybrid layout engine."""
        if await self._reparse_current_page(force_vision=False):
            self._refresh_book_profile_panel()

    async def _rebuild_book_profile_and_reparse(self) -> None:
        """Re-scan the current PDF's layout profile from scratch and re-parse the current page."""
        book = self.state.book
        if self.in_library or not book.book_id or book.source_format != "pdf" or not has_pdf_source(book):
            return
        invalidate_book_profile(book.book_id)

        def _rebuild() -> None:
            with pdf_doc_lock:
                doc = get_cached_pdf_doc(book.book_id, pdf_bytes=book.pdf_bytes)
                if doc is not None:
                    toc_titles = [t for _lv, t, _p in book.toc[:60]] if book.toc else []
                    build_book_profile(doc, book.book_id, title=book.title, toc_titles=toc_titles)

        await asyncio.to_thread(_rebuild)
        self._refresh_book_profile_panel()
        await self._reparse_current_smart()
        ui.notify("Rebuilt PDF Book Profile and re-parsed current page.", type="positive")

    def _build_pdf_preview_card(self) -> None:
        vw = self.state.pdf_preview_width_vw
        with ui.column().classes("pdf-preview-card gap-0").style(f"flex-basis: {vw}vw; width: {vw}vw;") as self.pdf_preview_card:
            ui.element("div").classes("pdf-resizer").props('title="Drag to resize (double-click to reset)"')
            with ui.row().classes("pdf-preview-header w-full items-center justify-between no-wrap gap-2"):
                self.pdf_preview_title = ui.label("Original PDF").classes("pdf-preview-title truncate")
                ui.button(
                    icon="close",
                    on_click=lambda: self._set_pdf_preview_open(False),
                ).props("flat round dense size=xs").tooltip("Close (Esc)")
            with ui.element("div").classes("pdf-preview-scroll"):
                self.pdf_preview_body = ui.html("", sanitize=False).classes("pdf-preview-body")
        self.pdf_preview_card.set_visibility(False)

    def _build_lookup_card(self) -> None:
        with ui.column().classes("lookup-card gap-2 no-wrap") as self.lookup_card:
            with ui.row().classes("lookup-header w-full items-start justify-between no-wrap gap-2"):
                self.lookup_title = ui.label("").classes("lookup-query flex-1")
                with ui.row().classes("items-center gap-0.5 no-wrap"):
                    ui.button(icon="content_copy", on_click=self._copy_lookup).props(
                        "flat round dense size=xs"
                    ).tooltip("Copy")
                    ui.button(icon="close", on_click=self.on_close_lookup).props(
                        "flat round dense size=xs"
                    ).tooltip("Close (Esc)")
            with ui.element("div").classes("lookup-scroll"):
                self.lookup_body_html = ui.html("", sanitize=False).classes("lookup-body")
                with ui.row().classes("items-center gap-2 pt-1") as self.lookup_loading_row:
                    ui.spinner(size="xs", color="primary")
                    ui.label("Asking model…").classes("subtle-meta")
            with ui.row().classes("w-full items-center gap-1 no-wrap lookup-followup-row"):
                self.lookup_followup_input = (
                    ui.input(placeholder="Ask a follow-up…").props("dense outlined").classes("flex-1 text-xs")
                )
                self.lookup_followup_input.on("keydown.enter", self.on_lookup_followup)
                ui.button(icon="send", on_click=self.on_lookup_followup).props(
                    "flat round dense size=xs"
                ).tooltip("Ask")
        self.lookup_card.set_visibility(False)

    def _build_shortcuts_dialog(self) -> None:
        with ui.dialog() as self.shortcuts_dialog, ui.card().classes("shortcuts-dialog gap-2"):
            with ui.row().classes("w-full items-center justify-between"):
                ui.label("Keyboard Shortcuts").classes("text-base font-bold")
                ui.button(icon="close", on_click=self.shortcuts_dialog.close).props("flat round dense size=xs")
            for keys, desc in (
                ("Space", "Play / Pause read-along"),
                ("← / →", "Previous / Next word"),
                ("Shift + ← / →", "Previous / Next sentence"),
                ("[ / ]", "Previous / Next page or chapter"),
                ("Alt + ← / →", "Back / Forward jump history"),
                ("/ or Ctrl+K", "Search inside book"),
                ("P", "Jump to page / chapter"),
                ("O", "Toggle Original PDF side-by-side"),
                ("B", "Bookmark current page"),
                ("Double-click / Alt+Click", "Instant word definition"),
                ("Select text", "Highlight, Copy, or Explain"),
                ("?", "Show / hide shortcuts"),
                ("Esc", "Close active overlay"),
            ):
                with ui.element("div").classes("shortcut-row"):
                    ui.label(desc).classes("opacity-85")
                    ui.label(keys).classes("shortcut-kbd")
