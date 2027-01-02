"""Core ReaderSession: TTS playback, chapter rendering, jump history, events, and layout assembly."""

from __future__ import annotations

import asyncio
import html
import json
import logging

from nicegui import ui

from config import (
    LIGHT_THEMES,
    LLM_PARALLEL,
    SPEED_OPTIONS,
    TTS_PACING_DELAYS,
    ReaderState,
    apply_saved_settings,
    font_css,
    save_settings,
)
from models import Chapter
from reader_ui.annotations import AnnotationsMixin
from reader_ui.library import LibraryMixin
from reader_ui.panels import PanelsMixin
from reader_ui.parse_queue import ParseQueueMixin
from routes import (
    STATIC_DIR,
    clear_session_book,
    register_media_items,
    render_chapter_html,
    set_session_book,
    tts_engine,
)
from storage import (
    flush_pending_saves,
    has_pdf_source,
    load_cached_book,
    save_reading_position,
    schedule_reading_position,
)
from tts import SynthesizedSentence

logger = logging.getLogger(__name__)


def _static_asset_url(filename: str) -> str:
    """Return /static/{filename}?v={mtime} so browser caches automatically invalidate on edits."""
    try:
        mtime = int((STATIC_DIR / filename).stat().st_mtime)
        return f"/static/{filename}?v={mtime}"
    except OSError:
        return f"/static/{filename}"


class ReaderSession(ParseQueueMixin, LibraryMixin, AnnotationsMixin, PanelsMixin):
    """Per-browser-tab reading controller combining playback, parsing, library, notes, and overlays."""

    def __init__(self) -> None:
        self.state = ReaderState()
        apply_saved_settings(self.state)
        if self.state.hf_token.strip():
            tts_engine.set_hf_token(self.state.hf_token)

        self.client = ui.context.client
        self.dark_mode = ui.dark_mode(value=self.state.theme not in LIGHT_THEMES)

        # Session lifecycle & parse queue state
        self.in_library = True
        self.book_generation = 0
        self.pending_pages: set[int] = set()
        self.force_vision_pages: set[int] = set()
        self.priority_structured_pages: set[int] = set()
        self.active_workers: dict[int, asyncio.Task] = {}
        self.page_waiters: dict[int, list[asyncio.Future]] = {}
        self._bootstrap_task: asyncio.Task | None = None
        self._bootstrap_done_book_id: str | None = None
        self.is_synthesizing = False
        self._lang_change_gen = 0
        self._lib_refresh_gen = 0
        self.inflight_llm_count = 0
        self.lookup_inflight = 0
        self.parse_paused = False
        self._preempting = False
        self.last_queue_sig: tuple | None = None
        self._last_page_jump_sig: tuple[int, int] | None = None
        self._last_status_update_ts = 0.0
        self._queue_heap: list[tuple[int, int, int, int]] = []
        self._queue_heap_anchor: int | None = None

        # TOC, navigation history & progress state
        self.toc_entries: list[tuple[int, ui.element, ui.expansion | None]] = []
        self.toc_entry_pages: list[int] = []
        self.toc_rows_by_page: dict[int, list[ui.element]] = {}
        self.toc_group_expansions: list[tuple[int, int, ui.expansion]] = []
        self.active_toc_el: ui.element | None = None
        self.active_toc_exp: ui.expansion | None = None
        self.nav_back: list[int] = []
        self.nav_forward: list[int] = []
        self.last_saved_pos: tuple[str, int] | None = None
        self.opened_chapter_idx = 0

        # Library filter/sort cache
        self.library_books_cache: list[dict] = []
        self.lib_query = ""
        self.lib_filter = "all"
        self.lib_sort = "recent"

        # Notes, lookup, PDF preview & Hardcover state
        self.book_annotations: dict = {"bookmarks": [], "highlights": []}
        self._bookmarked_chapters: set[int] = set()
        self._last_bookmark_active: bool | None = None
        self._notes_panel_dirty = False
        self._pending_annotations_saves: dict[
            str, tuple[dict[int, dict], set[int], dict[str, dict], set[str], int]
        ] = {}
        self._annotations_save_task: asyncio.Task | None = None
        self._annotations_base_snap: dict | None = None
        self._annotations_base_book_id: str | None = None
        self._search_cache_scope: tuple[str, str] | None = None
        self._search_text_cache: dict[int, tuple[object, str, list[tuple[object, str]]]] = {}
        self.editing_note_key: tuple[str, str | int] | None = None
        self.sidebar_tab = "contents"
        self.lookup_generation = 0
        self.lookup_history: list[dict[str, str]] = []
        self.lookup_html_parts: list[str] = []
        self.pdf_preview_open = False
        self.pdf_preview_shown: tuple[str, int] | None = None
        self._pdf_preview_prefetch_task: asyncio.Task | None = None
        self.hc_sync_debounce_task: asyncio.Task | None = None

    # --- Shared UI Helpers ---
    def js(self, code: str) -> None:
        try:
            self.client.run_javascript(code)
        except Exception:
            pass

    @staticmethod
    def _set_toggle_cls(el: ui.element, active: bool, cls: str = "active-mode") -> None:
        el.classes(add=cls) if active else el.classes(remove=cls)

    # --- TTS Voices & Playback ---
    async def _load_voices_async(self) -> None:
        try:
            loaded_voices = await asyncio.to_thread(tts_engine.get_voices)
            if loaded_voices:
                if self.state.voice not in loaded_voices:
                    self.state.voice = loaded_voices[0]
                self.voice_select.set_options(loaded_voices, value=self.state.voice)
        except Exception as exc:
            logger.error("Failed to load Pocket TTS voices: %s", exc)
            ui.notify(f"TTS voice warning: {exc}", type="warning", timeout=8000)

    def update_play_button(self) -> None:
        self.play_btn.props(f'icon={"pause" if self.state.is_playing else "play_arrow"}')
        if getattr(self, "is_synthesizing", False):
            self.play_btn.props("loading")
        else:
            self.play_btn.props(remove="loading")

    def _is_synth_loaded(self, ch: Chapter, sentence_id: int) -> bool:
        loaded = self.state.loaded_synth
        return (
            loaded is not None
            and loaded.book_id == self.state.book.book_id
            and loaded.chapter_id == ch.chapter_id
            and loaded.sentence_id == sentence_id
            and loaded.voice == self.state.voice
        )

    @staticmethod
    def _word_start_sec(synth: SynthesizedSentence, word_id: int) -> float:
        for timing in synth.timings:
            if timing.word_id == word_id:
                return timing.start_sec
        return 0.0

    def _stitch_target(self, ch_idx: int, sentence_idx: int) -> tuple[int, Sentence] | None:
        """If ch_idx's last sentence continues mid-sentence onto the next parsed page, return (next_ch_idx, next_sent)."""
        if not (0 <= ch_idx < len(self.state.book.chapters)):
            return None
        ch = self.state.book.chapters[ch_idx]
        if sentence_idx != len(ch.sentences) - 1:
            return None
        next_ch_idx = ch_idx + 1
        if next_ch_idx >= len(self.state.book.chapters):
            return None
        next_ch = self.state.book.chapters[next_ch_idx]
        if not next_ch.is_parsed or not next_ch.sentences:
            return None
        from tts import can_stitch_cross_page

        if can_stitch_cross_page(ch.sentences[sentence_idx].text, next_ch.sentences[0].text):
            return next_ch_idx, next_ch.sentences[0]
        return None

    def prefetch_next(self, lookahead: int = 3) -> None:
        ch = self.state.current_chapter
        if not ch:
            return
        if (
            self.state.book.source_format == "pdf"
            and len(ch.sentences) - self.state.sentence_idx <= 3
            and self.state.chapter_idx + 1 < len(self.state.book.chapters)
            and not self.state.book.chapters[self.state.chapter_idx + 1].is_parsed
        ):
            self._schedule_batch(self.state.book, self.state.chapter_idx + 1)

        remaining = lookahead
        skip_next_first = False
        for s_idx in range(self.state.sentence_idx + 1, len(ch.sentences)):
            if remaining <= 0:
                return
            stitch = self._stitch_target(self.state.chapter_idx, s_idx)
            if stitch is not None:
                n_idx, n_sent = stitch
                next_ch = self.state.book.chapters[n_idx]
                tts_engine.prefetch_stitched(
                    self.state.book.book_id,
                    ch.chapter_id,
                    ch.sentences[s_idx],
                    next_ch.chapter_id,
                    n_sent,
                    voice=self.state.voice,
                )
                skip_next_first = True
            else:
                tts_engine.prefetch_sentence(self.state.book.book_id, ch.chapter_id, ch.sentences[s_idx], voice=self.state.voice)
            remaining -= 1

        if remaining > 0:
            for offset, next_ch in enumerate(self.state.book.chapters[self.state.chapter_idx + 1 :]):
                if not next_ch.is_parsed:
                    break
                for si, sent in enumerate(next_ch.sentences):
                    if offset == 0 and si == 0 and skip_next_first:
                        continue
                    if remaining <= 0:
                        return
                    tts_engine.prefetch_sentence(self.state.book.book_id, next_ch.chapter_id, sent, voice=self.state.voice)
                    remaining -= 1

    async def load_and_play_sentence(
        self,
        sentence_idx: int,
        target_word_id: int | None = None,
        auto_play: bool = True,
    ) -> None:
        ch = self.state.current_chapter
        if not ch or not (0 <= sentence_idx < len(ch.sentences)):
            self.state.is_playing = False
            self.update_play_button()
            return

        sent = ch.sentences[sentence_idx]
        self.state.sentence_idx = sentence_idx
        self.state.word_id = target_word_id if target_word_id is not None else sent.w0
        self.state.synth_generation += 1
        gen = self.state.synth_generation

        # Reflect playing/loading state immediately so the Play button never looks idle or races a second click.
        self.state.is_playing = auto_play
        self.is_synthesizing = True
        self.update_play_button()
        self.js(f"window.minReader.highlightOnly({self.state.chapter_idx}, {self.state.word_id}, {gen});")

        stitch = self._stitch_target(self.state.chapter_idx, sentence_idx)
        stitch_split: int | None = None
        stitch_next_ch_idx: int | None = None
        try:
            if stitch is not None:
                stitch_next_ch_idx, n_sent = stitch
                next_ch = self.state.book.chapters[stitch_next_ch_idx]
                synth, stitch_split = await tts_engine.synthesize_stitched_async(
                    self.state.book.book_id,
                    ch.chapter_id,
                    sent,
                    next_ch.chapter_id,
                    n_sent,
                    voice=self.state.voice,
                )
            else:
                synth = await tts_engine.synthesize_sentence_async(
                    self.state.book.book_id,
                    ch.chapter_id,
                    sent,
                    voice=self.state.voice,
                )
        except Exception as exc:
            logger.exception("TTS synthesis failed")
            if gen == self.state.synth_generation:
                ui.notify(f"Synthesis error: {exc}", type="negative")
                self.is_synthesizing = False
                self.state.is_playing = False
                self.update_play_button()
            return

        if gen != self.state.synth_generation:
            return

        self.is_synthesizing = False
        self.state.loaded_synth = synth
        self._stitched_resume = (stitch_next_ch_idx, 1) if stitch_next_ch_idx is not None else None
        start_sec = self._word_start_sec(synth, self.state.word_id)
        self.state.is_playing = auto_play
        self.update_play_button()

        audio_url = f"/api/audio/{synth.cache_key}"
        timing_dicts = []
        for ti, t in enumerate(synth.timings):
            td = t.to_dict()
            if stitch_split is not None and stitch_next_ch_idx is not None and ti >= stitch_split:
                td["chapter_idx"] = stitch_next_ch_idx
            timing_dicts.append(td)
        timings_json = json.dumps(timing_dicts)
        self.js(
            f"window.minReader.loadAndPlay("
            f"{json.dumps(audio_url)}, {timings_json}, {start_sec:.4f}, "
            f"{self.state.chapter_idx}, {self.state.word_id}, {'true' if auto_play else 'false'}, {self.state.speed:.2f}, {gen});"
        )
        self.prefetch_next()

    async def seek_to_word(
        self,
        word_id: int,
        chapter_idx: int | None = None,
        auto_play: bool | None = None,
    ) -> None:
        if chapter_idx is not None and chapter_idx != self.state.chapter_idx:
            if not (0 <= chapter_idx < len(self.state.book.chapters)):
                return
            self.state.chapter_idx = chapter_idx
            self.state.loaded_synth = None
            self._set_active_chapter_button(chapter_idx)
            if self.state.book.source_format == "pdf":
                self._schedule_batch(self.state.book, chapter_idx + 1)

        ch = self.state.current_chapter
        if not ch:
            return
        sent_id = ch.find_sentence_for_word(word_id)
        if sent_id is None:
            return

        should_play = self.state.is_playing if auto_play is None else auto_play
        self.state.word_id = word_id

        if self._is_synth_loaded(ch, sent_id):
            start_sec = self._word_start_sec(self.state.loaded_synth, word_id)
            self.state.sentence_idx = sent_id
            self.state.synth_generation += 1
            self.is_synthesizing = False
            self.state.is_playing = should_play
            self.update_play_button()
            self.js(
                f"window.minReader.seekWithinCurrent("
                f"{start_sec:.4f}, {self.state.chapter_idx}, {word_id}, {'true' if should_play else 'false'}, {self.state.synth_generation});"
            )
            return

        await self.load_and_play_sentence(sent_id, target_word_id=word_id, auto_play=should_play)

    def _stop_playback(self) -> None:
        self._stitched_resume = None
        self.is_synthesizing = False
        self.state.is_playing = False
        self.state.loaded_synth = None
        self.state.synth_generation += 1
        self.update_play_button()
        self.js("window.minReader.stop();")

    def _cancel_all_work(self) -> None:
        self._stop_playback()
        self._cancel_parse_tasks()

    async def _advance_to_next_spoken_chapter(self, *, seamless: bool = False) -> bool:
        next_ch_idx = self.state.chapter_idx + 1
        while next_ch_idx < len(self.state.book.chapters):
            cur = self.state.book.chapters[next_ch_idx]
            if seamless and self.state.continuous_scroll and cur.is_parsed:
                if not cur.sentences:
                    next_ch_idx += 1
                    continue
                self.state.chapter_idx = next_ch_idx
                self.state.sentence_idx = 0
                self.state.word_id = cur.sentences[0].w0
                # Start audio immediately before updating sidebar/nav DOM so mid-sentence page breaks stay seamless.
                await self.load_and_play_sentence(0, auto_play=True)
                self._set_active_chapter_button(next_ch_idx)
                self.update_page_nav()
                if self.pending_pages or self.active_workers:
                    self._update_header_status()
                return True
            await self.render_chapter(next_ch_idx, preserve_scroll_dom=True, seamless=seamless)
            if self.state.chapter_idx != next_ch_idx:
                return True
            cur = self.state.book.chapters[next_ch_idx]
            if not cur.is_parsed:
                return False
            if cur.sentences:
                await self.load_and_play_sentence(0, auto_play=True)
                return True
            next_ch_idx += 1
        return False

    async def toggle_play(self) -> None:
        if self.state.is_playing or getattr(self, "is_synthesizing", False):
            self.is_synthesizing = False
            self.state.is_playing = False
            # Invalidate any in-flight synthesis so it cannot restart playback after Pause.
            self.state.synth_generation += 1
            self.update_play_button()
            self.js("window.minReader.pause();")
            self._maybe_schedule_hc_sync()
            return

        ch = self.state.current_chapter
        if not ch:
            return
        if not ch.is_parsed and self.state.book.source_format == "pdf":
            target_idx = self.state.chapter_idx
            await self.render_chapter(target_idx, preserve_scroll_dom=True, record_history=False)
            if self.state.chapter_idx != target_idx:
                return
            ch = self.state.current_chapter
            if not ch or not ch.is_parsed:
                return
        if not ch.sentences:
            await self._advance_to_next_spoken_chapter()
            return

        if self._is_synth_loaded(ch, self.state.sentence_idx):
            self.is_synthesizing = False
            self.state.is_playing = True
            self.update_play_button()
            self.js(f"window.minReader.play({self.state.synth_generation});")
            self.prefetch_next()
        else:
            await self.load_and_play_sentence(self.state.sentence_idx, target_word_id=self.state.word_id, auto_play=True)

    async def on_voice_change(self, e) -> None:
        self.state.voice = e.value
        save_settings(self.state)
        self.state.loaded_synth = None
        if self.state.is_playing:
            await self.load_and_play_sentence(self.state.sentence_idx, target_word_id=self.state.word_id, auto_play=True)

    async def on_speed_change(self, e) -> None:
        self.state.speed = float(e.value)
        save_settings(self.state)
        self.js(f"window.minReader.setPlaybackRate({self.state.speed:.2f});")

    # --- Navigation, Jump History & Chapter Rendering ---
    def _nav_target_label(self, idx: int) -> str:
        if 0 <= idx < len(self.state.book.chapters):
            return self.state.book.chapters[idx].title
        return f"Page {idx + 1}"

    def _update_nav_history_btns(self) -> None:
        show_reader = not self.in_library and bool(self.state.book.book_id)
        has_back = show_reader and bool(self.nav_back)
        has_fwd = show_reader and bool(self.nav_forward)
        self.nav_back_btn.set_visibility(show_reader)
        self.nav_forward_btn.set_visibility(show_reader)
        self.nav_back_btn.set_enabled(has_back)
        self.nav_forward_btn.set_enabled(has_fwd)
        self._set_toggle_cls(self.nav_back_btn, has_back, "is-active")
        self._set_toggle_cls(self.nav_forward_btn, has_fwd, "is-active")
        self.nav_back_tip.set_text(
            f"Back to {self._nav_target_label(self.nav_back[-1])} (Alt+←)" if has_back else "Back (Alt+←)"
        )
        self.nav_forward_tip.set_text(
            f"Forward to {self._nav_target_label(self.nav_forward[-1])} (Alt+→)" if has_fwd else "Forward (Alt+→)"
        )

    def _record_nav_jump(self, prev_idx: int, target_idx: int) -> None:
        if self.in_library or not self.state.book.chapters:
            return
        if not (0 <= prev_idx < len(self.state.book.chapters)) or abs(target_idx - prev_idx) <= 1:
            return
        if not self.nav_back or self.nav_back[-1] != prev_idx:
            self.nav_back.append(prev_idx)
            if len(self.nav_back) > 50:
                del self.nav_back[:-50]
        self.nav_forward.clear()
        self._update_nav_history_btns()

    async def _nav_step(self, src: list[int], dst: list[int]) -> None:
        if self.in_library or not src:
            return
        target = src.pop()
        if 0 <= self.state.chapter_idx < len(self.state.book.chapters) and self.state.chapter_idx != target:
            dst.append(self.state.chapter_idx)
        self._update_nav_history_btns()
        await self.render_chapter(target, record_history=False)

    async def nav_go_back(self) -> None:
        await self._nav_step(self.nav_back, self.nav_forward)

    async def nav_go_forward(self) -> None:
        await self._nav_step(self.nav_forward, self.nav_back)

    def _sync_page_jump(self, idx: int) -> None:
        total_ch = len(self.state.book.chapters)
        sig = (idx, total_ch)
        if sig == self._last_page_jump_sig:
            return
        self._last_page_jump_sig = sig
        self.page_jump_wrap.set_visibility(total_ch > 1)
        if not (0 <= idx < total_ch):
            self.page_jump_total.set_text("/0")
            return
        self.page_jump_input.props(f'placeholder="{idx + 1}"')
        self.page_jump_total.set_text(f"/{total_ch}")

    async def _on_page_jump(self, _e=None) -> None:
        raw = str(self.page_jump_input.value or "").strip()
        if not raw or not self.state.book.chapters:
            return
        try:
            target = int(raw)
        except ValueError:
            return
        target = max(1, min(target, len(self.state.book.chapters)))
        self.page_jump_input.set_value("")
        self.js("const el = document.querySelector('.page-jump-input input'); if (el) el.blur();")
        await self.render_chapter(target - 1)

    def _update_reading_progress(self, idx: int) -> None:
        total = len(self.state.book.chapters)
        pct = ((idx + 1) / total * 100.0) if (not self.in_library and total > 0) else 0.0
        self.js(f"window.minReader.setProgress({pct:.2f});")
        if not self.in_library and self.state.book.book_id and total > 0:
            pos_key = (self.state.book.book_id, idx)
            if pos_key != self.last_saved_pos:
                self.last_saved_pos = pos_key
                schedule_reading_position(self.state.book.book_id, idx, self.state.sentence_idx)
                self._maybe_schedule_hc_sync(delay=10.0)

    def _sync_canvas_format(self) -> None:
        self._set_toggle_cls(self.canvas_html, self.state.book.source_format == "pdf", "is-pdf")

    async def render_book_view(self, target_idx: int = 0) -> None:
        """Mount continuous-scroll shells via JS (fetching visible window over HTTP) or render single Page mode."""
        set_session_book(self.client.id, self.state.book)
        if not self.state.continuous_scroll:
            await self.render_chapter(target_idx, record_history=False)
            if self.state.book.source_format == "pdf" and self.state.background_parse:
                self._enqueue_full_book(self.state.book)
            return

        if not (0 <= target_idx < len(self.state.book.chapters)):
            target_idx = 0
        self.state.chapter_idx = target_idx
        self.state.sentence_idx = 0
        self.state.word_id = 0
        self._stop_playback()

        self.book_title_label.set_text(self.state.book.title)
        self._sync_canvas_format()
        parsed_bits = "".join("1" if ch.is_parsed else "0" for ch in self.state.book.chapters)
        self.update_page_nav()
        self._set_active_chapter_button(target_idx)
        self.js(
            f"window.minReader.mountContinuous({json.dumps(self.client.id)}, "
            f"{len(self.state.book.chapters)}, {target_idx}, {json.dumps(parsed_bits)});"
        )

        if self.state.book.source_format == "pdf":
            if self.state.background_parse:
                self._enqueue_full_book(self.state.book)
            else:
                self._schedule_batch(self.state.book, target_idx)

    async def render_chapter(
        self,
        chapter_idx: int,
        preserve_scroll_dom: bool = False,
        seamless: bool = False,
        record_history: bool = True,
    ) -> None:
        if not (0 <= chapter_idx < len(self.state.book.chapters)):
            return
        if record_history:
            self._record_nav_jump(self.state.chapter_idx, chapter_idx)
        ch = self.state.book.chapters[chapter_idx]
        self.state.chapter_idx = chapter_idx
        self.state.sentence_idx = 0
        self.state.word_id = 0
        self.state.loaded_synth = None
        self.is_synthesizing = False
        self.state.synth_generation += 1
        gen = self.state.synth_generation
        if not (seamless and ch.is_parsed):
            self.state.is_playing = False
            self.js("window.minReader.stop();")
        self.update_play_button()

        self.book_title_label.set_text(self.state.book.title)
        self._sync_canvas_format()
        self._set_active_chapter_button(chapter_idx)
        self.update_page_nav()
        if self.pending_pages or self.active_workers:
            self._update_header_status()

        if self.state.continuous_scroll:
            if not preserve_scroll_dom:
                self.js(f"window.minReader.scrollToChapter({chapter_idx});")
        elif not ch.is_parsed and self.state.book.source_format == "pdf":
            self.js(f"window.minReader.setCanvasHtml({json.dumps(render_chapter_html(ch))});")

        if not ch.is_parsed and self.state.book.source_format == "pdf":
            if not has_pdf_source(self.state.book):
                if not self.state.continuous_scroll:
                    missing_html = (
                        f'<h1 class="reader-chapter-title">{html.escape(ch.title)}</h1>'
                        f'<p class="reader-placeholder"><span>Drop the original PDF to parse remaining pages.</span></p>'
                    )
                    self.js(f"window.minReader.setCanvasHtml({json.dumps(missing_html)});")
                ui.notify("Drop the original PDF to parse remaining pages.", type="info")
                return
            try:
                await self._preempt_background_pages(exclude=chapter_idx)
                if gen != self.state.synth_generation:
                    return
                await self._parse_page(self.state.book, chapter_idx)
            except asyncio.CancelledError:
                return
            except Exception as exc:
                if gen != self.state.synth_generation:
                    return
                logger.exception("PDF page parse failed")
                ui.notify(f"Failed to parse {ch.title}: {exc}", type="negative")
                if not self.state.continuous_scroll:
                    err_html = (
                        f'<h1 class="reader-chapter-title">{html.escape(ch.title)}</h1>'
                        f"<p>Error: {html.escape(str(exc))}</p>"
                    )
                    self.js(f"window.minReader.setCanvasHtml({json.dumps(err_html)});")
                return
            if gen != self.state.synth_generation:
                return
            ch = self.state.book.chapters[chapter_idx]

        if not self.state.continuous_scroll:
            self.js(f"window.minReader.mountSinglePage({json.dumps(self.client.id)}, {chapter_idx});")
            if (
                self.state.book.source_format == "pdf"
                and not self.parse_paused
                and chapter_idx + 1 < len(self.state.book.chapters)
                and not self.state.book.chapters[chapter_idx + 1].is_parsed
            ):
                self._schedule_batch(self.state.book, chapter_idx + 1)

    def update_page_nav(self) -> None:
        if self.state.continuous_scroll:
            self.prev_page_zone.set_visibility(False)
            self.next_page_zone.set_visibility(False)
            return
        total = len(self.state.book.chapters)
        for zone, target_idx, key_hint in (
            (self.prev_page_zone, self.state.chapter_idx - 1, "["),
            (self.next_page_zone, self.state.chapter_idx + 1, "]"),
        ):
            zone.set_visibility(True)
            if 0 <= target_idx < total:
                zone.classes(remove="is-disabled")
                zone.props(f"title={json.dumps(f'{self.state.book.chapters[target_idx].title} ({key_hint})')}")
            else:
                zone.classes(add="is-disabled")

    async def set_scroll_mode(self, continuous: bool) -> None:
        if self.state.continuous_scroll == continuous:
            return
        self.state.continuous_scroll = continuous
        save_settings(self.state)
        self._set_toggle_cls(self.scroll_mode_btn, continuous)
        self._set_toggle_cls(self.page_mode_btn, not continuous)
        if not self.in_library:
            await self.render_book_view(self.state.chapter_idx)

    async def on_language_change(self, e) -> None:
        new_lang = e.value
        self._lang_change_gen = getattr(self, "_lang_change_gen", 0) + 1
        my_lang_gen = self._lang_change_gen
        if not self.in_library and self.state.book.source_format == "pdf":
            book_id = self.state.book.book_id
            my_gen = self.book_generation
            self._cancel_all_work()
            await asyncio.to_thread(flush_pending_saves)
            if my_lang_gen != self._lang_change_gen:
                return
            cached = await asyncio.to_thread(load_cached_book, book_id, new_lang)
            if (
                my_lang_gen != self._lang_change_gen
                or my_gen != self.book_generation
                or self.in_library
                or self.state.book.book_id != book_id
            ):
                return
            if cached is None and not has_pdf_source(self.state.book):
                ui.notify("Drop the original PDF to translate into another language.", type="info")
                return
            self.state.target_language = new_lang
            save_settings(self.state)
            if cached is not None:
                register_media_items(cached.media)
                self.state.book = cached
            else:
                self.state.book = self.state.book.unparsed_skeleton(pdf_bytes=self.state.book.pdf_bytes)
            if hasattr(self, "invalidate_search_cache"):
                self.invalidate_search_cache()
            self.refresh_chapter_list()
            await self.render_book_view(self.state.chapter_idx)
            return
        self.state.target_language = new_lang
        save_settings(self.state)
        if self.in_library and hasattr(self, "_refresh_library_grid_async"):
            asyncio.create_task(self._refresh_library_grid_async())

    def _sync_tts_bar_visibility(self) -> None:
        collapsed = self.state.tts_bar_collapsed
        self.floating_bar.set_visibility(not self.in_library)
        self.tts_controls_row.set_visibility(not collapsed)
        self.tts_minimize_btn.set_visibility(not collapsed)
        self.tts_expand_btn.set_visibility(collapsed)
        self._set_toggle_cls(self.floating_bar, collapsed, "is-minimized")

    def set_tts_collapsed(self, collapsed: bool) -> None:
        self.state.tts_bar_collapsed = collapsed
        save_settings(self.state)
        self._sync_tts_bar_visibility()

    def _set_reader_chrome(self, visible: bool) -> None:
        for el in (self.menu_btn, self.view_mode_pill, self.bookmark_btn, self.reader_stage, self.export_book_section):
            el.set_visibility(visible)
        self._sync_tts_bar_visibility()
        self._update_nav_history_btns()
        if not visible:
            self.pdf_preview_btn.set_visibility(False)
            self.reparse_page_btn.set_visibility(False)
            self.book_profile_section.set_visibility(False)
            self._set_pdf_preview_open(False)
        else:
            self._update_pdf_preview_availability()
            self._update_bookmark_btn()
            self._refresh_book_profile_panel()

    # --- Client -> Server Events ---
    async def on_word_click(self, e) -> None:
        word_id = e.args.get("word_id")
        ch_idx = e.args.get("chapter_idx")
        if isinstance(word_id, int):
            await self.seek_to_word(
                word_id,
                chapter_idx=ch_idx if isinstance(ch_idx, int) else None,
                auto_play=True,
            )

    async def on_audio_ended(self, e) -> None:
        if not self.state.is_playing:
            return
        args = e.args if isinstance(getattr(e, "args", None), dict) else {}
        evt_gen = args.get("gen")
        if isinstance(evt_gen, int) and evt_gen != self.state.synth_generation:
            return
        stitched_resume = getattr(self, "_stitched_resume", None)
        self._stitched_resume = None
        if stitched_resume is not None:
            r_ch_idx, r_sent_idx = stitched_resume
            if 0 <= r_ch_idx < len(self.state.book.chapters):
                r_ch = self.state.book.chapters[r_ch_idx]
                if r_ch.is_parsed and r_sent_idx < len(r_ch.sentences):
                    self.state.chapter_idx = r_ch_idx
                    self.state.sentence_idx = r_sent_idx
                    self.state.word_id = r_ch.sentences[r_sent_idx].w0
                    await self.load_and_play_sentence(r_sent_idx, auto_play=True)
                    self._set_active_chapter_button(r_ch_idx)
                    self.update_page_nav()
                    self._maybe_schedule_hc_sync()
                    return
                elif r_ch.is_parsed:
                    self.state.chapter_idx = r_ch_idx
                    if await self._advance_to_next_spoken_chapter(seamless=True):
                        self._maybe_schedule_hc_sync()
                        return
        ch = self.state.current_chapter
        if not ch:
            return
        next_sent = self.state.sentence_idx + 1
        pause_sec = TTS_PACING_DELAYS.get(self.state.tts_pacing, 0.0)
        if pause_sec > 0.0 and next_sent < len(ch.sentences):
            my_gen = self.state.synth_generation
            await asyncio.sleep(pause_sec)
            if not self.state.is_playing or self.state.synth_generation != my_gen:
                return
        if next_sent < len(ch.sentences):
            await self.load_and_play_sentence(next_sent, auto_play=True)
        elif await self._advance_to_next_spoken_chapter(seamless=True):
            self._maybe_schedule_hc_sync()
        else:
            self.state.is_playing = False
            self.update_play_button()

    def on_audio_error(self, e) -> None:
        args = e.args if isinstance(getattr(e, "args", None), dict) else {}
        evt_gen = args.get("gen")
        if isinstance(evt_gen, int) and evt_gen != self.state.synth_generation:
            return
        if self.state.is_playing:
            self.state.is_playing = False
            self.update_play_button()

    async def on_chapter_visible(self, e) -> None:
        if self.in_library:
            return
        ch_idx = e.args.get("chapter_idx")
        if not isinstance(ch_idx, int) or self.state.book.source_format != "pdf":
            return
        if not (0 <= ch_idx < len(self.state.book.chapters)):
            return
        if ch_idx < self.state.chapter_idx:
            end_idx = ch_idx
            while end_idx < self.state.chapter_idx - 1 and not self.state.book.chapters[end_idx + 1].is_parsed:
                end_idx += 1
            start_idx = max(0, end_idx - LLM_PARALLEL + 1)
        else:
            start_idx = ch_idx
            while start_idx > self.state.chapter_idx + 1 and not self.state.book.chapters[start_idx - 1].is_parsed:
                start_idx -= 1
        self._schedule_batch(self.state.book, start_idx)

    async def on_chapter_active(self, e) -> None:
        if self.in_library or self.state.is_playing or not self.state.continuous_scroll:
            return
        ch_idx = e.args.get("chapter_idx")
        if isinstance(ch_idx, int) and 0 <= ch_idx < len(self.state.book.chapters) and ch_idx != self.state.chapter_idx:
            self.state.chapter_idx = ch_idx
            self.state.sentence_idx = 0
            self.state.word_id = 0
            self._set_active_chapter_button(ch_idx)
            if self.pending_pages:
                self._update_header_status()

    async def on_reader_key(self, e) -> None:
        if self.in_library:
            return
        action = e.args.get("action")
        if action == "nav-back":
            await self.nav_go_back()
            return
        if action == "nav-forward":
            await self.nav_go_forward()
            return
        if action == "prev-page" and self.state.chapter_idx > 0:
            await self.render_chapter(self.state.chapter_idx - 1)
            return
        if action == "next-page" and self.state.chapter_idx + 1 < len(self.state.book.chapters):
            await self.render_chapter(self.state.chapter_idx + 1)
            return
        if action == "toggle":
            await self.toggle_play()
            return

        ch = self.state.current_chapter
        if not ch or not ch.sentences:
            return

        if action in ("next-word", "prev-word"):
            base_wid = self.state.word_id
            ev_ch = e.args.get("chapter_idx")
            ev_wid = e.args.get("word_id")
            if ev_ch == self.state.chapter_idx and isinstance(ev_wid, int):
                base_wid = ev_wid
            delta = 1 if action == "next-word" else -1
            target_wid = max(0, min(ch.word_count - 1, base_wid + delta))
            await self.seek_to_word(target_wid, auto_play=self.state.is_playing)
        elif action == "next-sentence":
            await self._step_sentence(1)
        elif action == "prev-sentence":
            await self._step_sentence(-1)

    async def _step_sentence(self, delta: int) -> None:
        """Step forward/backward by one sentence, crossing into the adjacent chapter at boundaries."""
        ch = self.state.current_chapter
        if not ch or not ch.sentences:
            return
        target_sent = self.state.sentence_idx + delta
        if 0 <= target_sent < len(ch.sentences):
            await self.load_and_play_sentence(target_sent, auto_play=self.state.is_playing)
            return
        next_ch_idx = self.state.chapter_idx + (1 if delta > 0 else -1)
        if not (0 <= next_ch_idx < len(self.state.book.chapters)):
            return
        was_playing = self.state.is_playing
        await self.render_chapter(next_ch_idx, preserve_scroll_dom=self.state.continuous_scroll)
        new_ch = self.state.current_chapter
        if new_ch and new_ch.sentences:
            dest_sent = 0 if delta > 0 else (len(new_ch.sentences) - 1)
            await self.load_and_play_sentence(dest_sent, auto_play=was_playing)

    def on_sidebar_resize(self, e) -> None:
        try:
            w = int(round(float(e.args.get("width", 320))))
        except (TypeError, ValueError):
            return
        w = max(200, min(900, w))
        self.state.sidebar_width = w
        self.drawer.props(f"width={w}")
        save_settings(self.state)

    async def on_jump_page(self, e) -> None:
        if self.in_library:
            return
        ch_idx = e.args.get("chapter_idx")
        if isinstance(ch_idx, int) and 0 <= ch_idx < len(self.state.book.chapters):
            await self.render_chapter(ch_idx)

    def _persist_reading_pos_bg(self) -> None:
        book_id = self.state.book.book_id
        ch_idx = self.state.chapter_idx
        sent_idx = self.state.sentence_idx

        def _persist() -> None:
            if book_id:
                flush_pending_saves(book_id=book_id)
                save_reading_position(book_id, ch_idx, sent_idx)

        try:
            asyncio.get_running_loop().create_task(asyncio.to_thread(_persist))
        except RuntimeError:
            _persist()

    def _on_client_disconnect(self) -> None:
        will_sync_hc = bool(
            self.state.hardcover_token.strip()
            and self.state.hardcover_book
            and self.state.hardcover_auto_sync
            and self.state.book.book_id
        )
        self._maybe_schedule_hc_sync()
        if not will_sync_hc:
            self._cancel_hc_sync_debounce()
        self._cancel_all_work()
        prev_prefetch = getattr(self, "_pdf_preview_prefetch_task", None)
        if prev_prefetch is not None and not prev_prefetch.done():
            prev_prefetch.cancel()
        self._pdf_preview_prefetch_task = None
        if hasattr(self, "_search_text_cache"):
            self._search_text_cache.clear()
        clear_session_book(self.client.id)
        self._persist_reading_pos_bg()

    def toggle_sidebar(self) -> None:
        self.drawer.toggle()
        self.state.sidebar_open = bool(self.drawer.value)
        save_settings(self.state)

    # --- Layout Builders ---
    def _build_header(self) -> None:
        with ui.header(elevated=False).classes("reader-header px-4 py-1.5 items-center justify-between no-wrap"):
            with ui.row().classes("items-center gap-2 min-w-0 flex-1"):
                self.menu_btn = ui.button(icon="menu", on_click=self.toggle_sidebar).props(
                    "flat round dense size=sm"
                ).tooltip("Contents & Notes")
                ui.button(icon="library_books", on_click=self.show_library).props(
                    "flat round dense size=sm"
                ).tooltip("Library")
                with ui.button(icon="arrow_back", on_click=self.nav_go_back).props(
                    "flat round dense size=sm"
                ).classes("nav-history-btn") as self.nav_back_btn:
                    self.nav_back_tip = ui.tooltip("Back (Alt+←)")
                self.nav_back_btn.set_visibility(False)
                with ui.button(icon="arrow_forward", on_click=self.nav_go_forward).props(
                    "flat round dense size=sm"
                ).classes("nav-history-btn") as self.nav_forward_btn:
                    self.nav_forward_tip = ui.tooltip("Forward (Alt+→)")
                self.nav_forward_btn.set_visibility(False)
                ui.label("minReader").classes("brand-badge hidden sm:inline-block")
                self.book_title_label = ui.label(self.state.book.title).classes(
                    "text-sm font-medium truncate max-w-[180px] sm:max-w-[300px] md:max-w-lg opacity-90"
                )
                with ui.row().classes("items-center gap-1.5 no-wrap min-w-0 cursor-default"):
                    self.header_spinner = ui.spinner(size="xs", color="primary")
                    self.header_spinner.set_visibility(False)
                    self.header_status_label = ui.label("").classes("subtle-meta truncate whitespace-nowrap")
                with ui.element("div").classes("queue-strip") as self.header_queue_bar:
                    with ui.element("div").classes("queue-strip-info"):
                        self.header_queue_html = ui.html("", sanitize=False).classes("queue-strip-inner")
                        self.header_queue_tooltip = ui.tooltip("").classes("text-xs whitespace-pre-line")
                        self.header_queue_tooltip.set_visibility(False)
                    self.parse_pause_btn = (
                        ui.button(icon="pause", on_click=self.toggle_parse_pause)
                        .props("flat dense round size=xs")
                        .classes("queue-toggle-btn")
                        .tooltip("Pause / resume PDF parsing")
                    )
                self.header_queue_bar.set_visibility(False)

            with ui.row().classes("items-center gap-1.5 no-wrap"):
                with ui.element("div").classes("control-pill") as self.view_mode_pill:
                    self.scroll_mode_btn = ui.button(
                        "Scroll", on_click=lambda: self.set_scroll_mode(True)
                    ).props("flat dense no-caps").classes(
                        "mode-btn active-mode" if self.state.continuous_scroll else "mode-btn"
                    )
                    self.page_mode_btn = ui.button(
                        "Page", on_click=lambda: self.set_scroll_mode(False)
                    ).props("flat dense no-caps").classes(
                        "mode-btn" if self.state.continuous_scroll else "mode-btn active-mode"
                    )

                self._build_appearance_popover()

                self.bookmark_btn = ui.button(
                    icon="bookmark_add", on_click=self.toggle_bookmark
                ).props("flat round dense size=sm").tooltip("Bookmark page (B)")

                with ui.button(
                    icon="cloud_queue", on_click=self._refresh_hc_menu
                ).props("flat round dense size=sm").tooltip("Hardcover.app Sync") as self.hc_btn:
                    with ui.menu().props('anchor="bottom right" self="top right"').classes("aa-menu"):
                        self.hc_menu_container = ui.column().classes("w-full gap-2")
                self.hc_btn.set_visibility(False)

                self.pdf_preview_btn = ui.button(
                    icon="picture_as_pdf", on_click=self.toggle_pdf_preview
                ).props("flat round dense size=sm").tooltip("Original PDF page (O)")
                self.pdf_preview_btn.set_visibility(False)

                self.reparse_page_btn = ui.button(
                    icon="refresh", on_click=self.reparse_current_page
                ).props("flat round dense size=sm").tooltip("Re-parse current page (Vision)")
                self.reparse_page_btn.set_visibility(False)

                self._build_settings_popover()

    def _build_reader_stage(self) -> None:
        with ui.element("div").classes("reader-stage") as self.reader_stage:
            with ui.element("div").classes("page-nav-zone").props('title="Previous ([)"').on(
                "click", lambda: self.render_chapter(self.state.chapter_idx - 1) if self.state.chapter_idx > 0 else None
            ) as self.prev_page_zone:
                ui.icon("arrow_left", size="2rem").classes("page-nav-triangle")

            self.canvas_html = ui.element("div").classes("reader-canvas")
            self._build_pdf_preview_card()

            with ui.element("div").classes("page-nav-zone").props('title="Next (])"').on(
                "click",
                lambda: self.render_chapter(self.state.chapter_idx + 1)
                if self.state.chapter_idx + 1 < len(self.state.book.chapters)
                else None,
            ) as self.next_page_zone:
                ui.icon("arrow_right", size="2rem").classes("page-nav-triangle")
        self.prev_page_zone.set_visibility(False)
        self.next_page_zone.set_visibility(False)

    def _build_floating_bar(self) -> None:
        with ui.element("div").classes("floating-bar") as self.floating_bar:
            self.tts_expand_btn = (
                ui.button(icon="headphones", on_click=lambda: self.set_tts_collapsed(False))
                .props("flat round dense size=sm color=white")
                .classes("tts-expand-btn")
                .tooltip("Show audio player")
            )
            with ui.row().classes("items-center gap-1.5 no-wrap") as self.tts_controls_row:
                ui.button(
                    icon="skip_previous",
                    on_click=lambda: self._step_sentence(-1),
                ).props("flat round dense size=sm").tooltip("Previous sentence (Shift+←)")
                self.play_btn = ui.button(icon="play_arrow", on_click=self.toggle_play).props(
                    "round dense unelevated color=primary"
                )
                ui.button(
                    icon="skip_next",
                    on_click=lambda: self._step_sentence(1),
                ).props("flat round dense size=sm").tooltip("Next sentence (Shift+→)")

                ui.select(
                    options=SPEED_OPTIONS,
                    value=self.state.speed,
                    on_change=self.on_speed_change,
                ).props("dense borderless options-dense").classes("w-14 text-xs")

                ui.separator().props("vertical").classes("h-4 opacity-25")

                self.voice_select = ui.select(
                    options=[self.state.voice],
                    value=self.state.voice,
                    on_change=self.on_voice_change,
                ).props("dense borderless options-dense").classes("w-28 text-xs")

            with ui.row().classes("items-center gap-1.5 no-wrap") as self.page_jump_wrap:
                ui.separator().props("vertical").classes("h-4 opacity-25 page-jump-sep")
                with ui.row().classes("items-center gap-0 no-wrap page-jump-box").tooltip("Type page & press Enter (P)"):
                    self.page_jump_input = (
                        ui.input(placeholder="1")
                        .props("dense borderless type=number input-class='page-jump-field'")
                        .classes("page-jump-input")
                    )
                    self.page_jump_input.on("keydown.enter", self._on_page_jump)
                    self.page_jump_input.on("blur", lambda: self.page_jump_input.set_value(""))
                    self.page_jump_total = ui.label("/1").classes("page-total-text")

            self.tts_minimize_btn = (
                ui.button(icon="keyboard_arrow_down", on_click=lambda: self.set_tts_collapsed(True))
                .props("flat round dense size=sm")
                .classes("tts-minimize-btn")
                .tooltip("Minimize player")
            )

    def mount(self) -> None:
        """Attach static assets, bind client events, build layout, and enter the Library view."""
        s = self.state
        contrast_pct = {"full": "100%", "soft": "82%", "muted": "68%"}.get(s.text_contrast, "100%")
        pending_op = {"subtle": "0.52", "medium": "0.34", "strong": "0.20"}.get(s.reveal_dim, "0.34")
        init_root_script = (
            "(function(){var d=document.documentElement,r=d.style;"
            f"d.setAttribute('data-theme',{json.dumps(s.theme)});"
            f"r.setProperty('--reader-font-family',{json.dumps(font_css(s.font_name))});"
            f"r.setProperty('--reader-font-size',{json.dumps(f'{s.font_size}px')});"
            f"r.setProperty('--reader-max-width',{json.dumps(s.max_width)});"
            f"r.setProperty('--reader-line-height',{json.dumps(f'{s.line_height:.2f}')});"
            f"r.setProperty('--reader-text-align',{json.dumps(s.text_align)});"
            f"r.setProperty('--reader-letter-spacing',{json.dumps(f'{s.letter_spacing:.3f}em')});"
            f"r.setProperty('--reader-word-spacing',{json.dumps(f'{s.word_spacing:.3f}em')});"
            f"r.setProperty('--reader-text-pct',{json.dumps(contrast_pct)});"
            f"r.setProperty('--reader-pending-opacity',{json.dumps(pending_op)});"
            "})();"
        ).replace("</", "<\\/")
        ui.add_head_html(
            f'<link rel="stylesheet" href="{_static_asset_url("reader.css")}">'
            f"<script>{init_root_script}</script>"
            '<link rel="preconnect" href="https://fonts.googleapis.com">'
            '<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>'
            '<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Atkinson+Hyperlegible:ital,wght@0,400;0,700;1,400&family=Lexend:wght@300..700&display=swap">'
            '<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css">'
            '<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js"></script>'
            '<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/contrib/auto-render.min.js"></script>'
        )
        ui.add_body_html(
            '<div class="reading-progress-bar"><div class="reading-progress-fill"></div></div>'
            '<audio id="reader-audio" preload="auto" style="display:none;"></audio>'
            f'<script src="{_static_asset_url("reader.js")}"></script>'
        )

        for event_name, handler in (
            ("word-click", self.on_word_click),
            ("jump-page", self.on_jump_page),
            ("audio-ended", self.on_audio_ended),
            ("audio-error", self.on_audio_error),
            ("reader-key", self.on_reader_key),
            ("chapter-visible", self.on_chapter_visible),
            ("chapter-active", self.on_chapter_active),
            ("open-search", self.on_open_search),
            ("lookup-request", self.on_lookup_request),
            ("close-lookup", self.on_escape_key),
            ("toggle-pdf-preview", self.toggle_pdf_preview),
            ("sidebar-resize", self.on_sidebar_resize),
            ("pdf-preview-resize", self.on_pdf_preview_resize),
            ("add-highlight", self.on_add_highlight),
            ("toggle-bookmark", self.toggle_bookmark),
            ("toggle-shortcuts", self.toggle_shortcuts),
        ):
            ui.on(event_name, handler)
        self.client.on_disconnect(self._on_client_disconnect)

        self._build_sidebar()
        self._build_header()
        self._build_library_view()
        self._build_reader_stage()
        self._build_lookup_card()
        self._build_shortcuts_dialog()
        self._build_floating_bar()

        self.show_library()
        self.js(f"window.minReader.applyTheme({json.dumps(self.state.theme)});")
        self._apply_typography()
        asyncio.create_task(self._load_voices_async())
        asyncio.create_task(self.load_local_fonts(silent_only=True))
