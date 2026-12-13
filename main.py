"""minReader — Local PDF & EPUB Read-Along Web App (NiceGUI + Kyutai Pocket TTS)."""

from __future__ import annotations

import argparse
import asyncio
import heapq
import html
import json
import logging
import os
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from fastapi import HTTPException
from fastapi.responses import FileResponse, JSONResponse, Response
from nicegui import app, ui

from hardcover import (
    DEFAULT_HARDCOVER_TOKEN,
    HardcoverBook,
    close_hc_client_async,
    delete_hardcover_link,
    fetch_user_book_state_async,
    load_hardcover_link,
    map_hc_page_to_chapter_idx,
    map_progress_to_hc_page,
    save_hardcover_link,
    search_books_async,
    sync_progress_async,
    verify_token_async,
)
from models import CACHE_ROOT, Book, Chapter, MediaItem, Sentence
from parser import (
    DEFAULT_LANGUAGE,
    DEFAULT_LLM_API_KEY,
    DEFAULT_LLM_MODEL,
    DEFAULT_LLM_URL,
    _close_cached_pdf_doc,
    ask_lookup_followup_async,
    book_cover_path,
    close_http_client_async,
    delete_cached_book,
    explain_selection_async,
    export_annotations_markdown,
    flush_pending_saves,
    has_pdf_source,
    list_cached_books,
    load_annotations,
    load_cached_book,
    load_reading_position,
    parse_book_bytes,
    parse_pdf_page_async,
    render_pdf_page_image,
    save_annotations,
    save_reading_position,
)
from tts import DEFAULT_HF_TOKEN, DEFAULT_VOICE, SynthesizedSentence, TTSEngine, verify_hf_token_async

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Shared TTS engine (loads model once, shares LRU cache across requests).
tts_engine = TTSEngine()
# In-memory store for extracted PDF/EPUB images served via /api/media/{media_id}.
media_store: dict[str, MediaItem] = {}
# Max concurrent LLM page requests (matches llama-server --parallel slots).
LLM_PARALLEL = max(1, int(os.environ.get("MINREADER_LLM_PARALLEL", "1")))
# Persisted UI preferences (never stores reading position).
SETTINGS_PATH = Path(
    os.environ.get("MINREADER_SETTINGS_PATH", str(CACHE_ROOT / "settings.json"))
)

_SETTING_KEYS = (
    "voice",
    "speed",
    "theme",
    "font_name",
    "font_size",
    "max_width",
    "line_height",
    "text_align",
    "para_style",
    "two_column",
    "continuous_scroll",
    "llm_url",
    "llm_model",
    "llm_api_key",
    "target_language",
    "background_parse",
    "hardcover_token",
    "hardcover_auto_sync",
    "hf_token",
    "sidebar_width",
    "pdf_preview_width_vw",
    "tts_bar_collapsed",
)


def _load_settings() -> dict:
    if not SETTINGS_PATH.exists():
        return {}
    try:
        data = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception as exc:
        logger.warning("Could not load settings from %s: %s", SETTINGS_PATH, exc)
        return {}


def _save_settings(state: ReaderState) -> None:
    try:
        SETTINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
        payload = {k: getattr(state, k) for k in _SETTING_KEYS}
        tmp = SETTINGS_PATH.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        tmp.replace(SETTINGS_PATH)
    except Exception as exc:
        logger.warning("Could not save settings to %s: %s", SETTINGS_PATH, exc)

SPEED_OPTIONS = {
    0.75: "0.75x",
    1.0: "1.0x",
    1.25: "1.25x",
    1.5: "1.5x",
    2.0: "2.0x",
}

LANGUAGE_OPTIONS = [
    DEFAULT_LANGUAGE,
    "English",
    "Spanish",
    "French",
    "German",
    "Japanese",
    "Chinese",
]

FONT_PRESETS: dict[str, str] = {
    "Serif (Georgia)": 'Georgia, "Iowan Old Style", "Liberation Serif", "Noto Serif", serif',
    "Sans (System)": '-apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", "Noto Sans", sans-serif',
    "Book (Charter)": 'Charter, "Bitstream Charter", "Palatino Linotype", "URW Palladio L", Georgia, serif',
    "Classic (Garamond)": 'Garamond, "EB Garamond", "Hoefler Text", "Times New Roman", serif',
    "Mono": '"JetBrains Mono", "Fira Code", "Liberation Mono", ui-monospace, monospace',
}
DEFAULT_FONT = "Serif (Georgia)"

# (key, label, is_dark, bg_hex, surface_hex, fg_hex, accent_hex)
THEME_OPTIONS: tuple[tuple[str, str, bool, str, str, str, str], ...] = (
    ("dark", "Dark", True, "#111317", "#181b21", "#e5e7eb", "#f59e0b"),
    ("oled-black", "OLED Black", True, "#000000", "#0d0f12", "#e4e6ea", "#f59e0b"),
    ("gruvbox-dark", "Gruvbox Dark", True, "#282828", "#32302f", "#ebdbb2", "#fabd2f"),
    ("catppuccin-mocha", "Catppuccin Mocha", True, "#1e1e2e", "#26263a", "#cdd6f4", "#cba6f7"),
    ("catppuccin-macchiato", "Macchiato", True, "#24273a", "#2d3148", "#cad3f5", "#8aadf4"),
    ("tokyo-night", "Tokyo Night", True, "#1a1b26", "#24283b", "#c0caf5", "#7aa2f7"),
    ("nord", "Nord", True, "#2e3440", "#3b4252", "#eceff4", "#88c0d0"),
    ("dracula", "Dracula", True, "#282a36", "#313444", "#f8f8f2", "#bd93f9"),
    ("one-dark", "One Dark", True, "#282c34", "#313640", "#d7dae0", "#61afef"),
    ("monokai-pro", "Monokai Pro", True, "#2d2a2e", "#383539", "#fcfcfa", "#ffd866"),
    ("solarized-dark", "Solarized Dark", True, "#002b36", "#073642", "#a9b7b7", "#2aa198"),
    ("rose-pine", "Rosé Pine", True, "#191724", "#1f1d2e", "#e0def4", "#ebbcba"),
    ("everforest", "Everforest", True, "#2d353b", "#343f44", "#d3c6aa", "#a7c080"),
    ("kanagawa", "Kanagawa", True, "#1f1f28", "#2a2a37", "#dcd7ba", "#e6c384"),
    ("ayu-mirage", "Ayu Mirage", True, "#1f2430", "#272d3b", "#cbccc6", "#ffcc66"),
    ("light", "Light", False, "#fafaf8", "#ffffff", "#1b1f24", "#d97706"),
    ("sepia", "Sepia", False, "#f5ecd9", "#fbf5e6", "#3b2f21", "#b45309"),
    ("gruvbox-light", "Gruvbox Light", False, "#fbf1c7", "#f2e5bc", "#3c3836", "#b57614"),
    ("catppuccin-latte", "Catppuccin Latte", False, "#eff1f5", "#e6e9ef", "#4c4f69", "#8839ef"),
    ("solarized-light", "Solarized Light", False, "#fdf6e3", "#eee8d5", "#586e75", "#b58900"),
)
LIGHT_THEMES: frozenset[str] = frozenset(k for k, _lbl, is_dark, *_rest in THEME_OPTIONS if not is_dark)

STATIC_DIR = Path(__file__).parent / "static"
app.add_static_files("/static", str(STATIC_DIR))


async def _on_app_shutdown() -> None:
    """Flush pending cache writes and close shared HTTP/PDF/TTS resources cleanly."""
    flush_pending_saves()
    _close_cached_pdf_doc()
    await close_http_client_async()
    await close_hc_client_async()
    tts_engine.shutdown()


app.on_shutdown(_on_app_shutdown)


@app.get("/api/health")
async def health_check() -> JSONResponse:
    """Simple health check endpoint."""
    return JSONResponse({"status": "ok", "tts_loaded": tts_engine.is_loaded})


@app.get("/api/audio/{cache_key}")
async def get_audio(cache_key: str) -> Response:
    """Serve synthesized WAV bytes for a cached sentence."""
    item = tts_engine.get_cached(cache_key)
    if item is None:
        raise HTTPException(status_code=404, detail="Audio chunk not found in cache")
    return Response(
        content=item.wav_bytes,
        media_type="audio/wav",
        headers={
            "Cache-Control": "public, max-age=3600",
            "Accept-Ranges": "bytes",
        },
    )


@app.get("/api/media/{media_id}")
async def get_media(media_id: str) -> Response:
    """Serve an extracted PDF/EPUB image (zero-copy from disk when cached)."""
    item = media_store.get(media_id)
    if item is None:
        raise HTTPException(status_code=404, detail="Media item not found")
    if item.disk_path is not None and item.disk_path.exists():
        return FileResponse(
            item.disk_path,
            media_type=item.mime_type,
            headers={"Cache-Control": "public, max-age=3600"},
        )
    return Response(
        content=item.data,
        media_type=item.mime_type,
        headers={"Cache-Control": "public, max-age=3600"},
    )


@app.get("/api/pdf-page/{book_id}/{page_idx}")
async def get_pdf_page(book_id: str, page_idx: int) -> Response:
    """Render and serve the original PDF page image on demand for side-by-side preview."""
    jpg_bytes = await asyncio.to_thread(render_pdf_page_image, book_id, page_idx, 150)
    if jpg_bytes is None:
        raise HTTPException(status_code=404, detail="PDF page preview unavailable")
    return Response(
        content=jpg_bytes,
        media_type="image/jpeg",
        headers={"Cache-Control": "private, max-age=3600"},
    )


@app.get("/api/cover/{book_id}")
async def get_book_cover(book_id: str) -> Response:
    """Serve the cached JPEG cover thumbnail for a PDF or EPUB book."""
    if not book_id or "/" in book_id or "\\" in book_id or ".." in book_id:
        raise HTTPException(status_code=404, detail="Cover not found")
    path = book_cover_path(book_id)
    if not path.exists():
        raise HTTPException(status_code=404, detail="Cover not found")
    return FileResponse(
        path,
        media_type="image/jpeg",
        headers={"Cache-Control": "public, max-age=86400"},
    )


def _chapter_divider_label(chapter: Chapter) -> str:
    if chapter.group_title and chapter.group_title != chapter.title:
        return f"{chapter.group_title} · {chapter.title}"
    return chapter.title


def _render_chapter_html(chapter: Chapter) -> str:
    """Render a chapter's pre-built HTML (or waiting placeholder for unparsed PDF pages)."""
    label = _chapter_divider_label(chapter)
    if not chapter.is_parsed:
        return (
            f'<h1 class="reader-chapter-title">{html.escape(label)}</h1>\n'
            f'<p class="reader-placeholder">'
            f'<span>Waiting to parse {html.escape(chapter.title)}...</span>'
            f"</p>"
        )
    return chapter.rendered_html or f'<h1 class="reader-chapter-title">{html.escape(label)}</h1>'


def _render_book_continuous_html(book: Book) -> str:
    """Render all chapters/pages as continuous scrollable sections."""
    sections: list[str] = []
    for idx, ch in enumerate(book.chapters):
        parsed_attr = "1" if ch.is_parsed else "0"
        inner = _render_chapter_html(ch)
        sections.append(
            f'<section id="chapter-{idx}" data-chapter="{idx}" '
            f'data-parsed="{parsed_attr}" class="reader-section">{inner}</section>'
        )
    return "\n".join(sections)


@dataclass(slots=True)
class ReaderState:
    """Per-client reading and playback state."""

    book: Book = field(default_factory=lambda: Book(book_id="", title="", source_format="epub"))
    chapter_idx: int = 0
    sentence_idx: int = 0
    word_id: int = 0
    is_playing: bool = False
    voice: str = DEFAULT_VOICE
    speed: float = 1.0
    theme: str = "dark"
    font_name: str = DEFAULT_FONT
    font_size: int = 19
    max_width: str = "66cqi"
    line_height: float = 1.78
    text_align: str = "left"
    para_style: str = "spaced"
    two_column: bool = False
    continuous_scroll: bool = True
    llm_url: str = field(default_factory=lambda: DEFAULT_LLM_URL)
    llm_model: str = field(default_factory=lambda: DEFAULT_LLM_MODEL)
    llm_api_key: str = field(default_factory=lambda: DEFAULT_LLM_API_KEY)
    target_language: str = DEFAULT_LANGUAGE
    background_parse: bool = False
    hardcover_token: str = field(default_factory=lambda: DEFAULT_HARDCOVER_TOKEN)
    hardcover_auto_sync: bool = True
    hardcover_book: HardcoverBook | None = None
    hf_token: str = field(default_factory=lambda: DEFAULT_HF_TOKEN)
    sidebar_width: int = 320
    pdf_preview_width_vw: int = 32
    tts_bar_collapsed: bool = False
    loaded_synth: SynthesizedSentence | None = None
    synth_generation: int = 0

    @property
    def current_chapter(self) -> Chapter | None:
        if 0 <= self.chapter_idx < len(self.book.chapters):
            return self.book.chapters[self.chapter_idx]
        return None

    @property
    def current_sentence(self) -> Sentence | None:
        ch = self.current_chapter
        if ch and 0 <= self.sentence_idx < len(ch.sentences):
            return ch.sentences[self.sentence_idx]
        return None


@ui.page("/")
async def reader_page() -> None:
    ui.add_head_html(
        '<link rel="stylesheet" href="/static/reader.css">'
        '<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css">'
        '<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js"></script>'
        '<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/contrib/auto-render.min.js"></script>'
    )
    ui.add_body_html(
        '<div class="reading-progress-bar"><div class="reading-progress-fill"></div></div>'
        '<audio id="reader-audio" preload="auto" style="display:none;"></audio>'
        '<script src="/static/reader.js"></script>'
    )

    saved = _load_settings()
    state = ReaderState(**{k: saved[k] for k in _SETTING_KEYS if k in saved})
    state.sidebar_width = max(200, min(900, int(state.sidebar_width or 320)))
    state.pdf_preview_width_vw = max(22, min(62, int(state.pdf_preview_width_vw or 32)))
    if state.hf_token.strip():
        tts_engine.set_hf_token(state.hf_token)
    client = ui.context.client
    dark_mode = ui.dark_mode(value=state.theme not in LIGHT_THEMES)

    async def _load_voices_async() -> None:
        did_set_busy = not tts_engine.is_loaded
        if did_set_busy:
            header_status_label.set_text("Loading TTS model...")
            header_status_label.set_visibility(True)
            _set_llm_busy(1)
        try:
            loaded_voices = await asyncio.to_thread(tts_engine.get_voices)
            if loaded_voices:
                if state.voice not in loaded_voices:
                    state.voice = loaded_voices[0]
                voice_select.set_options(loaded_voices, value=state.voice)
        except Exception as exc:
            logger.error("Failed to load Pocket TTS voices: %s", exc)
            ui.notify(f"TTS model warning: {exc}", type="warning", timeout=8000)
        finally:
            if did_set_busy:
                _set_llm_busy(-1)
            if in_library:
                header_status_label.set_text("")
                header_status_label.set_visibility(False)
            else:
                _update_header_status()

    # --- Helper callbacks ---
    def _sync_page_jump(idx: int | None = None) -> None:
        total_ch = len(state.book.chapters)
        cur = state.chapter_idx if idx is None else idx
        page_jump_wrap.set_visibility(total_ch > 1)
        if not (0 <= cur < total_ch):
            page_jump_total.set_text("/0")
            return
        page_jump_input.props(f'placeholder="{cur + 1}"')
        page_jump_total.set_text(f"/{total_ch}")

    def update_play_button() -> None:
        play_btn.props(f'icon={"pause" if state.is_playing else "play_arrow"}')

    def _is_synth_loaded(ch: Chapter, sentence_id: int) -> bool:
        loaded = state.loaded_synth
        return (
            loaded is not None
            and loaded.book_id == state.book.book_id
            and loaded.chapter_id == ch.chapter_id
            and loaded.sentence_id == sentence_id
            and loaded.voice == state.voice
        )

    def _word_start_sec(synth: SynthesizedSentence, word_id: int) -> float:
        for timing in synth.timings:
            if timing.word_id == word_id:
                return timing.start_sec
        return 0.0

    def prefetch_next(lookahead: int = 2) -> None:
        ch = state.current_chapter
        if not ch:
            return
        # Proactively parse the next PDF page when nearing the end of the current page.
        if (
            state.book.source_format == "pdf"
            and len(ch.sentences) - state.sentence_idx <= 3
            and state.chapter_idx + 1 < len(state.book.chapters)
            and not state.book.chapters[state.chapter_idx + 1].is_parsed
        ):
            _schedule_batch(state.book, state.chapter_idx + 1)

        remaining = lookahead
        # Prefetch up to `lookahead` sentences in the current chapter, then spill into subsequent parsed chapters.
        for s_idx in range(state.sentence_idx + 1, len(ch.sentences)):
            if remaining <= 0:
                return
            tts_engine.prefetch_sentence(
                state.book.book_id,
                ch.chapter_id,
                ch.sentences[s_idx],
                voice=state.voice,
            )
            remaining -= 1

        if remaining > 0:
            for next_ch in state.book.chapters[state.chapter_idx + 1 :]:
                if not next_ch.is_parsed:
                    break
                for sent in next_ch.sentences:
                    if remaining <= 0:
                        return
                    tts_engine.prefetch_sentence(
                        state.book.book_id,
                        next_ch.chapter_id,
                        sent,
                        voice=state.voice,
                    )
                    remaining -= 1

    async def load_and_play_sentence(
        sentence_idx: int,
        target_word_id: int | None = None,
        auto_play: bool = True,
    ) -> None:
        ch = state.current_chapter
        if not ch or not (0 <= sentence_idx < len(ch.sentences)):
            state.is_playing = False
            update_play_button()
            return

        sent = ch.sentences[sentence_idx]
        state.sentence_idx = sentence_idx
        state.word_id = target_word_id if target_word_id is not None else sent.w0
        state.synth_generation += 1
        gen = state.synth_generation
        _sync_page_jump()

        # Highlight target word immediately for instant visual feedback.
        client.run_javascript(f"window.minReader.highlightOnly({state.chapter_idx}, {state.word_id});")

        try:
            synth = await tts_engine.synthesize_sentence_async(
                state.book.book_id,
                ch.chapter_id,
                sent,
                voice=state.voice,
            )
        except Exception as exc:
            logger.exception("TTS synthesis failed")
            ui.notify(f"Synthesis error: {exc}", type="negative")
            state.is_playing = False
            update_play_button()
            return

        # Ignore stale synthesis if user jumped elsewhere while this was running.
        if gen != state.synth_generation:
            return

        state.loaded_synth = synth
        start_sec = _word_start_sec(synth, state.word_id)

        state.is_playing = auto_play
        update_play_button()

        audio_url = f"/api/audio/{synth.cache_key}"
        timings_json = json.dumps([t.to_dict() for t in synth.timings])
        client.run_javascript(
            f"window.minReader.loadAndPlay("
            f"{json.dumps(audio_url)}, {timings_json}, {start_sec:.4f}, "
            f"{state.chapter_idx}, {state.word_id}, {'true' if auto_play else 'false'}, {state.speed:.2f});"
        )
        prefetch_next()

    async def seek_to_word(
        word_id: int,
        chapter_idx: int | None = None,
        auto_play: bool | None = None,
    ) -> None:
        if chapter_idx is not None and chapter_idx != state.chapter_idx:
            if not (0 <= chapter_idx < len(state.book.chapters)):
                return
            state.chapter_idx = chapter_idx
            state.loaded_synth = None
            _set_active_chapter_button(chapter_idx)
            if state.book.source_format == "pdf":
                _schedule_batch(state.book, chapter_idx + 1)

        ch = state.current_chapter
        if not ch:
            return
        sent_id = ch.find_sentence_for_word(word_id)
        if sent_id is None:
            return

        should_play = state.is_playing if auto_play is None else auto_play
        state.word_id = word_id

        # Fast path: word is in the currently loaded sentence with matching voice.
        if _is_synth_loaded(ch, sent_id):
            start_sec = _word_start_sec(state.loaded_synth, word_id)
            state.sentence_idx = sent_id
            state.is_playing = should_play
            update_play_button()
            _sync_page_jump()
            client.run_javascript(
                f"window.minReader.seekWithinCurrent("
                f"{start_sec:.4f}, {state.chapter_idx}, {word_id}, {'true' if should_play else 'false'});"
            )
            return

        # Different sentence: synthesize/load it and jump to word's start_sec.
        await load_and_play_sentence(
            sent_id,
            target_word_id=word_id,
            auto_play=should_play,
        )

    def _stop_playback() -> None:
        state.is_playing = False
        state.loaded_synth = None
        state.synth_generation += 1
        update_play_button()
        client.run_javascript("window.minReader.stop();")

    hc_sync_debounce_task: asyncio.Task | None = None
    opened_chapter_idx: int = 0

    def _cancel_hc_sync_debounce() -> None:
        nonlocal hc_sync_debounce_task
        if hc_sync_debounce_task is not None and not hc_sync_debounce_task.done():
            hc_sync_debounce_task.cancel()
        hc_sync_debounce_task = None

    def _maybe_schedule_hc_sync(*, delay: float = 0.0) -> None:
        nonlocal hc_sync_debounce_task
        if not (state.hardcover_token.strip() and state.hardcover_book and state.hardcover_auto_sync and state.book.book_id):
            return
        _cancel_hc_sync_debounce()
        snap = (
            state.hardcover_token,
            state.hardcover_book,
            state.chapter_idx,
            len(state.book.chapters),
            state.book.book_id,
        )
        if delay <= 0:
            asyncio.create_task(_auto_sync_hc(*snap))
            return

        async def _delayed() -> None:
            await asyncio.sleep(delay)
            await _auto_sync_hc(*snap)

        hc_sync_debounce_task = asyncio.create_task(_delayed())

    async def _advance_to_next_spoken_chapter(*, seamless: bool = False) -> bool:
        next_ch_idx = state.chapter_idx + 1
        while next_ch_idx < len(state.book.chapters):
            await render_chapter(next_ch_idx, preserve_scroll_dom=True, seamless=seamless)
            if state.chapter_idx != next_ch_idx:
                return True
            if state.book.chapters[next_ch_idx].sentences:
                await load_and_play_sentence(0, auto_play=True)
                return True
            next_ch_idx += 1
        return False

    async def toggle_play() -> None:
        if state.is_playing:
            state.is_playing = False
            update_play_button()
            client.run_javascript("window.minReader.pause();")
            _maybe_schedule_hc_sync()
            return

        ch = state.current_chapter
        if not ch:
            return
        if not ch.sentences:
            await _advance_to_next_spoken_chapter()
            return

        if _is_synth_loaded(ch, state.sentence_idx):
            state.is_playing = True
            update_play_button()
            client.run_javascript("window.minReader.play();")
            prefetch_next()
        else:
            await load_and_play_sentence(
                state.sentence_idx,
                target_word_id=state.word_id,
                auto_play=True,
            )

    pending_pages: set[int] = set()
    active_workers: dict[int, asyncio.Task] = {}
    page_waiters: dict[int, list[asyncio.Future]] = {}
    toc_entries: list[tuple[int, ui.element, ui.expansion | None]] = []
    toc_rows_by_page: dict[int, list[ui.element]] = {}
    toc_group_expansions: list[tuple[int, int, ui.expansion]] = []
    active_toc_el: ui.element | None = None
    active_toc_exp: ui.expansion | None = None
    book_generation = 0
    inflight_llm_count = 0
    lookup_inflight = 0
    parse_paused = False

    def _queue_priority_key(page_idx: int) -> tuple[int, int]:
        return (abs(page_idx - state.chapter_idx), 0 if page_idx >= state.chapter_idx else 1)

    def _set_llm_busy(delta: int) -> None:
        nonlocal inflight_llm_count
        inflight_llm_count = max(0, inflight_llm_count + delta)
        try:
            header_spinner.set_visibility(inflight_llm_count > 0 and not header_queue_bar.visible)
        except Exception:
            pass

    last_saved_pos: tuple[str, int] | None = None

    def _update_reading_progress(idx: int) -> None:
        nonlocal last_saved_pos
        total = len(state.book.chapters)
        pct = ((idx + 1) / total * 100.0) if (not in_library and total > 0) else 0.0
        try:
            client.run_javascript(f"window.minReader.setProgress({pct:.2f});")
        except Exception:
            pass
        if not in_library and state.book.book_id and total > 0:
            pos_key = (state.book.book_id, idx)
            if pos_key != last_saved_pos:
                last_saved_pos = pos_key
                save_reading_position(state.book.book_id, idx, state.sentence_idx)
                _maybe_schedule_hc_sync(delay=10.0)

    def _set_active_chapter_button(idx: int) -> None:
        nonlocal active_toc_el, active_toc_exp
        try:
            _sync_page_jump(idx)
        except Exception:
            pass
        _update_reading_progress(idx)
        _update_bookmark_btn()
        _sync_pdf_preview(idx)
        if not toc_entries:
            return
        chosen: tuple[int, ui.element, ui.expansion | None] = toc_entries[0]
        best_page = -1
        for entry in toc_entries:
            if best_page < entry[0] <= idx:
                best_page = entry[0]
                chosen = entry
        _page, new_el, new_exp = chosen
        if active_toc_el is not None and active_toc_el is not new_el:
            try:
                active_toc_el.classes(remove="active-chapter")
            except Exception:
                pass
        prev_exp = active_toc_exp
        active_toc_el = new_el
        active_toc_exp = new_exp
        try:
            new_el.classes(add="active-chapter")
        except Exception:
            pass
        opened_new_group = new_exp is not None and new_exp is not prev_exp
        if new_exp is not None:
            try:
                new_exp.open()
            except Exception:
                pass
        delay_ms = 220 if opened_new_group else 30
        try:
            client.run_javascript(f"window.minReader.scrollSidebarToActive({delay_ms});")
        except Exception:
            pass

    def _resolve_waiters(page_idx: int, exc: BaseException | None = None) -> None:
        for fut in page_waiters.pop(page_idx, ()):
            if not fut.done():
                if isinstance(exc, asyncio.CancelledError):
                    fut.cancel()
                elif exc is not None:
                    fut.set_exception(exc)
                else:
                    fut.set_result(page_idx)

    def _cancel_parse_tasks() -> None:
        pending_pages.clear()
        for t in list(active_workers.values()):
            if not t.done():
                t.cancel()
        active_workers.clear()
        for p_idx in list(page_waiters.keys()):
            _resolve_waiters(p_idx, asyncio.CancelledError())
        try:
            _update_header_status()
        except Exception:
            pass

    def _cancel_all_work() -> None:
        """Stop playback and cancel all queued/in-flight LLM tasks (httpx.AsyncClient closes sockets natively)."""
        _stop_playback()
        _cancel_parse_tasks()

    async def _preempt_background_pages(exclude: int | None = None) -> None:
        """Cancel in-flight background page parses (no active waiters) and re-queue them so urgent work runs immediately."""
        cancelled: list[asyncio.Task] = []
        for p_idx, task in list(active_workers.items()):
            if p_idx != exclude and p_idx not in page_waiters and not task.done():
                task.cancel()
                pending_pages.add(p_idx)
                cancelled.append(task)
        if cancelled:
            await asyncio.gather(*cancelled, return_exceptions=True)

    async def toggle_parse_pause() -> None:
        nonlocal parse_paused
        parse_paused = not parse_paused
        if parse_paused:
            await _preempt_background_pages()
        elif state.book.source_format == "pdf" and state.background_parse and not pending_pages:
            _enqueue_full_book(state.book)
        else:
            _pump_queue(state.book)
        _update_header_status()

    def _pump_queue(book: Book) -> None:
        """Fill free LLM_PARALLEL slots with whichever queued pages are closest to state.chapter_idx."""
        if state.book is not book or book.source_format != "pdf" or not has_pdf_source(book):
            return
        while lookup_inflight == 0 and len(active_workers) < LLM_PARALLEL and pending_pages:
            if parse_paused:
                urgent = [p for p in pending_pages if p in page_waiters]
                if not urgent:
                    break
                next_page = min(urgent, key=_queue_priority_key)
            else:
                next_page = min(pending_pages, key=_queue_priority_key)
            pending_pages.discard(next_page)
            if not (0 <= next_page < len(book.chapters)) or book.chapters[next_page].is_parsed:
                _resolve_waiters(next_page)
                continue
            if next_page in active_workers:
                continue
            task = asyncio.create_task(_run_page_worker(book, next_page))
            active_workers[next_page] = task
        try:
            _update_header_status()
        except Exception:
            pass

    def _schedule_batch(book: Book, start_idx: int) -> None:
        """Enqueue a LLM_PARALLEL-sized batch into the priority queue and pump workers."""
        if book.source_format != "pdf" or not (0 <= start_idx < len(book.chapters)):
            return
        for i in range(start_idx, min(len(book.chapters), start_idx + LLM_PARALLEL)):
            if not book.chapters[i].is_parsed and i not in active_workers:
                pending_pages.add(i)
        _pump_queue(book)

    def _enqueue_full_book(book: Book) -> None:
        """Enqueue all unparsed PDF pages into the priority queue and pump workers."""
        if book.source_format != "pdf":
            return
        for i, ch in enumerate(book.chapters):
            if not ch.is_parsed and i not in active_workers:
                pending_pages.add(i)
        _pump_queue(book)

    async def _run_page_worker(book: Book, page_idx: int) -> None:
        _set_llm_busy(1)
        err: BaseException | None = None
        try:
            await parse_pdf_page_async(
                book,
                page_idx,
                llm_url=state.llm_url,
                target_language=state.target_language,
                llm_model=state.llm_model,
                llm_api_key=state.llm_api_key,
            )
            for mid, item in book.media.items():
                if mid not in media_store:
                    media_store[mid] = item
            if state.book is book:
                _refresh_toc_parsed_state(book, page_idx)
                if state.continuous_scroll and 0 <= page_idx < len(book.chapters):
                    inner = _render_chapter_html(book.chapters[page_idx])
                    try:
                        client.run_javascript(
                            f"window.minReader.updateSectionHtml({page_idx}, {json.dumps(inner)});"
                        )
                    except Exception:
                        pass
        except asyncio.CancelledError:
            err = asyncio.CancelledError()
            raise
        except Exception as exc:
            err = exc
            logger.warning("Page %d parse failed: %s", page_idx + 1, exc)
        finally:
            _set_llm_busy(-1)
            if active_workers.get(page_idx) is asyncio.current_task():
                active_workers.pop(page_idx, None)
            if state.book is book:
                _resolve_waiters(page_idx, err)
                _pump_queue(book)
            else:
                try:
                    _update_header_status()
                except Exception:
                    pass

    async def _parse_page(book: Book, page_idx: int) -> None:
        """Enqueue a LLM_PARALLEL batch starting at page_idx and await only page_idx itself."""
        if not (0 <= page_idx < len(book.chapters)) or book.chapters[page_idx].is_parsed:
            return

        loop = asyncio.get_running_loop()
        fut: asyncio.Future = loop.create_future()
        page_waiters.setdefault(page_idx, []).append(fut)
        try:
            _schedule_batch(book, page_idx)
            if book.chapters[page_idx].is_parsed:
                return
            await fut
        finally:
            waiters = page_waiters.get(page_idx)
            if waiters and fut in waiters:
                waiters.remove(fut)
                if not waiters:
                    page_waiters.pop(page_idx, None)
            if not fut.done():
                fut.cancel()

    def _sync_canvas_format() -> None:
        if state.book.source_format == "pdf":
            canvas_html.classes(add="is-pdf")
        else:
            canvas_html.classes(remove="is-pdf")

    async def render_book_view(target_idx: int = 0) -> None:
        """Render the full continuous-scroll document (or single page when in Page mode)."""
        if not state.continuous_scroll:
            client.run_javascript("window.minReader.clearScrollObserver();")
            await render_chapter(target_idx)
            if state.book.source_format == "pdf" and state.background_parse:
                _enqueue_full_book(state.book)
            return

        if not (0 <= target_idx < len(state.book.chapters)):
            target_idx = 0
        state.chapter_idx = target_idx
        state.sentence_idx = 0
        state.word_id = 0
        _stop_playback()

        book_title_label.set_text(state.book.title)
        _sync_canvas_format()
        canvas_html.set_content(_render_book_continuous_html(state.book))
        _sync_page_jump()
        update_page_nav()
        _set_active_chapter_button(target_idx)
        client.run_javascript("window.minReader.initScrollObserver();")
        if target_idx > 0:
            client.run_javascript(f"window.minReader.scrollToChapter({target_idx}, true);")
        else:
            client.run_javascript("window.scrollTo({ top: 0, behavior: 'auto' });")

        if state.book.source_format == "pdf":
            if state.background_parse:
                _enqueue_full_book(state.book)
            else:
                _schedule_batch(state.book, target_idx)

    async def render_chapter(
        chapter_idx: int,
        preserve_scroll_dom: bool = False,
        seamless: bool = False,
    ) -> None:
        if not (0 <= chapter_idx < len(state.book.chapters)):
            return
        ch = state.book.chapters[chapter_idx]
        state.chapter_idx = chapter_idx
        state.sentence_idx = 0
        state.word_id = 0
        state.loaded_synth = None
        state.synth_generation += 1
        gen = state.synth_generation
        if not (seamless and ch.is_parsed):
            state.is_playing = False
            update_play_button()
            client.run_javascript("window.minReader.stop();")

        book_title_label.set_text(state.book.title)
        _sync_canvas_format()
        _set_active_chapter_button(chapter_idx)
        update_page_nav()
        if pending_pages or active_workers:
            _update_header_status()

        if state.continuous_scroll:
            if not preserve_scroll_dom:
                client.run_javascript(f"window.minReader.scrollToChapter({chapter_idx}, true);")
        elif not ch.is_parsed and state.book.source_format == "pdf":
            canvas_html.set_content(_render_chapter_html(ch))

        if not ch.is_parsed and state.book.source_format == "pdf":
            if not has_pdf_source(state.book):
                if not state.continuous_scroll:
                    canvas_html.set_content(
                        f'<h1 class="reader-chapter-title">{html.escape(ch.title)}</h1>'
                        f'<p class="reader-placeholder"><span>Drop the original PDF to parse remaining pages.</span></p>'
                    )
                ui.notify("Drop the original PDF to parse remaining pages.", type="info")
                _sync_page_jump()
                return
            try:
                await _preempt_background_pages(exclude=chapter_idx)
                if gen != state.synth_generation:
                    return
                await _parse_page(state.book, chapter_idx)
            except asyncio.CancelledError:
                return
            except Exception as exc:
                if gen != state.synth_generation:
                    return
                logger.exception("PDF page parse failed")
                ui.notify(f"Failed to parse {ch.title}: {exc}", type="negative")
                if not state.continuous_scroll:
                    canvas_html.set_content(
                        f'<h1 class="reader-chapter-title">{html.escape(ch.title)}</h1>'
                        f'<p>Error: {html.escape(str(exc))}</p>'
                    )
                return
            if gen != state.synth_generation:
                return
            ch = state.book.chapters[chapter_idx]

        if not state.continuous_scroll:
            canvas_html.set_content(_render_chapter_html(ch))
            client.run_javascript("window.scrollTo({ top: 0, behavior: 'auto' });")
            # Proactively parse the next PDF page in Page mode so turning pages feels instant.
            if (
                state.book.source_format == "pdf"
                and not parse_paused
                and chapter_idx + 1 < len(state.book.chapters)
                and not state.book.chapters[chapter_idx + 1].is_parsed
            ):
                _schedule_batch(state.book, chapter_idx + 1)

        _sync_page_jump()

    def update_page_nav() -> None:
        if state.continuous_scroll:
            prev_page_zone.set_visibility(False)
            next_page_zone.set_visibility(False)
            return
        total = len(state.book.chapters)
        for zone, target_idx, key_hint in (
            (prev_page_zone, state.chapter_idx - 1, "["),
            (next_page_zone, state.chapter_idx + 1, "]"),
        ):
            zone.set_visibility(True)
            if 0 <= target_idx < total:
                zone.classes(remove="is-disabled")
                zone.props(f"title={json.dumps(f'{state.book.chapters[target_idx].title} ({key_hint})')}")
            else:
                zone.classes(add="is-disabled")

    last_queue_sig: tuple[str, str, bool] | None = None

    def _update_header_status(suffix: str = "") -> None:
        nonlocal last_queue_sig
        total = len(state.book.chapters)
        if not state.book.book_id or total == 0:
            last_queue_sig = None
            header_queue_html.set_content("")
            header_queue_bar.set_visibility(False)
            header_status_label.set_text("")
            header_status_label.set_visibility(False)
            header_queue_tooltip.set_text("")
            header_queue_tooltip.set_visibility(False)
            return
        if state.book.source_format == "pdf":
            parsed = sum(1 for c in state.book.chapters if c.is_parsed)
            active = [p + 1 for p in active_workers]
            queued_unparsed = [
                p for p in pending_pages if 0 <= p < total and not state.book.chapters[p].is_parsed
            ]
            queued_count = len(queued_unparsed)
            queued = [p + 1 for p in heapq.nsmallest(20, queued_unparsed, key=_queue_priority_key)]
            if active or queued_count:
                pct = (parsed / total * 100.0) if total else 0.0
                dot_cls = "queue-dot is-paused" if (parse_paused and not active) else "queue-dot"
                status_prefix = "Paused · " if (parse_paused and not active) else ""
                strip_html = (
                    f'<span class="{dot_cls}"></span>'
                    f'<span class="queue-count">{status_prefix}{parsed}/{total}</span>'
                    '<span class="queue-progress-track">'
                    f'<span class="queue-progress-fill" style="width:{pct:.1f}%"></span>'
                    "</span>"
                )
                tip_lines: list[str] = []
                if parse_paused and not active:
                    tip_lines.append("Background parsing paused")
                if active:
                    tip_lines.append("Processing now: " + ", ".join(f"Page {p}" for p in active))
                if queued:
                    tip_shown = " → ".join(f"Page {p}" for p in queued)
                    tip_extra = f" (+{queued_count - len(queued)} more)" if queued_count > len(queued) else ""
                    tip_lines.append(f"Up next: {tip_shown}{tip_extra}")
                tip_lines.append(f"Progress: {parsed}/{total} pages parsed")
                tip_text = "\n".join(tip_lines)

                sig = (strip_html, tip_text, parse_paused)
                if sig != last_queue_sig:
                    last_queue_sig = sig
                    header_queue_html.set_content(strip_html)
                    header_queue_tooltip.set_text(tip_text)
                    if parse_paused:
                        parse_pause_btn.props("icon=play_arrow")
                        parse_pause_btn.classes(add="is-paused")
                    else:
                        parse_pause_btn.props("icon=pause")
                        parse_pause_btn.classes(remove="is-paused")
                header_queue_bar.set_visibility(True)
                header_spinner.set_visibility(False)
                header_status_label.set_text("")
                header_status_label.set_visibility(False)
                header_queue_tooltip.set_visibility(True)
                return

            text = f"{parsed}/{total} parsed"
        else:
            text = f"{total} chapters"

        last_queue_sig = None

        header_queue_html.set_content("")
        header_queue_bar.set_visibility(False)
        header_queue_tooltip.set_text("")
        header_queue_tooltip.set_visibility(False)
        if suffix:
            text = f"{text} · {suffix}"
        header_status_label.set_text(text)
        header_status_label.set_visibility(True)

    async def _on_page_jump(_e=None) -> None:
        raw = str(page_jump_input.value or "").strip()
        if not raw or not state.book.chapters:
            return
        try:
            target = int(raw)
        except ValueError:
            return
        total = len(state.book.chapters)
        target = max(1, min(target, total))
        page_jump_input.set_value("")
        client.run_javascript("const el = document.querySelector('.page-jump-input input'); if (el) el.blur();")
        await render_chapter(target - 1)

    def _group_progress_caption(book: Book, p_start: int, p_end: int) -> tuple[str, bool]:
        total = max(1, p_end - p_start)
        parsed = sum(1 for c in book.chapters[p_start:p_end] if c.is_parsed)
        if parsed == 0:
            return f"p. {p_start + 1}", False
        if parsed >= total:
            return f"p. {p_start + 1} · ✓", True
        return f"p. {p_start + 1} · {parsed}/{total}", True

    def _refresh_toc_parsed_state(book: Book, page_idx: int) -> None:
        if book.source_format != "pdf":
            return
        for row in toc_rows_by_page.get(page_idx, ()):
            try:
                row.classes(remove="is-unparsed", add="is-parsed")
            except Exception:
                pass
        for p_start, p_end, exp in toc_group_expansions:
            if p_start <= page_idx < p_end:
                cap, any_parsed = _group_progress_caption(book, p_start, p_end)
                try:
                    exp.props(f'caption="{cap}"')
                    if any_parsed:
                        exp.classes(remove="is-unparsed", add="is-parsed")
                except Exception:
                    pass
                break

    def _clear_toc_state() -> None:
        nonlocal active_toc_el, active_toc_exp
        chapter_list_container.clear()
        toc_entries.clear()
        toc_rows_by_page.clear()
        toc_group_expansions.clear()
        active_toc_el = None
        active_toc_exp = None

    def refresh_chapter_list() -> None:
        _clear_toc_state()

        total_pages = len(state.book.chapters)
        is_pdf = state.book.source_format == "pdf"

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
                parsed_cls = "is-parsed" if state.book.chapters[page_idx].is_parsed else "is-unparsed"
            cls = f"toc-row {extra_cls} {parsed_cls}".strip()
            row = ui.element("div").classes(cls)
            row.on("click", lambda _e, i=page_idx: render_chapter(i))
            with row:
                ui.label(label).classes("toc-row-title")
                if show_page:
                    ui.label(str(page_idx + 1)).classes("toc-row-page")
            toc_entries.append((page_idx, row, parent_exp))
            if is_pdf:
                toc_rows_by_page.setdefault(page_idx, []).append(row)

        with chapter_list_container:
            if not is_pdf:
                for idx, ch in enumerate(state.book.chapters):
                    _add_toc_row(ch.title, idx)
            elif state.book.toc:
                groups: list[tuple[str, int, list[tuple[str, int]]]] = []
                for lvl, title, page_idx in state.book.toc:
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
                    is_current_group = g_page <= state.chapter_idx < p_end
                    cap, any_parsed = _group_progress_caption(state.book, g_page, p_end)
                    exp_cls = "w-full chapter-expansion " + ("is-parsed" if any_parsed else "is-unparsed")
                    with ui.expansion(
                        g_title,
                        caption=cap,
                        value=is_current_group,
                    ).props("dense switch-toggle-side").classes(exp_cls) as exp:
                        toc_group_expansions.append((g_page, p_end, exp))
                        with ui.column().classes("w-full gap-0.5 pl-2 pb-1"):
                            if children[0][1] > g_page:
                                _add_toc_row("Overview", g_page, show_page=True, extra_cls="toc-sub toc-overview", parent_exp=exp)
                            for c_title, c_page in children:
                                _add_toc_row(c_title, c_page, show_page=True, extra_cls="toc-sub", parent_exp=exp)
            else:
                # PDFs without an embedded outline: one clean row per section group.
                last_group: str | None = None
                for idx, ch in enumerate(state.book.chapters):
                    g_title = ch.group_title or f"Page {idx + 1}"
                    if g_title != last_group:
                        last_group = g_title
                        _add_toc_row(g_title, idx, show_page=True)

        _set_active_chapter_button(state.chapter_idx)
        _update_pdf_preview_availability()

    in_library = True

    def _sync_tts_bar_visibility() -> None:
        visible = not in_library
        collapsed = state.tts_bar_collapsed
        floating_bar.set_visibility(visible)
        tts_controls_row.set_visibility(not collapsed)
        tts_minimize_btn.set_visibility(not collapsed)
        tts_expand_btn.set_visibility(collapsed)
        if collapsed:
            floating_bar.classes(add="is-minimized")
        else:
            floating_bar.classes(remove="is-minimized")

    def set_tts_collapsed(collapsed: bool) -> None:
        state.tts_bar_collapsed = collapsed
        _save_settings(state)
        _sync_tts_bar_visibility()

    def _set_reader_chrome(visible: bool) -> None:
        for el in (menu_btn, view_mode_pill, bookmark_btn, reader_stage):
            el.set_visibility(visible)
        _sync_tts_bar_visibility()
        if not visible:
            pdf_preview_btn.set_visibility(False)
            reparse_page_btn.set_visibility(False)
            _set_pdf_preview_open(False)
        else:
            _update_pdf_preview_availability()
            _update_bookmark_btn()

    pdf_preview_open = False
    pdf_preview_shown: tuple[str, int] | None = None

    def _has_source_pdf() -> bool:
        return not in_library and state.book.source_format == "pdf" and has_pdf_source(state.book)

    def _update_pdf_preview_availability() -> None:
        avail = _has_source_pdf()
        pdf_preview_btn.set_visibility(avail)
        reparse_page_btn.set_visibility(avail)
        if not avail and pdf_preview_open:
            _set_pdf_preview_open(False)

    def _sync_pdf_preview(page_idx: int | None = None) -> None:
        nonlocal pdf_preview_shown
        if not pdf_preview_open or not _has_source_pdf():
            return
        idx = state.chapter_idx if page_idx is None else page_idx
        if not (0 <= idx < len(state.book.chapters)):
            return
        key = (state.book.book_id, idx)
        if pdf_preview_shown == key:
            return
        pdf_preview_shown = key
        pdf_preview_title.set_text(f"Original PDF · Page {idx + 1} / {len(state.book.chapters)}")
        src = f"/api/pdf-page/{html.escape(state.book.book_id)}/{idx}"
        pdf_preview_body.set_content(
            f'<img src="{src}" alt="Original PDF page {idx + 1}" class="pdf-preview-img" />'
        )
        # Pre-warm the next page in the server LRU cache so flipping pages shows the PDF instantly.
        if idx + 1 < len(state.book.chapters):
            asyncio.create_task(asyncio.to_thread(render_pdf_page_image, state.book.book_id, idx + 1, 150))

    def _set_pdf_preview_open(open_state: bool) -> None:
        nonlocal pdf_preview_open, pdf_preview_shown
        if open_state and not _has_source_pdf():
            open_state = False
        pdf_preview_open = open_state
        pdf_preview_card.set_visibility(open_state)
        if open_state:
            pdf_preview_btn.classes(add="is-active-toggle")
            client.run_javascript(f"window.minReader.setPdfPreviewWidth({state.pdf_preview_width_vw});")
            _sync_pdf_preview()
        else:
            pdf_preview_shown = None
            pdf_preview_btn.classes(remove="is-active-toggle")

    def toggle_pdf_preview(_e=None) -> None:
        _set_pdf_preview_open(not pdf_preview_open)

    def on_pdf_preview_resize(e) -> None:
        try:
            vw = int(round(float(e.args.get("width_vw", 32))))
        except (TypeError, ValueError):
            return
        state.pdf_preview_width_vw = max(22, min(62, vw))
        _save_settings(state)

    async def reparse_current_page() -> None:
        if in_library or state.book.source_format != "pdf":
            return
        idx = state.chapter_idx
        if not (0 <= idx < len(state.book.chapters)):
            return
        if idx in active_workers and not active_workers[idx].done():
            return
        if not has_pdf_source(state.book):
            ui.notify("Original PDF not found for re-parsing.", type="warning")
            return
        book = state.book
        book.chapters[idx].is_parsed = False
        await render_chapter(idx, preserve_scroll_dom=True)
        if state.book is book and 0 <= idx < len(book.chapters) and book.chapters[idx].is_parsed:
            ui.notify(f"Re-parsed {book.chapters[idx].title}", type="positive")

    def _hide_library() -> None:
        nonlocal in_library
        in_library = False
        library_view.set_visibility(False)
        _set_reader_chrome(True)
        client.run_javascript("window.minReader.syncHeaderMode(false);")

    def refresh_library_grid() -> None:
        books = list_cached_books()
        library_grid.clear()
        with library_grid:
            if not books:
                ui.label("No cached books yet — drop a PDF or EPUB above to start reading.").classes(
                    "subtle-meta py-8 col-span-full text-center"
                )
                return
            for meta in books:
                bid = str(meta["book_id"])
                title = str(meta.get("title") or "Untitled")
                fmt = str(meta.get("source_format") or "pdf").upper()
                total_ch = int(meta.get("total_chapters") or 0)
                parsed_ch = int(meta.get("parsed_chapters") or 0)
                authors = str(meta.get("authors") or "")
                cover_url = f"/api/cover/{bid}" if meta.get("local_cover") else str(meta.get("cover_url") or "")
                hc_pages = meta.get("hc_pages")
                hc_prog = meta.get("hc_progress_pages")
                hc_status = meta.get("hc_status_id")
                last_ch_idx = int(meta.get("last_chapter_idx") or 0)

                if fmt == "PDF":
                    count_label = f"{parsed_ch}/{total_ch} parsed" if parsed_ch < total_ch else f"{total_ch} pages"
                else:
                    count_label = f"{total_ch} chapters"

                status_pill = ""
                pct: float | None = None
                sub_prog = ""
                if hc_status == 3:
                    status_pill = "Finished"
                    pct = 100.0
                    sub_prog = f"{hc_pages} pages" if hc_pages else "Completed"
                elif hc_prog and hc_pages:
                    status_pill = "Reading"
                    pct = min(100.0, max(0.0, (float(hc_prog) / float(hc_pages)) * 100.0))
                    sub_prog = f"p.{hc_prog} / {hc_pages} · {round(pct)}%"
                elif hc_status == 2:
                    status_pill = "Reading"
                elif last_ch_idx > 0 and total_ch > 0:
                    status_pill = "Reading"
                    pct = min(100.0, max(0.0, ((last_ch_idx + 1) / total_ch) * 100.0))
                    unit_short = "p." if fmt == "PDF" else "ch."
                    sub_prog = f"{unit_short}{last_ch_idx + 1} / {total_ch} · {round(pct)}%"
                elif fmt == "PDF" and total_ch > 0 and parsed_ch < total_ch:
                    pct = min(100.0, max(0.0, (parsed_ch / total_ch) * 100.0))

                with ui.element("div").classes("library-card").on(
                    "click", lambda _ev, b_id=bid: open_cached_book(b_id)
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
                            del_btn = ui.button(icon="close").props("flat round dense size=xs").classes("library-delete-btn").tooltip("Remove from cache")
                            del_btn.on("click.stop", lambda _ev, b_id=bid, t=title: remove_cached_book(b_id, t))

                        ui.label(title).classes("library-card-title")
                        if authors:
                            ui.label(authors).classes("library-card-author")

                        with ui.element("div").classes("library-card-footer"):
                            meta_line = f"{count_label} · {sub_prog}" if sub_prog else count_label
                            ui.label(meta_line).classes("subtle-meta text-xs truncate")
                            if pct is not None:
                                with ui.element("div").classes("library-progress-track"):
                                    ui.element("div").classes("library-progress-fill").style(f"width: {pct:.1f}%;")

    def show_library() -> None:
        nonlocal in_library, book_generation, parse_paused, last_saved_pos, book_annotations
        book_generation += 1
        parse_paused = False
        _maybe_schedule_hc_sync()
        _cancel_all_work()
        if state.book.book_id:
            save_reading_position(state.book.book_id, state.chapter_idx, state.sentence_idx)
        flush_pending_saves()
        on_close_lookup()
        drawer.hide()
        in_library = True
        last_saved_pos = None
        book_annotations = {"bookmarks": [], "highlights": []}
        client.run_javascript("window.minReader.clearScrollObserver(); window.minReader.setProgress(0); window.minReader.syncHeaderMode(true);")
        state.book = Book(book_id="", title="", source_format="epub")
        state.hardcover_book = None
        media_store.clear()
        canvas_html.set_content("")
        search_input.set_value("")
        _clear_toc_state()
        _refresh_notes_panel()
        _set_reader_chrome(False)
        hc_btn.set_visibility(False)
        _update_header_status()
        book_title_label.set_text("Library")
        library_view.set_visibility(True)
        refresh_library_grid()

    def remove_cached_book(book_id: str, title: str) -> None:
        delete_cached_book(book_id)
        ui.notify(f"Removed “{title}” from cache", type="info")
        refresh_library_grid()

    async def _open_book(book: Book, from_cache: bool, expected_gen: int) -> None:
        nonlocal parse_paused, book_annotations, last_saved_pos, opened_chapter_idx
        parse_paused = False
        _cancel_hc_sync_debounce()
        media_store.clear()
        media_store.update(book.media)
        state.book = book
        state.hardcover_book = load_hardcover_link(book.book_id)
        if (
            state.hardcover_token.strip()
            and state.hardcover_auto_sync
            and state.hardcover_book is not None
            and state.hardcover_book.progress_pages
        ):
            resume_ch = map_hc_page_to_chapter_idx(
                state.hardcover_book.progress_pages,
                state.hardcover_book.pages,
                len(book.chapters),
            )
        else:
            resume_ch, _resume_sent = load_reading_position(book.book_id)
        resume_ch = min(resume_ch, max(0, len(book.chapters) - 1))
        state.chapter_idx = resume_ch
        opened_chapter_idx = resume_ch
        last_saved_pos = (book.book_id, resume_ch)
        book_annotations = load_annotations(book.book_id)
        _hide_library()
        book_title_label.set_text(book.title)
        library_uploader.reset()
        search_input.set_value("")
        set_sidebar_tab("contents")
        refresh_chapter_list()
        _refresh_notes_panel()
        drawer.show()
        _update_hc_visibility()
        if state.hardcover_token.strip() and book.book_id:
            if state.hardcover_book:
                asyncio.create_task(_refresh_hc_state_bg(book.book_id))
            elif state.hardcover_auto_sync:
                asyncio.create_task(_auto_link_hc_bg(book.book_id, book.title))

        await render_book_view(resume_ch)
        if expected_gen != book_generation:
            return
        _push_highlights_to_client()
        _update_header_status("cached" if from_cache else "")

    async def open_cached_book(book_id: str) -> None:
        nonlocal book_generation
        book_generation += 1
        my_gen = book_generation
        _cancel_all_work()
        book = await asyncio.to_thread(
            lambda: load_cached_book(book_id, state.target_language)
            or load_cached_book(book_id, DEFAULT_LANGUAGE)
        )
        if my_gen != book_generation:
            return
        if book is None or not book.chapters:
            ui.notify("Could not load cached book.", type="warning")
            refresh_library_grid()
            return
        await _open_book(book, from_cache=True, expected_gen=my_gen)

    async def handle_upload(e) -> None:
        nonlocal book_generation
        book_generation += 1
        my_gen = book_generation
        _cancel_all_work()

        try:
            # NiceGUI 3/4 upload event compatibility
            if hasattr(e, "file"):
                filename = e.file.name
                data = await e.file.read()
            else:
                filename = e.name
                data = e.content.read()

            book, from_cache = await asyncio.to_thread(
                parse_book_bytes,
                data,
                filename,
                state.target_language,
            )
            if my_gen != book_generation:
                return
            if not book.chapters:
                ui.notify("No readable text found in this document.", type="warning")
                return
            await _open_book(book, from_cache=from_cache, expected_gen=my_gen)
        except asyncio.CancelledError:
            return
        except Exception as exc:
            if my_gen != book_generation:
                return
            logger.exception("Upload parse failed")
            ui.notify(f"Could not open file: {exc}", type="negative")

    async def on_language_change(e) -> None:
        state.target_language = e.value
        _save_settings(state)
        if not in_library and state.book.source_format == "pdf":
            _cancel_all_work()
            cached = await asyncio.to_thread(
                load_cached_book, state.book.book_id, state.target_language
            )
            if cached is not None:
                media_store.update(cached.media)
                state.book = cached
            elif not has_pdf_source(state.book):
                ui.notify("Drop the original PDF to translate into another language.", type="info")
                return
            else:
                for ch in state.book.chapters:
                    ch.is_parsed = False
            refresh_chapter_list()
            await render_book_view(state.chapter_idx)

    async def on_voice_change(e) -> None:
        state.voice = e.value
        _save_settings(state)
        state.loaded_synth = None
        if state.is_playing:
            await load_and_play_sentence(state.sentence_idx, target_word_id=state.word_id, auto_play=True)

    async def on_speed_change(e) -> None:
        state.speed = float(e.value)
        _save_settings(state)
        client.run_javascript(f"window.minReader.setPlaybackRate({state.speed:.2f});")

    def set_theme(theme: str) -> None:
        state.theme = theme
        _save_settings(state)
        if theme not in LIGHT_THEMES:
            dark_mode.enable()
        else:
            dark_mode.disable()
        for name, dot_btn in theme_dots.items():
            if name == theme:
                dot_btn.classes(add="active-theme")
            else:
                dot_btn.classes(remove="active-theme")
        client.run_javascript(f"window.minReader.applyTheme({json.dumps(theme)});")

    def _font_css(font_name: str) -> str:
        if font_name in FONT_PRESETS:
            return FONT_PRESETS[font_name]
        safe = font_name.replace('"', '\\"')
        return f'"{safe}", Georgia, serif'

    def _apply_typography() -> None:
        client.run_javascript(
            f"window.minReader.applyTypography("
            f"{json.dumps(_font_css(state.font_name))}, "
            f"{state.font_size}, "
            f"{json.dumps(state.max_width)}, "
            f"{state.line_height:.2f}, "
            f"{json.dumps(state.text_align)}, "
            f"{json.dumps(state.para_style)}, "
            f"{'true' if state.two_column else 'false'});"
        )

    def on_font_change(e) -> None:
        if not e.value:
            return
        state.font_name = str(e.value)
        _save_settings(state)
        _apply_typography()

    async def load_local_fonts(silent_only: bool = False) -> None:
        flag = "true" if silent_only else "false"
        res = await client.run_javascript(f"window.minReader.loadLocalFonts({flag});", timeout=15.0)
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
        if state.font_name not in merged:
            merged.append(state.font_name)
        font_select.set_options(merged, value=state.font_name)
        if not silent_only:
            ui.notify(f"Loaded {len(families)} local system fonts", type="positive")

    def adjust_font_size(delta: int) -> None:
        state.font_size = max(14, min(30, state.font_size + delta))
        font_size_label.set_text(f"{state.font_size}px")
        _save_settings(state)
        _apply_typography()

    async def _jump_to_search_hit(ch_idx: int, word_id: int) -> None:
        if not (0 <= ch_idx < len(state.book.chapters)):
            return
        ch = state.book.chapters[ch_idx]
        sent_id = ch.find_sentence_for_word(word_id)
        target_wid = word_id if sent_id is not None else 0
        target_sent = sent_id if sent_id is not None else 0

        if not state.continuous_scroll:
            await render_chapter(ch_idx)
        else:
            state.chapter_idx = ch_idx
            _stop_playback()
            _set_active_chapter_button(ch_idx)

        state.sentence_idx = target_sent
        state.word_id = target_wid
        _sync_page_jump()
        client.run_javascript(f"window.minReader.jumpToWord({ch_idx}, {target_wid});")

    def _highlight_snippet(text: str, query: str) -> str:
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

    def on_search_change(e) -> None:
        query = (e.value or "").strip()
        if not query:
            search_results_container.clear()
            search_results_container.set_visibility(False)
            chapter_list_container.set_visibility(True)
            return
        if len(query) < 2:
            chapter_list_container.set_visibility(False)
            search_results_container.set_visibility(True)
            search_results_container.clear()
            with search_results_container:
                ui.label("Type at least 2 characters…").classes("subtle-meta px-2 py-2")
            return

        q_lower = query.lower()
        hits: list[tuple[int, int, str, str]] = []
        total_hits = 0
        max_shown = 50
        for ch_idx, ch in enumerate(state.book.chapters):
            if not ch.is_parsed or not ch.sentences:
                continue
            label: str | None = None
            for sent in ch.sentences:
                if q_lower in sent.text.lower():
                    total_hits += 1
                    if len(hits) < max_shown:
                        if label is None:
                            label = f"{ch.group_title} · {ch.title}" if ch.group_title else ch.title
                        first_wid = sent.w0
                        for i, tok in enumerate(sent.text.split()):
                            if q_lower in tok.lower():
                                first_wid = sent.w0 + i
                                break
                        hits.append((ch_idx, first_wid, label, sent.text))

        chapter_list_container.set_visibility(False)
        search_results_container.set_visibility(True)
        search_results_container.clear()
        with search_results_container:
            if not hits:
                ui.label("No matches in parsed pages.").classes("subtle-meta px-2 py-2")
                return
            summary = f"{total_hits} match{'es' if total_hits != 1 else ''}"
            if total_hits > max_shown:
                summary += f" (showing first {max_shown})"
            ui.label(summary).classes("subtle-meta px-2 pb-1")
            for ch_idx, wid, label, sent_text in hits:
                snippet = _highlight_snippet(sent_text, query)
                with ui.element("div").classes("search-result-item").on(
                    "click", lambda _ev, c=ch_idx, w=wid: _jump_to_search_hit(c, w)
                ):
                    ui.label(label).classes("search-result-meta")
                    ui.html(f'<div class="search-result-snippet">{snippet}</div>', sanitize=False)

    def on_open_search(_e) -> None:
        if in_library:
            return
        set_sidebar_tab("contents")
        drawer.show()
        client.run_javascript("window.minReader.focusSearchInput();")

    def on_open_page_jump(_e=None) -> None:
        if in_library or len(state.book.chapters) <= 1:
            return
        client.run_javascript("window.minReader.focusPageJumpInput();")

    book_annotations: dict = {"bookmarks": [], "highlights": []}
    sidebar_tab = "contents"
    _HL_COLORS = ("amber", "green", "blue", "pink")

    def _current_location_label(ch_idx: int) -> str:
        if 0 <= ch_idx < len(state.book.chapters):
            return _chapter_divider_label(state.book.chapters[ch_idx])
        return f"Page {ch_idx + 1}"

    def _is_bookmarked(ch_idx: int) -> bool:
        return any(int(b.get("chapter_idx", -1)) == ch_idx for b in book_annotations["bookmarks"])

    def _update_bookmark_btn() -> None:
        if in_library or not state.book.book_id:
            return
        active = _is_bookmarked(state.chapter_idx)
        try:
            bookmark_btn.props(f'icon={"bookmark" if active else "bookmark_add"}')
            if active:
                bookmark_btn.classes(add="is-active-toggle")
            else:
                bookmark_btn.classes(remove="is-active-toggle")
        except Exception:
            pass

    def _push_highlights_to_client() -> None:
        try:
            client.run_javascript(f"window.minReader.applyHighlights({json.dumps(book_annotations['highlights'])});")
        except Exception:
            pass

    def set_sidebar_tab(tab: str) -> None:
        nonlocal sidebar_tab
        sidebar_tab = tab
        is_contents = tab == "contents"
        contents_tab_btn.classes(add="active-mode" if is_contents else "", remove="" if is_contents else "active-mode")
        notes_tab_btn.classes(add="" if is_contents else "active-mode", remove="active-mode" if is_contents else "")
        search_input.set_visibility(is_contents)
        notes_panel_container.set_visibility(not is_contents)
        if is_contents:
            has_q = bool((search_input.value or "").strip())
            search_results_container.set_visibility(has_q)
            chapter_list_container.set_visibility(not has_q)
        else:
            search_results_container.set_visibility(False)
            chapter_list_container.set_visibility(False)

    def _save_and_refresh_notes() -> None:
        if state.book.book_id:
            save_annotations(state.book.book_id, book_annotations)
        _update_bookmark_btn()
        _push_highlights_to_client()
        _refresh_notes_panel()

    def toggle_bookmark(_e=None) -> None:
        if in_library or not state.book.book_id or not state.book.chapters:
            return
        idx = state.chapter_idx
        bms = book_annotations["bookmarks"]
        existing = [b for b in bms if int(b.get("chapter_idx", -1)) == idx]
        if existing:
            book_annotations["bookmarks"] = [b for b in bms if int(b.get("chapter_idx", -1)) != idx]
            ui.notify("Bookmark removed", type="info", timeout=1400)
        else:
            bms.append({"chapter_idx": idx, "label": _current_location_label(idx), "created_at": time.time()})
            ui.notify(f"Bookmarked {_current_location_label(idx)}", type="positive", timeout=1600)
        _save_and_refresh_notes()

    def on_add_highlight(e) -> None:
        if in_library or not state.book.book_id:
            return
        text = str(e.args.get("text") or "").strip()
        if not text:
            return
        ch_idx = e.args.get("chapter_idx")
        ch_idx = int(ch_idx) if isinstance(ch_idx, int) else state.chapter_idx
        start_wid = e.args.get("start_wid")
        end_wid = e.args.get("end_wid")
        hl = {
            "id": uuid.uuid4().hex[:10],
            "chapter_idx": ch_idx,
            "start_wid": int(start_wid) if isinstance(start_wid, int) else None,
            "end_wid": int(end_wid) if isinstance(end_wid, int) else None,
            "label": _current_location_label(ch_idx),
            "text": text[:2000],
            "color": str(e.args.get("color") or "amber"),
            "created_at": time.time(),
        }
        book_annotations["highlights"].append(hl)
        _save_and_refresh_notes()
        ui.notify("Highlight saved", type="positive", timeout=1400)

    def _delete_bookmark(ch_idx: int) -> None:
        book_annotations["bookmarks"] = [
            b for b in book_annotations["bookmarks"] if int(b.get("chapter_idx", -1)) != ch_idx
        ]
        _save_and_refresh_notes()

    def _delete_highlight(hl_id: str) -> None:
        book_annotations["highlights"] = [h for h in book_annotations["highlights"] if h.get("id") != hl_id]
        _save_and_refresh_notes()

    def _cycle_highlight_color(hl_id: str) -> None:
        for h in book_annotations["highlights"]:
            if h.get("id") == hl_id:
                cur = str(h.get("color") or "amber")
                idx = _HL_COLORS.index(cur) if cur in _HL_COLORS else 0
                h["color"] = _HL_COLORS[(idx + 1) % len(_HL_COLORS)]
                break
        _save_and_refresh_notes()

    def _export_notes_md() -> None:
        if not state.book.book_id:
            return
        md = export_annotations_markdown(state.book.title, book_annotations)
        slug = "".join(c if c.isalnum() or c in "-_ " else "" for c in state.book.title).strip().replace(" ", "_")
        fname = f"{slug or 'notes'}_notes.md"
        client.run_javascript(f"window.minReader.downloadTextFile({json.dumps(fname)}, {json.dumps(md)});")
        ui.notify(f"Exported {fname}", type="positive", timeout=1800)

    def _refresh_notes_panel() -> None:
        bms = sorted(book_annotations["bookmarks"], key=lambda b: int(b.get("chapter_idx", 0)))
        hls = sorted(
            book_annotations["highlights"],
            key=lambda h: (int(h.get("chapter_idx", 0)), int(h.get("start_wid") or 0)),
        )
        total_notes = len(bms) + len(hls)
        notes_tab_btn.set_text(f"Notes ({total_notes})" if total_notes else "Notes")
        notes_list_container.clear()
        with notes_list_container:
            if not bms and not hls:
                ui.label("No bookmarks or highlights yet. Press B to bookmark a page or select text → Highlight.").classes(
                    "subtle-meta text-xs w-full leading-relaxed py-4 px-1"
                )
                return
            if bms:
                ui.label("Bookmarks").classes("aa-section-label mt-1")
                for bm in bms:
                    ch_i = int(bm.get("chapter_idx", 0))
                    lbl = str(bm.get("label") or _current_location_label(ch_i))
                    with ui.element("div").classes("note-card").on("click", lambda _e, c=ch_i: render_chapter(c)):
                        with ui.row().classes("w-full items-center justify-between no-wrap gap-1"):
                            ui.label(lbl).classes("text-xs font-medium truncate flex-1")
                            del_b = ui.button(icon="close").props("flat round dense size=xs").classes("opacity-60")
                            del_b.on("click.stop", lambda _e, c=ch_i: _delete_bookmark(c))
            if hls:
                ui.label("Highlights").classes("aa-section-label mt-2")
                for hl in hls:
                    hid = str(hl.get("id") or "")
                    ch_i = int(hl.get("chapter_idx", 0))
                    wid = hl.get("start_wid")
                    col = str(hl.get("color") or "amber")
                    lbl = str(hl.get("label") or _current_location_label(ch_i))
                    card_cls = f"note-card hl-{col}" if col != "amber" else "note-card"
                    jump_fn = (
                        (lambda _e, c=ch_i, w=int(wid): _jump_to_search_hit(c, w))
                        if isinstance(wid, int)
                        else (lambda _e, c=ch_i: render_chapter(c))
                    )
                    with ui.element("div").classes(card_cls).on("click", jump_fn):
                        with ui.row().classes("w-full items-center justify-between no-wrap gap-1 mb-0.5"):
                            ui.label(lbl).classes("search-result-meta m-0 truncate flex-1")
                            with ui.row().classes("items-center gap-0.5 no-wrap"):
                                col_b = ui.button(icon="palette").props("flat round dense size=xs").classes("opacity-60").tooltip("Cycle color")
                                col_b.on("click.stop", lambda _e, h_id=hid: _cycle_highlight_color(h_id))
                                del_h = ui.button(icon="close").props("flat round dense size=xs").classes("opacity-60")
                                del_h.on("click.stop", lambda _e, h_id=hid: _delete_highlight(h_id))
                        ui.label(str(hl.get("text") or "")).classes("note-card-quote")

    lookup_generation = 0
    lookup_history: list[dict[str, str]] = []
    lookup_html_parts: list[str] = []

    def on_close_lookup(_e=None) -> None:
        nonlocal lookup_generation
        lookup_generation += 1
        lookup_card.set_visibility(False)

    def on_escape_key(_e=None) -> None:
        if shortcuts_dialog.value:
            shortcuts_dialog.close()
        elif lookup_card.visible:
            on_close_lookup()
        elif pdf_preview_open:
            _set_pdf_preview_open(False)

    def toggle_shortcuts(_e=None) -> None:
        if shortcuts_dialog.value:
            shortcuts_dialog.close()
        else:
            shortcuts_dialog.open()

    def _copy_lookup() -> None:
        client.run_javascript("window.minReader.copyLookupBody();")
        ui.notify("Copied explanation", type="positive", timeout=1500)

    async def _run_lookup_call(my_gen: int, coro, *, append: bool) -> None:
        nonlocal lookup_inflight, lookup_history, lookup_html_parts
        lookup_loading_row.set_visibility(True)
        lookup_inflight += 1
        try:
            await _preempt_background_pages()
            answer_html, _raw_md, history = await coro
        except Exception as exc:
            if my_gen != lookup_generation:
                return
            err_html = f"<p><em>{html.escape(str(exc))}</em></p>"
            if append:
                lookup_html_parts.append(err_html)
                lookup_body_html.set_content("".join(lookup_html_parts))
            else:
                lookup_body_html.set_content(err_html)
            lookup_loading_row.set_visibility(False)
            return
        finally:
            lookup_inflight = max(0, lookup_inflight - 1)
            if lookup_inflight == 0:
                _pump_queue(state.book)
        if my_gen != lookup_generation:
            return
        lookup_history = history
        if append:
            lookup_html_parts.append(answer_html)
            lookup_body_html.set_content("".join(lookup_html_parts))
        else:
            lookup_html_parts = [answer_html]
            lookup_body_html.set_content(answer_html)
        lookup_loading_row.set_visibility(False)

    async def on_lookup_request(e) -> None:
        nonlocal lookup_generation, lookup_history, lookup_html_parts
        sel = str(e.args.get("text") or "").strip()
        ctx = str(e.args.get("context") or "").strip()
        if not sel:
            return
        lookup_generation += 1
        my_gen = lookup_generation
        lookup_history = []
        lookup_html_parts = []
        label = sel if len(sel) <= 90 else sel[:87] + "…"
        lookup_title.set_text(f"“{label}”")
        lookup_body_html.set_content("")
        lookup_followup_input.set_value("")
        lookup_card.set_visibility(True)
        await _run_lookup_call(
            my_gen,
            explain_selection_async(
                sel,
                context=ctx,
                llm_url=state.llm_url,
                target_language=state.target_language,
                llm_model=state.llm_model,
                llm_api_key=state.llm_api_key,
            ),
            append=False,
        )

    async def on_lookup_followup(_e=None) -> None:
        q = str(lookup_followup_input.value or "").strip()
        if not q or not lookup_card.visible:
            return
        lookup_followup_input.set_value("")
        ch = state.current_chapter
        page_ctx = " ".join(s.text for s in ch.sentences[:25]) if ch and ch.sentences else ""
        lookup_html_parts.append(f'<div class="lookup-followup-q">{html.escape(q)}</div>')
        lookup_body_html.set_content("".join(lookup_html_parts))
        await _run_lookup_call(
            lookup_generation,
            ask_lookup_followup_async(
                lookup_history,
                q,
                page_context=page_ctx,
                llm_url=state.llm_url,
                llm_model=state.llm_model,
                llm_api_key=state.llm_api_key,
            ),
            append=True,
        )

    # --- Hardcover.app Integration ---
    def _update_hc_visibility() -> None:
        show = bool(state.hardcover_token.strip()) and bool(state.book.book_id) and not in_library
        try:
            hc_btn.set_visibility(show)
            if show:
                hc_btn.props(f'icon={"cloud_done" if state.hardcover_book else "cloud_queue"}')
        except Exception:
            pass

    async def _maybe_auto_jump_hc(expected_book_id: str, hc_book: HardcoverBook) -> None:
        nonlocal opened_chapter_idx, last_saved_pos
        if (
            not state.hardcover_auto_sync
            or state.book.book_id != expected_book_id
            or state.chapter_idx != opened_chapter_idx
            or state.is_playing
            or not hc_book.progress_pages
        ):
            return
        target_idx = map_hc_page_to_chapter_idx(
            hc_book.progress_pages, hc_book.pages, len(state.book.chapters)
        )
        if target_idx != state.chapter_idx:
            opened_chapter_idx = target_idx
            last_saved_pos = (expected_book_id, target_idx)
            save_reading_position(expected_book_id, target_idx, 0)
            await render_chapter(target_idx)
            unit = "Page" if state.book.source_format == "pdf" else "Chapter"
            ui.notify(f"Synced from Hardcover: {unit} {target_idx + 1}", type="info")

    async def _auto_link_hc_bg(expected_book_id: str, title: str) -> None:
        if not state.hardcover_token.strip() or not title.strip():
            return
        try:
            matches = await search_books_async(state.hardcover_token, title, limit=5)
            if not matches or state.book.book_id != expected_book_id or state.hardcover_book is not None:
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
                best = await fetch_user_book_state_async(state.hardcover_token, best)
            except Exception:
                pass
            if state.book.book_id != expected_book_id:
                return
            state.hardcover_book = best
            save_hardcover_link(expected_book_id, best)
            _update_hc_visibility()
            if best.progress_pages and best.progress_pages > 1:
                await _maybe_auto_jump_hc(expected_book_id, best)
            else:
                ui.notify(f"Hardcover: linked “{best.title}”", type="info")
        except Exception as exc:
            logger.debug("Hardcover auto-link skipped: %s", exc)

    async def _refresh_hc_state_bg(expected_book_id: str) -> None:
        if not state.hardcover_token.strip() or not state.hardcover_book:
            return
        try:
            updated = await fetch_user_book_state_async(state.hardcover_token, state.hardcover_book)
            if state.book.book_id == expected_book_id:
                state.hardcover_book = updated
                save_hardcover_link(expected_book_id, updated)
                await _maybe_auto_jump_hc(expected_book_id, updated)
        except Exception as exc:
            logger.debug("Hardcover background state refresh skipped: %s", exc)

    async def _auto_sync_hc(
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
            updated, hc_page, pct = await sync_progress_async(
                token,
                hc_book,
                chapter_idx,
                total_chapters,
            )
            save_hardcover_link(book_sha, updated)
            if state.book.book_id == book_sha:
                state.hardcover_book = updated
            logger.info("Auto-synced Hardcover: p.%d (%d%%)", hc_page, pct)
        except Exception as exc:
            logger.warning("Hardcover auto-sync failed: %s", exc)

    async def _sync_hc_now(mark_finished: bool = False) -> None:
        if not state.hardcover_token.strip() or not state.hardcover_book:
            return
        try:
            updated, hc_page, pct = await sync_progress_async(
                state.hardcover_token,
                state.hardcover_book,
                state.chapter_idx,
                len(state.book.chapters),
                mark_finished=mark_finished,
                force_refresh=True,
            )
            state.hardcover_book = updated
            save_hardcover_link(state.book.book_id, updated)
            total_str = f"/{updated.pages}" if updated.pages else ""
            verb = "Marked finished" if mark_finished else f"Synced p.{hc_page}{total_str} ({pct}%)"
            ui.notify(f"Hardcover: {verb}", type="positive")
            _refresh_hc_menu()
        except Exception as exc:
            ui.notify(f"Hardcover sync failed: {exc}", type="negative")

    async def _link_hc_book(hc_book: HardcoverBook) -> None:
        try:
            hc_book = await fetch_user_book_state_async(state.hardcover_token, hc_book)
        except Exception:
            pass
        state.hardcover_book = hc_book
        save_hardcover_link(state.book.book_id, hc_book)
        _update_hc_visibility()
        ui.notify(f"Linked to “{hc_book.title}” on Hardcover", type="positive")
        _refresh_hc_menu()

    def _unlink_hc_book() -> None:
        delete_hardcover_link(state.book.book_id)
        state.hardcover_book = None
        _update_hc_visibility()
        _refresh_hc_menu()

    async def _jump_to_hc_progress() -> None:
        hc_book = state.hardcover_book
        if not hc_book or not hc_book.progress_pages:
            return
        target_idx = map_hc_page_to_chapter_idx(
            hc_book.progress_pages, hc_book.pages, len(state.book.chapters)
        )
        await render_chapter(target_idx)

    def _refresh_hc_menu() -> None:
        hc_menu_container.clear()
        with hc_menu_container:
            ui.label("Hardcover.app").classes("aa-section-label m-0")
            hc_book = state.hardcover_book
            if hc_book is not None:
                ui.link(hc_book.title, hc_book.url, new_tab=True).classes(
                    "text-sm font-semibold no-underline hover:underline"
                ).style("color: var(--accent);")
                meta_parts: list[str] = []
                if hc_book.authors:
                    meta_parts.append(hc_book.authors)
                if hc_book.pages:
                    meta_parts.append(f"{hc_book.pages} pages")
                if meta_parts:
                    ui.label(" · ".join(meta_parts)).classes("subtle-meta")
                is_finished = hc_book.status_id == 3
                if is_finished:
                    ui.label("Status: Finished on Hardcover").classes("subtle-meta")
                elif hc_book.progress_pages:
                    total_s = f" / {hc_book.pages}" if hc_book.pages else ""
                    ui.label(f"Saved on Hardcover: p.{hc_book.progress_pages}{total_s}").classes("subtle-meta")

                with ui.row().classes("w-full gap-1.5 pt-1"):
                    ui.button(
                        "Sync Now", icon="sync", on_click=lambda: _sync_hc_now(False)
                    ).props("unelevated dense no-caps size=sm color=primary").classes("flex-1 text-xs")
                    if is_finished:
                        ui.button(
                            "Resume", icon="undo", on_click=lambda: _sync_hc_now(False)
                        ).props("flat dense no-caps size=sm").classes("control-pill px-2.5 text-xs")
                    else:
                        ui.button(
                            "Finished", icon="check", on_click=lambda: _sync_hc_now(True)
                        ).props("flat dense no-caps size=sm").classes("control-pill px-2.5 text-xs")

                if hc_book.progress_pages:
                    ui.button(
                        f"Jump to Hardcover (p.{hc_book.progress_pages})",
                        icon="shortcut",
                        on_click=_jump_to_hc_progress,
                    ).props("flat dense no-caps size=sm").classes("w-full control-pill text-xs")

                ui.button("Unlink book", on_click=_unlink_hc_book).props(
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
                        matches = await search_books_async(state.hardcover_token, q, limit=6)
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
                            sub = m.authors or ""
                            if m.pages:
                                sub = f"{sub} · {m.pages}p" if sub else f"{m.pages}p"
                            with ui.element("div").classes("search-result-item").on(
                                "click", lambda _ev, b=m: _link_hc_book(b)
                            ):
                                ui.label(m.title).classes("text-xs font-semibold leading-tight")
                                if sub:
                                    ui.label(sub).classes("subtle-meta")

                with ui.row().classes("w-full items-center gap-1 no-wrap"):
                    hc_search_inp = (
                        ui.input(value=state.book.title, placeholder="Search title on Hardcover…")
                        .props("dense outlined")
                        .classes("flex-1 text-xs")
                    )
                    hc_search_inp.on("keydown.enter", _do_hc_search)
                    ui.button(icon="search", on_click=_do_hc_search).props("flat round dense size=sm")
                hc_results.move(hc_menu_container)

    async def set_scroll_mode(continuous: bool) -> None:
        if state.continuous_scroll == continuous:
            return
        state.continuous_scroll = continuous
        _save_settings(state)
        if continuous:
            scroll_mode_btn.classes(add="active-mode")
            page_mode_btn.classes(remove="active-mode")
        else:
            page_mode_btn.classes(add="active-mode")
            scroll_mode_btn.classes(remove="active-mode")
        if not in_library:
            await render_book_view(state.chapter_idx)

    # --- Client -> Server Events ---
    async def on_word_click(e) -> None:
        word_id = e.args.get("word_id")
        ch_idx = e.args.get("chapter_idx")
        if isinstance(word_id, int):
            await seek_to_word(
                word_id,
                chapter_idx=ch_idx if isinstance(ch_idx, int) else None,
                auto_play=True,
            )

    async def on_audio_ended(_e) -> None:
        if not state.is_playing:
            return
        ch = state.current_chapter
        if not ch:
            return
        next_sent = state.sentence_idx + 1
        if next_sent < len(ch.sentences):
            await load_and_play_sentence(next_sent, auto_play=True)
        elif await _advance_to_next_spoken_chapter(seamless=True):
            _maybe_schedule_hc_sync()
        else:
            state.is_playing = False
            update_play_button()

    async def on_chapter_visible(e) -> None:
        if in_library:
            return
        ch_idx = e.args.get("chapter_idx")
        if not isinstance(ch_idx, int) or state.book.source_format != "pdf":
            return
        if not (0 <= ch_idx < len(state.book.chapters)):
            return
        # Never leave an unparsed gap between the current page and the visible placeholder (scrolling up or down).
        if ch_idx < state.chapter_idx:
            end_idx = ch_idx
            while end_idx < state.chapter_idx - 1 and not state.book.chapters[end_idx + 1].is_parsed:
                end_idx += 1
            start_idx = max(0, end_idx - LLM_PARALLEL + 1)
        else:
            start_idx = ch_idx
            while start_idx > state.chapter_idx + 1 and not state.book.chapters[start_idx - 1].is_parsed:
                start_idx -= 1
        _schedule_batch(state.book, start_idx)

    async def on_chapter_active(e) -> None:
        if in_library or state.is_playing or not state.continuous_scroll:
            return
        ch_idx = e.args.get("chapter_idx")
        if isinstance(ch_idx, int) and 0 <= ch_idx < len(state.book.chapters) and ch_idx != state.chapter_idx:
            state.chapter_idx = ch_idx
            state.sentence_idx = 0
            state.word_id = 0
            _sync_page_jump()
            _set_active_chapter_button(ch_idx)
            if pending_pages:
                _update_header_status()

    async def on_reader_key(e) -> None:
        if in_library:
            return
        action = e.args.get("action")
        if action == "prev-page" and state.chapter_idx > 0:
            await render_chapter(state.chapter_idx - 1)
            return
        if action == "next-page" and state.chapter_idx + 1 < len(state.book.chapters):
            await render_chapter(state.chapter_idx + 1)
            return

        if action == "toggle":
            await toggle_play()
            return

        ch = state.current_chapter
        if not ch or not ch.sentences:
            return

        if action in ("next-word", "prev-word"):
            base_wid = state.word_id
            if state.is_playing:
                pos = await client.run_javascript("window.minReader.getActivePosition();")
                if isinstance(pos, dict) and isinstance(pos.get("word_id"), int):
                    base_wid = pos["word_id"]
            delta = 1 if action == "next-word" else -1
            target_wid = max(0, min(ch.word_count - 1, base_wid + delta))
            await seek_to_word(target_wid, auto_play=state.is_playing)
        elif action == "next-sentence":
            target_sent = min(len(ch.sentences) - 1, state.sentence_idx + 1)
            await load_and_play_sentence(target_sent, auto_play=state.is_playing)
        elif action == "prev-sentence":
            target_sent = max(0, state.sentence_idx - 1)
            await load_and_play_sentence(target_sent, auto_play=state.is_playing)

    def on_sidebar_resize(e) -> None:
        try:
            w = int(round(float(e.args.get("width", 320))))
        except (TypeError, ValueError):
            return
        w = max(200, min(900, w))
        state.sidebar_width = w
        drawer.props(f"width={w}")
        _save_settings(state)

    async def on_jump_page(e) -> None:
        if in_library:
            return
        ch_idx = e.args.get("chapter_idx")
        if isinstance(ch_idx, int) and 0 <= ch_idx < len(state.book.chapters):
            await render_chapter(ch_idx)

    ui.on("word-click", on_word_click)
    ui.on("jump-page", on_jump_page)
    ui.on("audio-ended", on_audio_ended)
    ui.on("reader-key", on_reader_key)
    ui.on("chapter-visible", on_chapter_visible)
    ui.on("chapter-active", on_chapter_active)
    ui.on("open-search", on_open_search)
    ui.on("open-page-jump", on_open_page_jump)
    ui.on("lookup-request", on_lookup_request)
    ui.on("close-lookup", on_escape_key)
    ui.on("toggle-pdf-preview", toggle_pdf_preview)
    ui.on("sidebar-resize", on_sidebar_resize)
    ui.on("pdf-preview-resize", on_pdf_preview_resize)
    ui.on("add-highlight", on_add_highlight)
    ui.on("toggle-bookmark", toggle_bookmark)
    ui.on("toggle-shortcuts", toggle_shortcuts)

    def _on_client_disconnect() -> None:
        _maybe_schedule_hc_sync()
        _cancel_parse_tasks()
        if state.book.book_id:
            save_reading_position(state.book.book_id, state.chapter_idx, state.sentence_idx)
        flush_pending_saves()

    client.on_disconnect(_on_client_disconnect)

    # --- Layout: Header, Collapsible Sidebar, Reading Canvas, Floating Controls ---
    with ui.left_drawer(value=False, fixed=True).props(f"width={state.sidebar_width}").classes("reader-drawer p-0") as drawer:
        ui.element("div").classes("sidebar-resizer").props('title="Drag to resize (double-click to reset)"')
        with ui.column().classes("sidebar-shell w-full p-3.5 gap-2.5"):
            with ui.row().classes("w-full items-center justify-between gap-2 no-wrap"):
                with ui.element("div").classes("control-pill"):
                    contents_tab_btn = ui.button(
                        "Contents", on_click=lambda: set_sidebar_tab("contents")
                    ).props("flat dense no-caps").classes("mode-btn active-mode")
                    notes_tab_btn = ui.button(
                        "Notes", on_click=lambda: set_sidebar_tab("notes")
                    ).props("flat dense no-caps").classes("mode-btn")

            # In-book search (press / or Ctrl+K)
            search_input = (
                ui.input(placeholder="Search book… (/)", on_change=on_search_change)
                .props("dense outlined clearable debounce=160")
                .classes("w-full text-xs book-search-input")
            )

            # Roomy, independently scrollable chapters, search results, and notes/highlights
            with ui.element("div").classes("sidebar-scroll w-full"):
                search_results_container = ui.column().classes("w-full gap-1 pb-6")
                search_results_container.set_visibility(False)
                chapter_list_container = ui.column().classes("w-full gap-0.5 pb-6")
                with ui.column().classes("w-full gap-2 pb-6") as notes_panel_container:
                    with ui.row().classes("w-full items-center gap-1.5 no-wrap"):
                        ui.button("Bookmark", icon="bookmark_add", on_click=toggle_bookmark).props(
                            "flat dense no-caps size=sm"
                        ).classes("control-pill flex-1 text-xs")
                        ui.button("Export .md", icon="download", on_click=_export_notes_md).props(
                            "flat dense no-caps size=sm"
                        ).classes("control-pill flex-1 text-xs")
                    notes_list_container = ui.column().classes("w-full gap-1.5")
                notes_panel_container.set_visibility(False)

    with ui.header(elevated=False).classes("reader-header px-4 py-1.5 items-center justify-between no-wrap"):
        with ui.row().classes("items-center gap-2 min-w-0 flex-1"):
            menu_btn = ui.button(icon="menu", on_click=drawer.toggle).props("flat round dense size=sm").tooltip("Contents & Notes")
            ui.button(icon="library_books", on_click=show_library).props("flat round dense size=sm").tooltip("Library")
            ui.label("minReader").classes("brand-badge hidden sm:inline-block")
            book_title_label = ui.label(state.book.title).classes(
                "text-sm font-medium truncate max-w-[180px] sm:max-w-[300px] md:max-w-lg opacity-90"
            )
            with ui.row().classes("items-center gap-1.5 no-wrap min-w-0 cursor-default"):
                header_spinner = ui.spinner(size="xs", color="primary")
                header_spinner.set_visibility(False)
                header_status_label = ui.label("").classes("subtle-meta truncate whitespace-nowrap")
            with ui.element("div").classes("queue-strip") as header_queue_bar:
                with ui.element("div").classes("queue-strip-info"):
                    header_queue_html = ui.html("", sanitize=False).classes("queue-strip-inner")
                    header_queue_tooltip = ui.tooltip("").classes("text-xs whitespace-pre-line")
                    header_queue_tooltip.set_visibility(False)
                parse_pause_btn = (
                    ui.button(icon="pause", on_click=toggle_parse_pause)
                    .props("flat dense round size=xs")
                    .classes("queue-toggle-btn")
                    .tooltip("Pause / resume PDF parsing")
                )
            header_queue_bar.set_visibility(False)

        with ui.row().classes("items-center gap-1.5 no-wrap"):
            # View mode segmented pill (Scroll | Page)
            with ui.element("div").classes("control-pill") as view_mode_pill:
                scroll_mode_btn = ui.button(
                    "Scroll", on_click=lambda: set_scroll_mode(True)
                ).props("flat dense no-caps").classes(
                    "mode-btn active-mode" if state.continuous_scroll else "mode-btn"
                )
                page_mode_btn = ui.button(
                    "Page", on_click=lambda: set_scroll_mode(False)
                ).props("flat dense no-caps").classes(
                    "mode-btn" if state.continuous_scroll else "mode-btn active-mode"
                )

            # Unified Appearance popover (Typography + Color Schemes tabs)
            def _add_segmented_control(title: str, attr: str, options: tuple[tuple[str, object], ...]) -> None:
                btns: list[tuple[object, ui.button]] = []

                def _select(val: object) -> None:
                    setattr(state, attr, val)
                    for opt_val, b in btns:
                        b.classes(add="active-mode") if opt_val == val else b.classes(remove="active-mode")
                    _save_settings(state)
                    _apply_typography()

                current = getattr(state, attr)
                with ui.column().classes("w-full gap-1"):
                    ui.label(title).classes("aa-section-label")
                    with ui.element("div").classes("control-pill w-full justify-between"):
                        for label, val in options:
                            is_active = (
                                abs(current - val) < 0.01
                                if isinstance(val, float) and isinstance(current, (int, float))
                                else current == val
                            )
                            cls = "mode-btn flex-1 active-mode" if is_active else "mode-btn flex-1"
                            btn = ui.button(label, on_click=lambda v=val: _select(v)).props("flat dense no-caps").classes(cls)
                            btns.append((val, btn))

            theme_dots: dict[str, ui.element] = {}
            with ui.button("Aa").props("flat dense no-caps").classes(
                "control-pill px-3 py-1 text-xs font-semibold"
            ).tooltip("Appearance (Typography & Themes)") as aa_btn:
                with ui.menu().props('anchor="bottom right" self="top right"').classes("aa-menu"):
                    def _set_aa_tab(which: str) -> None:
                        is_text = which == "text"
                        aa_text_tab_btn.classes(add="active-mode" if is_text else "", remove="" if is_text else "active-mode")
                        aa_theme_tab_btn.classes(add="" if is_text else "active-mode", remove="active-mode" if is_text else "")
                        aa_text_panel.set_visibility(is_text)
                        aa_theme_panel.set_visibility(not is_text)

                    with ui.column().classes("w-full gap-3"):
                        with ui.element("div").classes("control-pill w-full justify-between"):
                            aa_text_tab_btn = ui.button(
                                "Typography", on_click=lambda: _set_aa_tab("text")
                            ).props("flat dense no-caps").classes("mode-btn flex-1 active-mode")
                            aa_theme_tab_btn = ui.button(
                                "Themes", on_click=lambda: _set_aa_tab("themes")
                            ).props("flat dense no-caps").classes("mode-btn flex-1")

                        with ui.column().classes("w-full gap-3") as aa_text_panel:
                            initial_fonts = list(FONT_PRESETS.keys())
                            if state.font_name not in initial_fonts:
                                initial_fonts.append(state.font_name)
                            with ui.column().classes("w-full gap-1"):
                                ui.label("Font").classes("aa-section-label")
                                with ui.row().classes("w-full items-center gap-1 no-wrap"):
                                    font_select = ui.select(
                                        options=initial_fonts,
                                        value=state.font_name,
                                        on_change=on_font_change,
                                    ).props("dense outlined options-dense").classes("flex-1 text-xs")
                                    ui.button(icon="font_download", on_click=lambda: load_local_fonts(False)).props(
                                        "flat round dense size=sm"
                                    ).tooltip("Load local system fonts")

                            with ui.row().classes("w-full items-center justify-between"):
                                ui.label("Size").classes("aa-section-label m-0")
                                with ui.element("div").classes("control-pill gap-1"):
                                    ui.button("A-", on_click=lambda: adjust_font_size(-1)).props(
                                        "flat dense no-caps"
                                    ).classes("mode-btn")
                                    font_size_label = ui.label(f"{state.font_size}px").classes(
                                        "subtle-meta px-1.5 font-medium"
                                    )
                                    ui.button("A+", on_click=lambda: adjust_font_size(1)).props(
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
                                        active_cls = "theme-card active-theme" if state.theme == t_name else "theme-card"
                                        with ui.element("div").classes(active_cls).style(
                                            f"background-color: {t_bg}; color: {t_fg};"
                                        ).on("click", lambda _ev, n=t_name: set_theme(n)) as card:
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
                                        theme_dots[t_name] = card
                        aa_theme_panel.set_visibility(False)

            # Bookmark current page/chapter (B key)
            bookmark_btn = ui.button(
                icon="bookmark_add",
                on_click=toggle_bookmark,
            ).props("flat round dense size=sm").tooltip("Bookmark page (B)")

            # Hardcover.app progress sync popover (visible when token is configured & a book is open)
            with ui.button(
                icon="cloud_queue",
                on_click=_refresh_hc_menu,
            ).props("flat round dense size=sm").tooltip("Hardcover.app Sync") as hc_btn:
                with ui.menu().props('anchor="bottom right" self="top right"').classes("aa-menu"):
                    hc_menu_container = ui.column().classes("w-full gap-2")
            hc_btn.set_visibility(False)

            # Original PDF side-by-side preview toggle (O key)
            pdf_preview_btn = ui.button(
                icon="picture_as_pdf",
                on_click=toggle_pdf_preview,
            ).props("flat round dense size=sm").tooltip("Original PDF page (O)")
            pdf_preview_btn.set_visibility(False)

            # Re-parse current PDF page on demand
            reparse_page_btn = ui.button(
                icon="refresh",
                on_click=reparse_current_page,
            ).props("flat round dense size=sm").tooltip("Re-parse current page")
            reparse_page_btn.set_visibility(False)

            # Settings popover (LLM API, Translation, Hardcover.app, Pocket TTS)
            def _bind_setting(attr: str, transform, after=None):
                def _handler(e) -> None:
                    setattr(state, attr, transform(e.value))
                    _save_settings(state)
                    if after:
                        after()
                return _handler

            def _after_bg_parse() -> None:
                if not in_library and state.book.source_format == "pdf":
                    if state.background_parse:
                        _enqueue_full_book(state.book)
                    else:
                        pending_pages.clear()
                        _update_header_status()

            def _after_hf_token() -> None:
                tts_engine.set_hf_token(state.hf_token)
                state.loaded_synth = None

            async def _test_hc_token() -> None:
                try:
                    username = await verify_token_async(state.hardcover_token)
                    ui.notify(f"Connected to Hardcover as @{username}", type="positive")
                except Exception as exc:
                    ui.notify(f"Hardcover error: {exc}", type="negative")

            async def _test_hf_token() -> None:
                try:
                    username, has_cloning = await verify_hf_token_async(state.hf_token)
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

            with ui.button(icon="tune").props("flat round dense size=sm").tooltip("Settings"):
                with ui.menu().props('anchor="bottom right" self="top right"').classes("aa-menu settings-menu"):
                    with ui.column().classes("w-full gap-2"):
                        ui.label("LLM API & Translation").classes("aa-section-label m-0")
                        ui.input(
                            label="Base URL",
                            value=state.llm_url,
                            on_change=_bind_setting("llm_url", lambda v: _strip(v) or DEFAULT_LLM_URL),
                        ).props("dense outlined").classes("w-full text-xs")

                        ui.input(
                            label="Model (optional)",
                            value=state.llm_model,
                            on_change=_bind_setting("llm_model", _strip),
                        ).props("dense outlined").classes("w-full text-xs")

                        ui.input(
                            label="API Key (optional)",
                            value=state.llm_api_key,
                            password=True,
                            password_toggle_button=True,
                            on_change=_bind_setting("llm_api_key", _strip),
                        ).props("dense outlined").classes("w-full text-xs")

                        ui.select(
                            label="PDF Translation",
                            options=LANGUAGE_OPTIONS,
                            value=state.target_language,
                            on_change=on_language_change,
                        ).props("dense outlined options-dense").classes("w-full text-xs")

                        ui.switch(
                            "Background-parse full book",
                            value=state.background_parse,
                            on_change=_bind_setting("background_parse", bool, _after_bg_parse),
                        ).props("dense size=xs color=primary").classes("text-xs opacity-85")

                        ui.separator().classes("my-1 opacity-20")
                        ui.label("Hardcover.app").classes("aa-section-label m-0")

                        with ui.row().classes("w-full items-center gap-1 no-wrap"):
                            ui.input(
                                label="API Token (optional)",
                                value=state.hardcover_token,
                                password=True,
                                password_toggle_button=True,
                                on_change=_bind_setting("hardcover_token", _strip, _update_hc_visibility),
                            ).props("dense outlined").classes("flex-1 text-xs")
                            ui.button("Test", on_click=_test_hc_token).props(
                                "flat dense no-caps size=sm"
                            ).classes("control-pill px-2 text-xs")

                        ui.switch(
                            "Auto-link & sync",
                            value=state.hardcover_auto_sync,
                            on_change=_bind_setting("hardcover_auto_sync", bool),
                        ).props("dense size=xs color=primary").classes("text-xs opacity-85")

                        ui.separator().classes("my-1 opacity-20")
                        ui.label("Pocket TTS").classes("aa-section-label m-0")

                        with ui.row().classes("w-full items-center gap-1 no-wrap"):
                            ui.input(
                                label="HF Token (optional)",
                                value=state.hf_token,
                                password=True,
                                password_toggle_button=True,
                                on_change=_bind_setting("hf_token", _strip, _after_hf_token),
                            ).props("dense outlined").classes("flex-1 text-xs").tooltip("Only needed for voice cloning")
                            ui.button("Test", on_click=_test_hf_token).props(
                                "flat dense no-caps size=sm"
                            ).classes("control-pill px-2 text-xs")

                        ui.separator().classes("my-1 opacity-20")
                        ui.button("Keyboard Shortcuts (?)", icon="keyboard", on_click=toggle_shortcuts).props(
                            "flat dense no-caps size=sm"
                        ).classes("w-full control-pill text-xs")

    # Library landing page (cached books + quick dropzone)
    with ui.column().classes("library-view") as library_view:
        ui.label("Library").classes("text-2xl font-bold tracking-tight")

        library_uploader = ui.upload(
            label="Drop a PDF or EPUB here to start reading",
            auto_upload=True,
            on_upload=handle_upload,
        ).props('accept=".pdf,.epub" flat bordered hide-upload-btn').classes("w-full compact-upload")

        library_grid = ui.element("div").classes("library-grid")

    with ui.element("div").classes("reader-stage") as reader_stage:
        with ui.element("div").classes("page-nav-zone").props('title="Previous ([)"').on(
            "click", lambda: render_chapter(state.chapter_idx - 1) if state.chapter_idx > 0 else None
        ) as prev_page_zone:
            ui.icon("arrow_left", size="2rem").classes("page-nav-triangle")

        canvas_html = ui.html("", sanitize=False).classes("reader-canvas")

        # Side-by-side Original PDF Page Overlay (drag left edge to resize; sits inside right turn-page bar in Page mode)
        with ui.column().classes("pdf-preview-card gap-0") as pdf_preview_card:
            ui.element("div").classes("pdf-resizer").props('title="Drag to resize (double-click to reset)"')
            with ui.row().classes("pdf-preview-header w-full items-center justify-between no-wrap gap-2"):
                pdf_preview_title = ui.label("Original PDF").classes("pdf-preview-title truncate")
                ui.button(
                    icon="close",
                    on_click=lambda: _set_pdf_preview_open(False),
                ).props("flat round dense size=xs").tooltip("Close (Esc)")
            with ui.element("div").classes("pdf-preview-scroll"):
                pdf_preview_body = ui.html("", sanitize=False).classes("pdf-preview-body")
        pdf_preview_card.set_visibility(False)

        with ui.element("div").classes("page-nav-zone").props('title="Next (])"').on(
            "click",
            lambda: render_chapter(state.chapter_idx + 1)
            if state.chapter_idx + 1 < len(state.book.chapters)
            else None,
        ) as next_page_zone:
            ui.icon("arrow_right", size="2rem").classes("page-nav-triangle")
    prev_page_zone.set_visibility(False)
    next_page_zone.set_visibility(False)

    # Floating Dictionary / "Explain This" card with pinned header, scrollable body, and pinned follow-up bar
    with ui.column().classes("lookup-card gap-2 no-wrap") as lookup_card:
        with ui.row().classes("lookup-header w-full items-start justify-between no-wrap gap-2"):
            lookup_title = ui.label("").classes("lookup-query flex-1")
            with ui.row().classes("items-center gap-0.5 no-wrap"):
                ui.button(
                    icon="content_copy",
                    on_click=_copy_lookup,
                ).props("flat round dense size=xs").tooltip("Copy")
                ui.button(icon="close", on_click=on_close_lookup).props("flat round dense size=xs").tooltip("Close (Esc)")
        with ui.element("div").classes("lookup-scroll"):
            lookup_body_html = ui.html("", sanitize=False).classes("lookup-body")
            with ui.row().classes("items-center gap-2 pt-1") as lookup_loading_row:
                ui.spinner(size="xs", color="primary")
                ui.label("Asking model…").classes("subtle-meta")
        with ui.row().classes("w-full items-center gap-1 no-wrap lookup-followup-row"):
            lookup_followup_input = (
                ui.input(placeholder="Ask a follow-up…")
                .props("dense outlined")
                .classes("flex-1 text-xs")
            )
            lookup_followup_input.on("keydown.enter", on_lookup_followup)
            ui.button(icon="send", on_click=on_lookup_followup).props("flat round dense size=xs").tooltip("Ask")
    lookup_card.set_visibility(False)

    # Keyboard Shortcuts Cheat-Sheet Modal (? key)
    with ui.dialog() as shortcuts_dialog, ui.card().classes("shortcuts-dialog gap-2"):
        with ui.row().classes("w-full items-center justify-between"):
            ui.label("Keyboard Shortcuts").classes("text-base font-bold")
            ui.button(icon="close", on_click=shortcuts_dialog.close).props("flat round dense size=xs")
        for keys, desc in (
            ("Space", "Play / Pause read-along"),
            ("← / →", "Previous / Next word"),
            ("Shift + ← / →", "Previous / Next sentence"),
            ("[ / ]", "Previous / Next page or chapter"),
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

    # Collapsible bottom floating TTS & unified page-jump bar (collapses in place to compact corner pill)
    with ui.element("div").classes("floating-bar") as floating_bar:
        tts_expand_btn = (
            ui.button(icon="headphones", on_click=lambda: set_tts_collapsed(False))
            .props("flat round dense size=sm color=white")
            .classes("tts-expand-btn")
            .tooltip("Show audio player")
        )
        with ui.row().classes("items-center gap-1.5 no-wrap") as tts_controls_row:
            ui.button(
                icon="skip_previous",
                on_click=lambda: load_and_play_sentence(max(0, state.sentence_idx - 1), auto_play=state.is_playing),
            ).props("flat round dense size=sm").tooltip("Previous sentence (Shift+←)")
            play_btn = ui.button(icon="play_arrow", on_click=toggle_play).props("round dense unelevated color=primary")
            ui.button(
                icon="skip_next",
                on_click=lambda: load_and_play_sentence(
                    min(len(state.current_chapter.sentences) - 1, state.sentence_idx + 1),
                    auto_play=state.is_playing,
                )
                if state.current_chapter and state.current_chapter.sentences
                else None,
            ).props("flat round dense size=sm").tooltip("Next sentence (Shift+→)")

            ui.select(
                options=SPEED_OPTIONS,
                value=state.speed,
                on_change=on_speed_change,
            ).props("dense borderless options-dense").classes("w-14 text-xs")

            ui.separator().props("vertical").classes("h-4 opacity-25")

            voice_select = ui.select(
                options=[state.voice],
                value=state.voice,
                on_change=on_voice_change,
            ).props("dense borderless options-dense").classes("w-28 text-xs")

        with ui.row().classes("items-center gap-1.5 no-wrap") as page_jump_wrap:
            ui.separator().props("vertical").classes("h-4 opacity-25 page-jump-sep")
            with ui.row().classes("items-center gap-0 no-wrap page-jump-box").tooltip("Type page & press Enter (P)"):
                page_jump_input = (
                    ui.input(placeholder="1")
                    .props("dense borderless type=number input-class='page-jump-field'")
                    .classes("page-jump-input")
                )
                page_jump_input.on("keydown.enter", _on_page_jump)
                page_jump_input.on("blur", lambda: page_jump_input.set_value(""))
                page_jump_total = ui.label("/1").classes("page-total-text")

        tts_minimize_btn = (
            ui.button(
                icon="keyboard_arrow_down",
                on_click=lambda: set_tts_collapsed(True),
            )
            .props("flat round dense size=sm")
            .classes("tts-minimize-btn")
            .tooltip("Minimize player")
        )

    # Initial render: show Library landing page
    show_library()
    client.run_javascript(f"window.minReader.applyTheme({json.dumps(state.theme)});")
    _apply_typography()
    asyncio.create_task(_load_voices_async())
    asyncio.create_task(load_local_fonts(silent_only=True))


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="minReader — Local PDF & EPUB Read-Along Web App")
    parser.add_argument(
        "--host",
        default=os.environ.get("MINREADER_HOST", "127.0.0.1"),
        help="Host interface to bind (default: 127.0.0.1 or MINREADER_HOST)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.environ.get("MINREADER_PORT", "7777")),
        help="Port to serve the web UI on (default: 7777 or MINREADER_PORT)",
    )
    parser.add_argument(
        "--llm-url",
        default=None,
        help=f"Default llama.cpp server URL for PDF parsing (default: {DEFAULT_LLM_URL} or MINREADER_LLM_URL)",
    )
    parser.add_argument(
        "--open",
        action="store_true",
        help="Automatically open the reader in your default web browser",
    )
    return parser.parse_args()


if __name__ in {"__main__", "__mp_main__"}:
    args = _parse_args()
    if args.llm_url:
        os.environ["MINREADER_LLM_URL"] = args.llm_url
        DEFAULT_LLM_URL = args.llm_url
    ui.run(
        title="minReader",
        host=args.host,
        port=args.port,
        reload=False,
        show=args.open,
    )
