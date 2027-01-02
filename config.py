"""Shared configuration constants, persisted UI settings, and per-client ReaderState."""

from __future__ import annotations

import atexit
import logging
import os
import threading
from dataclasses import dataclass, field
from pathlib import Path

from hardcover import DEFAULT_HARDCOVER_TOKEN, HardcoverBook
from models import CACHE_ROOT, Book, Chapter, atomic_write_json, read_json_dict
from tts import DEFAULT_HF_TOKEN, DEFAULT_VOICE, SynthesizedSentence

logger = logging.getLogger(__name__)

DEFAULT_LLM_URL = os.environ.get("MINREADER_LLM_URL", "http://localhost:8080")
DEFAULT_LLM_MODEL = os.environ.get("MINREADER_LLM_MODEL", "")
DEFAULT_LLM_API_KEY = os.environ.get("MINREADER_LLM_API_KEY", "")
DEFAULT_LANGUAGE = "Original"
PDF_RENDER_DPI = max(72, int(os.environ.get("MINREADER_PDF_DPI", "144")))
PDF_PREVIEW_DPI = 150
LLM_PARALLEL = max(1, int(os.environ.get("MINREADER_LLM_PARALLEL", "2")))
DEFAULT_LOG_LEVEL = os.environ.get("MINREADER_LOG_LEVEL", "INFO").strip().upper() or "INFO"
LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)-20s | %(message)s"
LOG_DATEFMT = "%Y-%m-%d %H:%M:%S"

_QUIET_LOGGERS = (
    "httpx",
    "httpcore",
    "pocket_tts",
    "huggingface_hub",
    "urllib3",
    "ebooklib",
    "PIL",
    "multipart",
    "uvicorn.access",
)


def configure_logging(level_name: str | None = None) -> int:
    """Configure standard timestamped logging across minReader and quiet noisy third-party loggers."""
    raw = (level_name or os.environ.get("MINREADER_LOG_LEVEL") or DEFAULT_LOG_LEVEL).strip().upper()
    level = getattr(logging, raw, logging.INFO)
    if not isinstance(level, int):
        level = logging.INFO
    logging.basicConfig(
        level=level,
        format=LOG_FORMAT,
        datefmt=LOG_DATEFMT,
        force=True,
    )
    for name in _QUIET_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)
    return level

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
    "smart_hybrid",
    "hardcover_token",
    "hardcover_auto_sync",
    "hf_token",
    "sidebar_width",
    "sidebar_open",
    "pdf_preview_width_vw",
    "tts_bar_collapsed",
    "tts_follow_style",
    "bionic_reading",
    "letter_spacing",
    "word_spacing",
    "cursor_ruler",
    "color_overlay",
    "text_contrast",
    "reveal_dim",
    "dim_images",
    "tts_pacing",
    "warmth",
)

TTS_PACING_OPTIONS: tuple[tuple[str, str, float], ...] = (
    ("normal", "Normal", 0.0),
    ("calm", "Calm", 0.25),
    ("relaxed", "Relaxed", 0.50),
)
TTS_PACING_DELAYS: dict[str, float] = {k: d for k, _, d in TTS_PACING_OPTIONS}

ASSIST_PRESETS: dict[str, dict[str, object]] = {
    "default": {
        "label": "Default",
        "tts_follow_style": "para-reveal",
        "letter_spacing": 0.0,
        "word_spacing": 0.0,
        "color_overlay": "off",
        "text_contrast": "full",
        "reveal_dim": "medium",
        "bionic_reading": False,
        "cursor_ruler": False,
        "dim_images": False,
        "tts_pacing": "normal",
        "warmth": 0,
    },
    "focus": {
        "label": "Focus",
        "tts_follow_style": "spotlight-reveal",
        "letter_spacing": 0.04,
        "word_spacing": 0.12,
        "color_overlay": "off",
        "text_contrast": "soft",
        "reveal_dim": "medium",
        "bionic_reading": False,
        "cursor_ruler": False,
        "dim_images": True,
        "tts_pacing": "calm",
        "warmth": 10,
    },
    "calm-night": {
        "label": "Calm Night",
        "tts_follow_style": "para-reveal",
        "letter_spacing": 0.0,
        "word_spacing": 0.0,
        "color_overlay": "cream",
        "text_contrast": "muted",
        "reveal_dim": "subtle",
        "bionic_reading": False,
        "cursor_ruler": False,
        "dim_images": True,
        "tts_pacing": "calm",
        "warmth": 35,
    },
    "dyslexia": {
        "label": "Dyslexia",
        "tts_follow_style": "spotlight-reveal",
        "letter_spacing": 0.04,
        "word_spacing": 0.12,
        "color_overlay": "cream",
        "text_contrast": "soft",
        "reveal_dim": "medium",
        "bionic_reading": True,
        "cursor_ruler": False,
        "dim_images": True,
        "tts_pacing": "calm",
        "warmth": 15,
    },
}

COLOR_OVERLAY_OPTIONS: tuple[tuple[str, str, str], ...] = (
    ("off", "Off", "transparent"),
    ("cream", "Cream", "rgba(255, 236, 179, 0.14)"),
    ("sky", "Sky", "rgba(147, 197, 253, 0.13)"),
    ("sage", "Sage", "rgba(134, 239, 172, 0.11)"),
    ("peach", "Peach", "rgba(253, 186, 116, 0.13)"),
    ("lavender", "Lavender", "rgba(196, 181, 253, 0.13)"),
)
_COLOR_OVERLAY_KEYS = frozenset(k for k, _, _ in COLOR_OVERLAY_OPTIONS)

TTS_FOLLOW_OPTIONS: tuple[tuple[str, str], ...] = (
    ("para-reveal", "Paragraph Reveal"),
    ("sent-reveal", "Sentence Reveal"),
    ("spotlight-para", "Focus Spotlight"),
    ("spotlight-reveal", "Spotlight + Reveal"),
    ("line-ruler", "Line Ruler"),
    ("sentence-tint", "Sentence + Word"),
    ("word-pill", "Word Highlight"),
    ("underline", "Underline"),
    ("off", "Off"),
)
_TTS_FOLLOW_KEYS = frozenset(k for k, _ in TTS_FOLLOW_OPTIONS)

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
    "Lexend (Assist)": '"Lexend", "Noto Sans", sans-serif',
    "Atkinson Hyperlegible (Assist)": '"Atkinson Hyperlegible", "Noto Sans", sans-serif',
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
_THEME_KEYS: frozenset[str] = frozenset(t[0] for t in THEME_OPTIONS)


@dataclass(frozen=True, slots=True)
class LLMConfig:
    """Shared OpenAI-compatible LLM endpoint connection settings."""

    url: str = DEFAULT_LLM_URL
    model: str = DEFAULT_LLM_MODEL
    api_key: str = DEFAULT_LLM_API_KEY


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
    background_parse: bool = True
    smart_hybrid: bool = True
    hardcover_token: str = DEFAULT_HARDCOVER_TOKEN
    hardcover_auto_sync: bool = True
    hardcover_book: HardcoverBook | None = None
    hf_token: str = DEFAULT_HF_TOKEN
    sidebar_width: int = 320
    sidebar_open: bool = True
    pdf_preview_width_vw: int = 32
    tts_bar_collapsed: bool = False
    tts_follow_style: str = "para-reveal"
    bionic_reading: bool = False
    letter_spacing: float = 0.0
    word_spacing: float = 0.0
    cursor_ruler: bool = False
    color_overlay: str = "off"
    text_contrast: str = "full"
    reveal_dim: str = "medium"
    dim_images: bool = False
    tts_pacing: str = "normal"
    warmth: int = 0
    loaded_synth: SynthesizedSentence | None = None
    synth_generation: int = 0

    @property
    def current_chapter(self) -> Chapter | None:
        if 0 <= self.chapter_idx < len(self.book.chapters):
            return self.book.chapters[self.chapter_idx]
        return None

    @property
    def llm_config(self) -> LLMConfig:
        return LLMConfig(url=self.llm_url, model=self.llm_model, api_key=self.llm_api_key)


def is_original_language(lang: str | None) -> bool:
    """Return True when target_language is unset or 'Original' (no translation requested)."""
    return not lang or lang.strip().lower() == "original"


def load_settings() -> dict:
    """Load persisted UI settings from settings.json (returns empty dict on missing/corrupt file)."""
    return read_json_dict(SETTINGS_PATH) or {}


_settings_cond = threading.Condition()
_settings_write_lock = threading.Lock()
_pending_settings: tuple[int, dict] | None = None
_settings_seq = 0
_settings_written_seq = 0
_settings_writer_thread: threading.Thread | None = None


def _write_settings_snapshot(seq: int, payload: dict) -> None:
    global _settings_written_seq
    with _settings_write_lock:
        if seq <= _settings_written_seq:
            return
        try:
            atomic_write_json(SETTINGS_PATH, payload, indent=2)
            _settings_written_seq = seq
        except Exception as exc:
            logger.warning("Could not save settings to %s: %s", SETTINGS_PATH, exc)


def _settings_writer_loop() -> None:
    global _pending_settings
    while True:
        with _settings_cond:
            while _pending_settings is None:
                _settings_cond.wait()
            seq, payload = _pending_settings
            _pending_settings = None
        _write_settings_snapshot(seq, payload)


def flush_settings_save() -> None:
    """Synchronously flush any queued settings.json write (used on shutdown/atexit)."""
    global _pending_settings
    with _settings_cond:
        item = _pending_settings
        _pending_settings = None
    if item is not None:
        _write_settings_snapshot(*item)
    else:
        # Wait for any in-flight writer thread write to finish before shutdown returns.
        with _settings_write_lock:
            pass


def save_settings(state: ReaderState) -> None:
    """Snapshot UI preferences and persist settings.json off the event loop (never stores reading position)."""
    global _pending_settings, _settings_seq, _settings_writer_thread
    payload = {k: getattr(state, k) for k in _SETTING_KEYS}
    with _settings_cond:
        _settings_seq += 1
        _pending_settings = (_settings_seq, payload)
        if _settings_writer_thread is None or not _settings_writer_thread.is_alive():
            _settings_writer_thread = threading.Thread(
                target=_settings_writer_loop, name="minreader-settings-writer", daemon=True
            )
            _settings_writer_thread.start()
        _settings_cond.notify()


atexit.register(flush_settings_save)


def apply_saved_settings(state: ReaderState) -> None:
    """Hydrate a fresh ReaderState from persisted settings.json with validation."""
    saved = load_settings()
    for key in _SETTING_KEYS:
        if key not in saved:
            continue
        val = saved[key]
        if key == "theme" and val not in _THEME_KEYS:
            continue
        if key == "speed" and val not in SPEED_OPTIONS:
            continue
        if key == "target_language" and val not in LANGUAGE_OPTIONS:
            continue
        if key == "text_align" and val not in ("left", "justify"):
            continue
        if key == "para_style" and val not in ("spaced", "indented"):
            continue
        if key == "tts_follow_style" and val not in _TTS_FOLLOW_KEYS:
            continue
        if key == "color_overlay" and val not in _COLOR_OVERLAY_KEYS:
            continue
        if key == "text_contrast" and val not in ("full", "soft", "muted"):
            continue
        if key == "reveal_dim" and val not in ("subtle", "medium", "strong"):
            continue
        if key == "tts_pacing" and val not in TTS_PACING_DELAYS:
            continue
        try:
            if key == "font_size":
                val = max(14, min(30, int(val)))
            elif key == "line_height":
                val = max(1.3, min(2.4, float(val)))
            elif key == "letter_spacing":
                val = max(0.0, min(0.16, float(val)))
            elif key == "word_spacing":
                val = max(0.0, min(0.40, float(val)))
            elif key == "warmth":
                val = max(0, min(100, int(val)))
            elif key in (
                "bionic_reading",
                "cursor_ruler",
                "dim_images",
                "sidebar_open",
                "two_column",
                "continuous_scroll",
                "background_parse",
                "smart_hybrid",
                "hardcover_auto_sync",
                "tts_bar_collapsed",
            ):
                val = bool(val)
            elif key == "sidebar_width":
                val = max(200, min(900, int(val)))
            elif key == "pdf_preview_width_vw":
                val = max(22, min(62, int(val)))
            elif key == "font_name":
                val = str(val or "").strip()
                if not val:
                    continue
            elif key in ("llm_url", "llm_model", "llm_api_key", "hardcover_token", "hf_token"):
                val = str(val or "").strip()
                if key == "llm_url" and not val:
                    val = DEFAULT_LLM_URL
        except (TypeError, ValueError):
            continue
        setattr(state, key, val)


def font_css(font_name: str) -> str:
    """Resolve a preset or system font family name to a CSS font-family stack."""
    if font_name in FONT_PRESETS:
        return FONT_PRESETS[font_name]
    safe = font_name.replace('"', '\\"')
    return f'"{safe}", Georgia, serif'


def safe_filename_slug(
    title: str,
    *,
    ascii_only: bool = False,
    fallback: str = "book",
    max_len: int = 80,
) -> str:
    """Sanitize a book title into a safe download filename stem."""
    chars = [
        c
        for c in (title or "")
        if (not ascii_only or c.isascii()) and (c.isalnum() or c in "-_ ")
    ]
    slug = "".join(chars).strip().replace(" ", "_")[:max_len]
    return slug or fallback


def format_chapter_label(title: str, group_title: str = "") -> str:
    """Format a chapter/page divider title combining parent chapter group when distinct."""
    if group_title and group_title != title:
        return f"{group_title} · {title}"
    return title


def chapter_divider_label(chapter: Chapter) -> str:
    """Format a chapter/page divider title combining parent chapter group when distinct."""
    return format_chapter_label(chapter.title, chapter.group_title)
