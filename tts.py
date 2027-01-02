"""Pokka TTS (bgub/pokka) engine wrapper, native word-level timestamps, and in-memory LRU audio cache."""

from __future__ import annotations

import asyncio
import hashlib
import io
import logging
import os
import threading
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import soundfile as sf

from models import CACHE_ROOT, Sentence, WordTiming

if TYPE_CHECKING:
    from pokka import PokkaTTS

logger = logging.getLogger(__name__)

CUSTOM_VOICES_DIR = Path(
    os.environ.get("MINREADER_VOICES_DIR", str(CACHE_ROOT / "voices"))
)
POKKAMODEL_REPO = os.environ.get("MINREADER_TTS_REPO", "bgub/pokka")
POKKAMODEL_VARIANT = os.environ.get("MINREADER_TTS_VARIANT", "pokka")
POKKAMODEL_LANG = os.environ.get("MINREADER_TTS_LANG", "en")
BUILTIN_VOICES = (
    "en-us-f",
    "en-us-m",
    "en-gb-f",
    "en-gb-m",
    "en-au-f",
    "en-au-m",
)
_BUILTIN_VOICE_SET = frozenset(BUILTIN_VOICES)
DEFAULT_VOICE = "en-us-f"
_CUSTOM_VOICE_EXTS = frozenset({".wav", ".mp3", ".flac", ".ogg", ".safetensors"})
_MAX_REF_AUDIO_SEC = 20.0


@dataclass(slots=True)
class SynthesizedSentence:
    """Cached synthesis result for a single sentence."""

    cache_key: str
    book_id: str
    chapter_id: int
    sentence_id: int
    voice: str
    wav_bytes: bytes
    timings: list[WordTiming]


def make_cache_key(
    book_id: str,
    chapter_id: int,
    sentence_id: int,
    voice: str,
    text: str = "",
    w0: int = 0,
) -> str:
    # Speed is applied natively via browser audio.playbackRate (0ms, no re-synthesis needed).
    # Include w0 so re-parsing a page with shifted word offsets never reuses misaligned WordTimings.
    raw = f"{book_id}:{chapter_id}:{sentence_id}:{w0}:{voice}:{text}"
    return hashlib.sha1(raw.encode()).hexdigest()[:16]


def can_stitch_cross_page(tail_text: str, next_text: str) -> bool:
    """True when a page's last sentence continues mid-sentence onto the next page's first sentence."""
    tail = (tail_text or "").rstrip()
    head = (next_text or "").lstrip()
    return bool(tail) and tail[-1] not in ".!?…:;\"”’)" and bool(head) and head[0].islower()


def _token_char_spans(text: str) -> list[tuple[int, int]]:
    """Return (start, end) character offsets matching `text.split()` token order."""
    spans: list[tuple[int, int]] = []
    n = len(text)
    i = 0
    while i < n:
        while i < n and text[i].isspace():
            i += 1
        if i >= n:
            break
        start = i
        while i < n and not text[i].isspace():
            i += 1
        spans.append((start, i))
    return spans


def _map_word_timings(
    sentence: Sentence,
    words: list[dict[str, Any]],
    duration_sec: float,
) -> list[WordTiming]:
    """Map Pokka word timing dicts ({word, start_s, end_s, char_start, char_end}) onto sentence.text.split() tokens."""
    token_spans = _token_char_spans(sentence.text)
    if not token_spans:
        return []

    if not words:
        step = duration_sec / len(token_spans)
        return [
            WordTiming(
                word_id=sentence.w0 + idx,
                start_sec=idx * step,
                end_sec=duration_sec if idx == len(token_spans) - 1 else (idx + 1) * step,
            )
            for idx in range(len(token_spans))
        ]

    timings: list[WordTiming] = []
    w_idx = 0
    n_w = len(words)
    cursor = 0.0
    last_idx = len(token_spans) - 1
    for idx, (t_start, t_end) in enumerate(token_spans):
        while w_idx < n_w and int(words[w_idx].get("char_end", 0)) <= t_start:
            w_idx += 1
        w_start: float | None = None
        w_end: float | None = None
        scan = w_idx
        while scan < n_w and int(words[scan].get("char_start", 0)) < t_end:
            item = words[scan]
            s_val = max(cursor, float(item.get("start_s", cursor)))
            e_val = max(s_val, min(duration_sec, float(item.get("end_s", s_val))))
            if w_start is None:
                w_start = s_val
            w_end = e_val
            scan += 1
        if w_start is None or w_end is None:
            w_start = cursor
            w_end = cursor
        if idx == last_idx and duration_sec > w_end:
            w_end = duration_sec
        timings.append(WordTiming(word_id=sentence.w0 + idx, start_sec=w_start, end_sec=w_end))
        cursor = w_end

    return timings


class TTSEngine:
    """Thread-safe Pokka TTS (bgub/pokka) engine with native word timestamps, zero-shot voice cloning, and LRU cache."""

    def __init__(
        self,
        voices_dir: Path = CUSTOM_VOICES_DIR,
        max_cache_items: int = 128,
        max_voice_states: int = 8,
    ) -> None:
        self.voices_dir = voices_dir
        self.max_cache_items = max_cache_items
        self.max_voice_states = max_voice_states
        self._model: PokkaTTS | None = None
        self._load_lock = threading.Lock()
        self._synth_lock = threading.Lock()
        self._cache_lock = threading.Lock()
        self._cache: OrderedDict[str, SynthesizedSentence] = OrderedDict()
        self._in_flight: set[str] = set()
        self._prefetch_epoch = 0
        self._voice_states: OrderedDict[str, Any] = OrderedDict()
        self._custom_voice_paths: dict[str, Path] = {}
        self._model_voices: list[str] = []
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="pokka-tts")

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def load(self) -> PokkaTTS:
        if self._model is not None:
            return self._model
        with self._load_lock:
            if self._model is None:
                from pokka import PokkaTTS

                logger.info(
                    "Loading Pokka TTS model (%s, variant=%s, backend=auto)…",
                    POKKAMODEL_REPO,
                    POKKAMODEL_VARIANT,
                )
                self._model = PokkaTTS.from_pretrained(
                    POKKAMODEL_REPO,
                    variant=POKKAMODEL_VARIANT,
                    backend="auto",
                )
                try:
                    self._model_voices = list(self._model.list_voices() or ())
                except Exception:
                    self._model_voices = list(BUILTIN_VOICES)
                logger.info(
                    "Pokka TTS loaded (%d studio voices)",
                    len(self._model_voices),
                )
        return self._model

    def warmup(self, voice: str = DEFAULT_VOICE) -> None:
        """Pre-load Pokka TTS and the active voice latent so the first playback starts immediately."""
        model = self.load()
        with self._synth_lock:
            self._get_voice(model, voice)

    def warmup_in_background(self, voice: str = DEFAULT_VOICE) -> None:
        """Schedule non-blocking background warm-up of the TTS model and active voice."""
        v = voice or DEFAULT_VOICE
        if self._model is not None and v in self._voice_states:
            return
        if getattr(self, "_warming_voice", None) == v:
            return
        self._warming_voice = v

        def _run() -> None:
            try:
                self.warmup(v)
            except Exception as exc:
                logger.debug("TTS background warmup skipped: %s", exc)
            finally:
                if getattr(self, "_warming_voice", None) == v:
                    self._warming_voice = None

        self._executor.submit(_run)

    def _scan_custom_voices(self) -> list[str]:
        found: dict[str, Path] = {}
        if self.voices_dir.exists():
            for p in sorted(self.voices_dir.iterdir()):
                if p.is_file() and p.suffix.lower() in _CUSTOM_VOICE_EXTS:
                    found[p.stem] = p
        self._custom_voice_paths = found
        return list(found.keys())

    def get_voices(self) -> list[str]:
        """Return available built-in studio voices + custom voice files without blocking on model load."""
        custom = self._scan_custom_voices()
        base = self._model_voices if self._model_voices else list(BUILTIN_VOICES)
        merged = list(base)
        for name in custom:
            if name not in merged:
                merged.append(name)
        return merged

    def _get_voice(self, model: PokkaTTS, voice: str) -> Any:
        name = voice or DEFAULT_VOICE
        if name not in self._voice_states:
            if name not in self._model_voices and name not in _BUILTIN_VOICE_SET and name not in self._custom_voice_paths:
                self._scan_custom_voices()
            if name in self._custom_voice_paths:
                vpath = self._custom_voice_paths[name]
                logger.info("Encoding Pokka TTS custom voice: %s (%s)", name, vpath.name)
                if vpath.suffix.lower() == ".safetensors":
                    self._voice_states[name] = model.load_voice(vpath)
                else:
                    self._voice_states[name] = model.encode_voice(
                        vpath,
                        max_seconds=_MAX_REF_AUDIO_SEC,
                        trim_silence=True,
                    )
            elif self._model_voices and name in self._model_voices:
                self._voice_states[name] = name
            elif name in _BUILTIN_VOICE_SET:
                self._voice_states[name] = name
            elif self._model_voices:
                self._voice_states[name] = self._model_voices[0]
            else:
                self._voice_states[name] = None
        self._voice_states.move_to_end(name)
        while len(self._voice_states) > self.max_voice_states:
            self._voice_states.popitem(last=False)
        return self._voice_states[name]

    def get_cached(self, cache_key: str) -> SynthesizedSentence | None:
        with self._cache_lock:
            item = self._cache.get(cache_key)
            if item is not None:
                self._cache.move_to_end(cache_key)
            return item

    def _put_cache(self, item: SynthesizedSentence) -> None:
        with self._cache_lock:
            self._cache[item.cache_key] = item
            self._cache.move_to_end(item.cache_key)
            while len(self._cache) > self.max_cache_items:
                self._cache.popitem(last=False)

    @staticmethod
    def _cache_key(book_id: str, chapter_id: int, sentence: Sentence, voice: str) -> str:
        return make_cache_key(book_id, chapter_id, sentence.sentence_id, voice, sentence.text, w0=sentence.w0)

    def synthesize_sentence(
        self,
        book_id: str,
        chapter_id: int,
        sentence: Sentence,
        voice: str = DEFAULT_VOICE,
        *,
        _cache_key: str | None = None,
    ) -> SynthesizedSentence:
        """Synthesize a single sentence at 1.0x with native word-level timestamps."""
        key = _cache_key if _cache_key is not None else self._cache_key(book_id, chapter_id, sentence, voice)
        cached = self.get_cached(key)
        if cached is not None:
            return cached

        model = self.load()
        with self._synth_lock:
            cached = self.get_cached(key)
            if cached is not None:
                return cached

            sample_rate = 24000
            words: list[dict[str, Any]] = []
            if not any(ch.isalnum() for ch in sentence.text):
                samples = np.zeros(int(sample_rate * 0.2), dtype=np.float32)
            else:
                voice_arg = self._get_voice(model, voice)
                audio, info = model.generate(
                    sentence.text,
                    lang=POKKAMODEL_LANG,
                    voice=voice_arg,
                    timestamps=True,
                )
                samples = np.atleast_1d(np.asarray(audio, dtype=np.float32).squeeze())
                if samples.ndim > 1:
                    samples = samples[0]
                words = list((info or {}).get("words") or ())
                # Trim trailing dead silence on incomplete mid-sentence fragments (e.g. page breaks).
                tail_ch = sentence.text.rstrip()[-1:] if sentence.text.rstrip() else ""
                if words and tail_ch not in ".!?…:;\"”’)":
                    last_end = max((float(w.get("end_s", 0.0)) for w in words), default=0.0)
                    if last_end > 0.0:
                        cut = min(len(samples), int((last_end + 0.02) * sample_rate))
                        if 0 < cut < len(samples):
                            samples = samples[:cut]

            duration_sec = float(len(samples)) / float(sample_rate)
            buf = io.BytesIO()
            sf.write(buf, samples, sample_rate, format="WAV", subtype="PCM_16")
            wav_bytes = buf.getvalue()

            timings = _map_word_timings(sentence, words, duration_sec)
            result = SynthesizedSentence(
                cache_key=key,
                book_id=book_id,
                chapter_id=chapter_id,
                sentence_id=sentence.sentence_id,
                voice=voice,
                wav_bytes=wav_bytes,
                timings=timings,
            )
            self._put_cache(result)
            return result

    async def synthesize_sentence_async(
        self,
        book_id: str,
        chapter_id: int,
        sentence: Sentence,
        voice: str = DEFAULT_VOICE,
    ) -> SynthesizedSentence:
        """Async wrapper around synthesize_sentence."""
        key = self._cache_key(book_id, chapter_id, sentence, voice)
        cached = self.get_cached(key)
        if cached is not None:
            return cached
        self._prefetch_epoch += 1
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            self._executor,
            lambda: self.synthesize_sentence(
                book_id,
                chapter_id,
                sentence,
                voice=voice,
                _cache_key=key,
            ),
        )

    def synthesize_stitched(
        self,
        book_id: str,
        chapter_id: int,
        sentence: Sentence,
        next_chapter_id: int,
        next_sentence: Sentence,
        voice: str = DEFAULT_VOICE,
    ) -> tuple[SynthesizedSentence, int]:
        """Synthesize a sentence split across a page break as a single uninterrupted utterance."""
        combined_text = f"{sentence.text.rstrip()} {next_sentence.text.lstrip()}"
        first_count = len(sentence.text.split())
        key = make_cache_key(
            book_id,
            chapter_id,
            sentence.sentence_id,
            voice,
            f"STITCH:{next_chapter_id}:{next_sentence.sentence_id}:{next_sentence.w0}:{combined_text}",
            w0=sentence.w0,
        )
        cached = self.get_cached(key)
        if cached is not None:
            return cached, first_count

        combined_sent = Sentence(
            sentence_id=sentence.sentence_id,
            text=combined_text,
            w0=sentence.w0,
            word_count=first_count + len(next_sentence.text.split()),
        )
        raw_res = self.synthesize_sentence(
            book_id,
            chapter_id,
            combined_sent,
            voice=voice,
            _cache_key=key,
        )
        remapped: list[WordTiming] = []
        for idx, wt in enumerate(raw_res.timings):
            if idx < first_count:
                remapped.append(WordTiming(word_id=sentence.w0 + idx, start_sec=wt.start_sec, end_sec=wt.end_sec))
            else:
                remapped.append(
                    WordTiming(word_id=next_sentence.w0 + (idx - first_count), start_sec=wt.start_sec, end_sec=wt.end_sec)
                )
        raw_res.timings = remapped
        return raw_res, first_count

    async def synthesize_stitched_async(
        self,
        book_id: str,
        chapter_id: int,
        sentence: Sentence,
        next_chapter_id: int,
        next_sentence: Sentence,
        voice: str = DEFAULT_VOICE,
    ) -> tuple[SynthesizedSentence, int]:
        """Async wrapper around synthesize_stitched."""
        self._prefetch_epoch += 1
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            self._executor,
            lambda: self.synthesize_stitched(
                book_id,
                chapter_id,
                sentence,
                next_chapter_id,
                next_sentence,
                voice=voice,
            ),
        )

    def prefetch_stitched(
        self,
        book_id: str,
        chapter_id: int,
        sentence: Sentence,
        next_chapter_id: int,
        next_sentence: Sentence,
        voice: str = DEFAULT_VOICE,
    ) -> None:
        """Schedule background synthesis for a cross-page stitched sentence."""
        combined_text = f"{sentence.text.rstrip()} {next_sentence.text.lstrip()}"
        key = make_cache_key(
            book_id,
            chapter_id,
            sentence.sentence_id,
            voice,
            f"STITCH:{next_chapter_id}:{next_sentence.sentence_id}:{next_sentence.w0}:{combined_text}",
            w0=sentence.w0,
        )
        with self._cache_lock:
            if key in self._cache or key in self._in_flight:
                return
            self._in_flight.add(key)

        epoch = self._prefetch_epoch

        def _worker() -> None:
            try:
                if epoch != self._prefetch_epoch:
                    return
                self.synthesize_stitched(book_id, chapter_id, sentence, next_chapter_id, next_sentence, voice=voice)
            except Exception as exc:
                logger.warning("Stitched prefetch failed for sentence %s: %s", sentence.sentence_id, exc)
            finally:
                with self._cache_lock:
                    self._in_flight.discard(key)

        try:
            self._executor.submit(_worker)
        except RuntimeError:
            with self._cache_lock:
                self._in_flight.discard(key)

    def prefetch_sentence(
        self,
        book_id: str,
        chapter_id: int,
        sentence: Sentence,
        voice: str = DEFAULT_VOICE,
    ) -> None:
        """Schedule background synthesis for the next sentence if not already cached."""
        key = self._cache_key(book_id, chapter_id, sentence, voice)
        with self._cache_lock:
            if key in self._cache or key in self._in_flight:
                return
            self._in_flight.add(key)

        epoch = self._prefetch_epoch

        def _worker() -> None:
            try:
                if epoch != self._prefetch_epoch:
                    return
                self.synthesize_sentence(
                    book_id,
                    chapter_id,
                    sentence,
                    voice=voice,
                    _cache_key=key,
                )
            except Exception as exc:
                logger.warning("Prefetch failed for sentence %s: %s", sentence.sentence_id, exc)
            finally:
                with self._cache_lock:
                    self._in_flight.discard(key)

        try:
            self._executor.submit(_worker)
        except RuntimeError:
            with self._cache_lock:
                self._in_flight.discard(key)

    def shutdown(self) -> None:
        """Stop the TTS worker thread cleanly on application shutdown."""
        self._prefetch_epoch += 1
        self._executor.shutdown(wait=False, cancel_futures=True)
        self._model = None
        self._voice_states.clear()
