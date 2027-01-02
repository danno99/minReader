"""Neuphonic NeuTTS Mini engine wrapper, native word-level timestamps, and in-memory LRU audio cache."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import io
import logging
import os
import threading
import warnings
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import httpx
import numpy as np
import soundfile as sf

from models import CACHE_ROOT, Sentence, WordTiming

if TYPE_CHECKING:
    from neutts import NeuTTSMini

logger = logging.getLogger(__name__)

CUSTOM_VOICES_DIR = Path(
    os.environ.get("MINREADER_VOICES_DIR", str(CACHE_ROOT / "voices"))
)
DEFAULT_HF_TOKEN = os.environ.get("HF_TOKEN", "")
BUILTIN_VOICES = (
    "arthur",
    "nora",
    "jonas",
    "lena",
    "javier",
    "valeria",
    "camille",
    "louis",
    "elise",
    "giulia",
    "luca",
    "haruka",
    "ren",
    "minji",
    "junho",
    "rafael",
    "sofia",
    "wei",
    "lin",
    "jun",
)
_BUILTIN_VOICE_SET = frozenset(BUILTIN_VOICES)
DEFAULT_VOICE = "arthur"
DEFAULT_SEED = 42
_CUSTOM_AUDIO_EXTS = frozenset({".wav", ".mp3", ".flac", ".ogg"})
_MAX_REF_AUDIO_SEC = 19.8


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


async def verify_hf_token_async(token: str) -> tuple[str, bool | None]:
    """Verify a Hugging Face token and check access to gated neuphonic/neutts-mini-1 weights."""
    tok = (token or "").strip()
    if not tok:
        raise RuntimeError("Hugging Face token is not set.")
    headers = {"Authorization": f"Bearer {tok}"}
    async with httpx.AsyncClient(timeout=15.0) as client:
        resp = await client.get("https://huggingface.co/api/whoami-v2", headers=headers)
        if resp.status_code == 401:
            raise RuntimeError("Invalid Hugging Face token.")
        resp.raise_for_status()
        username = str((resp.json() or {}).get("name") or "user")

        gate = await client.head(
            "https://huggingface.co/neuphonic/neutts-mini-1/resolve/main/config.json",
            headers=headers,
            follow_redirects=False,
        )
        if gate.status_code in (200, 302, 307):
            return username, True
        if gate.status_code == 403:
            return username, False
        return username, None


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


def _map_written_words_to_timings(
    sentence: Sentence,
    written_words: list[Any],
    duration_sec: float,
) -> list[WordTiming]:
    """Map NeuTTS Mini WrittenWord timestamps directly onto displayed sentence.text.split() tokens."""
    token_spans = _token_char_spans(sentence.text)
    if not token_spans:
        return []

    if not written_words:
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
    n_w = len(written_words)
    cursor = 0.0
    last_idx = len(token_spans) - 1
    for idx, (t_start, t_end) in enumerate(token_spans):
        while w_idx < n_w and written_words[w_idx].char_end <= t_start:
            w_idx += 1
        w_start: float | None = None
        w_end: float | None = None
        scan = w_idx
        while scan < n_w and written_words[scan].char_start < t_end:
            ww = written_words[scan]
            if getattr(ww, "spoken", True):
                s_val = max(cursor, float(ww.start))
                e_val = max(s_val, min(duration_sec, float(ww.end)))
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


def _normalize_and_fade(samples: np.ndarray, sr: int, fade_ms: float = 15.0) -> np.ndarray:
    """Remove DC offset, peak-normalize gently to 0.90, and apply short edge fades."""
    if len(samples) == 0:
        return samples
    out = np.asarray(samples, dtype=np.float32) - float(np.mean(samples))
    peak = float(np.max(np.abs(out)))
    if peak > 1e-4:
        out = out * (0.90 / peak)
    fade_n = min(len(out) // 2, int(sr * fade_ms / 1000.0))
    if fade_n > 1:
        ramp = np.linspace(0.0, 1.0, fade_n, dtype=np.float32)
        out = out.copy()
        out[:fade_n] *= ramp
        out[-fade_n:] *= ramp[::-1]
    return np.ascontiguousarray(out, dtype=np.float32)


def _resample_16k(samples: np.ndarray, sr: int) -> np.ndarray:
    """Linearly resample mono float32 audio to 16 kHz for faster-whisper."""
    if sr == 16000 or len(samples) == 0:
        return np.ascontiguousarray(samples, dtype=np.float32)
    n_out = max(1, round(len(samples) * 16000 / sr))
    return np.ascontiguousarray(
        np.interp(
            np.linspace(0.0, len(samples) - 1, n_out, dtype=np.float64),
            np.arange(len(samples), dtype=np.float64),
            samples,
        ).astype(np.float32),
        dtype=np.float32,
    )


def _load_voice_audio_mono(audio_path: Path, max_sec: float = _MAX_REF_AUDIO_SEC) -> tuple[np.ndarray, int]:
    """Decode a reference clip as normalized mono float32, trim edge silence, and cap at max_sec."""
    samples, sr = sf.read(str(audio_path), dtype="float32", always_2d=False)
    if samples.ndim > 1:
        samples = samples.mean(axis=1)
    if len(samples) > 0:
        samples = np.asarray(samples, dtype=np.float32) - float(np.mean(samples))
        peak = float(np.max(np.abs(samples)))
        if peak > 1e-4:
            active = np.flatnonzero(np.abs(samples) > peak * 0.02)
            if len(active) > 0:
                pad = int(sr * 0.08)
                samples = samples[max(0, int(active[0]) - pad) : min(len(samples), int(active[-1]) + 1 + pad)]
    max_samples = int(sr * max_sec)
    if max_samples > 0 and len(samples) > max_samples:
        samples = samples[:max_samples]
    return _normalize_and_fade(samples, int(sr)), int(sr)


def _prepare_and_transcribe_voice_clip(
    audio_path: Path,
    max_sec: float = _MAX_REF_AUDIO_SEC,
) -> tuple[np.ndarray, int, str]:
    """Normalize, transcribe with word timestamps, trim cleanly at word boundaries (<= max_sec), and save .txt."""
    from faster_whisper import WhisperModel

    logger.info("Transcribing and trimming custom voice clip with faster-whisper: %s", audio_path.name)
    raw_samples, sr = sf.read(str(audio_path), dtype="float32", always_2d=False)
    if raw_samples.ndim > 1:
        raw_samples = raw_samples.mean(axis=1)
    # Scan up to 30s so we can start at the first clean word and stop cleanly at a word boundary <= max_sec.
    scan_limit = int(sr * 30.0)
    if scan_limit > 0 and len(raw_samples) > scan_limit:
        raw_samples = raw_samples[:scan_limit]
    raw_samples = _normalize_and_fade(raw_samples, int(sr), fade_ms=0.0)
    audio_16k = _resample_16k(raw_samples, int(sr))

    whisper = WhisperModel("base", device="cpu", compute_type="int8")
    try:
        segments, _info = whisper.transcribe(audio_16k, beam_size=1, word_timestamps=True)
        seg_list = list(segments)
    finally:
        del whisper

    words: list[tuple[float, float, str]] = []
    for seg in seg_list:
        for w in getattr(seg, "words", None) or ():
            wt = (w.word or "").strip()
            if wt:
                words.append((float(w.start), float(w.end), wt))

    if words:
        first_start = words[0][0]
        picked: list[tuple[float, float, str]] = []
        for ws, we, wt in words:
            if picked and (we - first_start) > max_sec:
                break
            picked.append((ws, we, wt))
        last_end = picked[-1][1]
        pad_s = 0.05
        i0 = max(0, int((first_start - pad_s) * sr))
        i1 = min(len(raw_samples), int((last_end + pad_s) * sr))
        trimmed = _normalize_and_fade(raw_samples[i0:i1], int(sr))
        transcript = " ".join(wt for _ws, _we, wt in picked).strip()
    else:
        transcript = " ".join(seg.text.strip() for seg in seg_list if seg.text.strip()).strip()
        trimmed, sr = _load_voice_audio_mono(audio_path, max_sec=max_sec)

    if not transcript:
        raise RuntimeError(f"Could not transcribe speech from voice clip: {audio_path.name}")
    txt_path = audio_path.with_suffix(".txt")
    txt_path.write_text(transcript + "\n", encoding="utf-8")
    logger.info("Prepared %s (%.1fs, %d chars) -> %s", audio_path.name, len(trimmed) / sr, len(transcript), txt_path.name)
    return trimmed, int(sr), transcript


class TTSEngine:
    """Thread-safe NeuTTS Mini engine with native word timestamps, voice cloning, prefetching, and LRU cache."""

    def __init__(
        self,
        voices_dir: Path = CUSTOM_VOICES_DIR,
        max_cache_items: int = 128,
    ) -> None:
        self.voices_dir = voices_dir
        self.max_cache_items = max_cache_items
        self._model: NeuTTSMini | None = None
        self._load_lock = threading.Lock()
        self._synth_lock = threading.Lock()
        self._cache_lock = threading.Lock()
        self._cache: OrderedDict[str, SynthesizedSentence] = OrderedDict()
        self._in_flight: set[str] = set()
        self._prefetch_epoch = 0
        self._registered_voices: set[str] = set()
        self._custom_voices: dict[str, tuple[Path, str]] = {}
        self._hf_token: str = DEFAULT_HF_TOKEN.strip()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="neutts-mini")

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def set_hf_token(self, token: str) -> None:
        """Apply a Hugging Face token for gated neuphonic/neutts-mini-1 downloads."""
        tok = (token or "").strip()
        if tok == self._hf_token:
            return
        self._hf_token = tok
        if tok:
            os.environ["HF_TOKEN"] = tok
        else:
            os.environ.pop("HF_TOKEN", None)

    def load(self) -> NeuTTSMini:
        if self._model is not None:
            return self._model
        with self._load_lock:
            if self._model is None:
                from neutts import NeuTTSMini

                logger.info("Loading Neuphonic NeuTTS Mini model (seed=%d)…", DEFAULT_SEED)
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    self._model = NeuTTSMini(seed=DEFAULT_SEED)
                for line in buf.getvalue().splitlines():
                    if line.strip():
                        logger.info("%s", line.strip())
                logger.info(
                    "NeuTTS Mini loaded (sample_rate=%s)",
                    getattr(self._model, "sample_rate", 24000),
                )
        return self._model

    def warmup(self, voice: str = DEFAULT_VOICE) -> None:
        """Pre-load the NeuTTS Mini model and register the active voice so playback starts immediately."""
        model = self.load()
        with self._synth_lock:
            self._resolve_speaker(model, voice)

    def warmup_in_background(self, voice: str = DEFAULT_VOICE) -> None:
        """Schedule non-blocking background warm-up of the TTS model and active voice."""
        v = voice or DEFAULT_VOICE
        if self._model is not None and (v in _BUILTIN_VOICE_SET or v in self._registered_voices):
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
        """Scan CUSTOM_VOICES_DIR for cloneable audio clips (.wav/.mp3/.flac/.ogg) and .mtv voice files (prefer .mtv)."""
        found: dict[str, tuple[Path, str]] = {}
        if self.voices_dir.exists():
            for p in sorted(self.voices_dir.iterdir()):
                if not p.is_file():
                    continue
                ext = p.suffix.lower()
                if ext == ".mtv":
                    txt_path = p.with_suffix(".txt")
                    transcript = txt_path.read_text(encoding="utf-8").strip() if txt_path.is_file() else ""
                    found[p.stem] = (p, transcript)
                elif ext in _CUSTOM_AUDIO_EXTS and p.stem not in found:
                    txt_path = p.with_suffix(".txt")
                    transcript = txt_path.read_text(encoding="utf-8").strip() if txt_path.is_file() else ""
                    found[p.stem] = (p, transcript)
        self._custom_voices = found
        return list(found.keys())

    def get_voices(self) -> list[str]:
        """Return available built-in + custom voice names immediately without blocking on model load."""
        custom = self._scan_custom_voices()
        merged = list(BUILTIN_VOICES)
        for name in custom:
            if name not in merged:
                merged.append(name)
        return merged

    def _resolve_speaker(self, model: NeuTTSMini, voice: str) -> str:
        name = voice or DEFAULT_VOICE
        if name in _BUILTIN_VOICE_SET:
            return name
        if name not in self._custom_voices:
            self._scan_custom_voices()
        entry = self._custom_voices.get(name)
        if entry is None:
            return DEFAULT_VOICE
        if name not in self._registered_voices:
            audio_path, transcript = entry
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", UserWarning)
                if audio_path.suffix.lower() == ".mtv":
                    logger.info("Registering NeuTTS Mini saved voice: %s (%s)", name, audio_path.name)
                    model.add_voice(name, str(audio_path), transcript)
                else:
                    mtv_path = audio_path.with_suffix(".mtv")
                    if not transcript:
                        samples, sr, transcript = _prepare_and_transcribe_voice_clip(audio_path)
                        self._custom_voices[name] = (mtv_path, transcript)
                        logger.info(
                            "Registering NeuTTS Mini custom voice: %s (%s, %.1fs -> %s)",
                            name,
                            audio_path.name,
                            len(samples) / sr,
                            mtv_path.name,
                        )
                        model.add_voice(name, (samples, sr), transcript, save_as=str(mtv_path))
                    else:
                        samples, sr = _load_voice_audio_mono(audio_path)
                        logger.info(
                            "Registering NeuTTS Mini custom voice: %s (%s, %.1fs)",
                            name,
                            audio_path.name,
                            len(samples) / sr,
                        )
                        model.add_voice(name, (samples, sr), transcript)
            for w in caught:
                logger.warning("NeuTTS Mini voice '%s': %s", name, w.message)
            self._registered_voices.add(name)
        return name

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

            sample_rate = int(getattr(model, "sample_rate", 24000))
            written_words: list[Any] = []
            if not any(ch.isalnum() for ch in sentence.text):
                samples = np.zeros(int(sample_rate * 0.2), dtype=np.float32)
            else:
                speaker = self._resolve_speaker(model, voice)
                audio, written_words = model.infer_with_words(sentence.text, speaker=speaker, as_written=True)
                samples = np.atleast_1d(np.asarray(audio, dtype=np.float32).squeeze())
                if samples.ndim > 1:
                    samples = samples[0]
                # Trim trailing dead silence on incomplete mid-sentence fragments (e.g. page breaks).
                tail_ch = sentence.text.rstrip()[-1:] if sentence.text.rstrip() else ""
                if written_words and tail_ch not in ".!?…:;\"”’)":
                    last_end = max(
                        (float(w.end) for w in written_words if getattr(w, "spoken", True)),
                        default=0.0,
                    )
                    if last_end > 0.0:
                        cut = min(len(samples), int((last_end + 0.02) * sample_rate))
                        if cut > 0 and cut < len(samples):
                            samples = samples[:cut]

            duration_sec = float(len(samples)) / float(sample_rate) if sample_rate > 0 else 0.0
            buf = io.BytesIO()
            sf.write(buf, samples, sample_rate, format="WAV", subtype="PCM_16")
            wav_bytes = buf.getvalue()

            timings = _map_written_words_to_timings(sentence, list(written_words or ()), duration_sec)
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
        # Re-map the second half's word_ids to next_sentence's word IDs on the next page.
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
        """Stop the TTS worker thread and release NeuTTS Mini resources cleanly on shutdown."""
        self._prefetch_epoch += 1
        self._executor.shutdown(wait=False, cancel_futures=True)
        model = self._model
        self._model = None
        if model is not None and hasattr(model, "close"):
            try:
                model.close()
            except Exception:
                pass
