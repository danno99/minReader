"""Kyutai Pocket TTS engine wrapper, word-level timing estimation, and in-memory LRU audio cache."""

from __future__ import annotations

import asyncio
import hashlib
import io
import logging
import os
import re
import threading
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
    from pocket_tts import TTSModel

logger = logging.getLogger(__name__)

CUSTOM_VOICES_DIR = Path(
    os.environ.get("MINREADER_VOICES_DIR", str(CACHE_ROOT / "voices"))
)
DEFAULT_HF_TOKEN = os.environ.get("HF_TOKEN", "")
BUILTIN_VOICES = (
    "alba",
    "marius",
    "javert",
    "jean",
    "fantine",
    "cosette",
    "eponine",
    "azelma",
)
_BUILTIN_VOICE_SET = frozenset(BUILTIN_VOICES)
DEFAULT_VOICE = "alba"
_CUSTOM_VOICE_EXTS = frozenset({".wav", ".mp3", ".flac", ".ogg", ".safetensors"})

_PUNCT_PAUSE_WEIGHTS = {
    ",": 2.2,
    ";": 2.8,
    ":": 2.5,
    "—": 2.5,
    "–": 2.0,
    ".": 3.2,
    "!": 3.2,
    "?": 3.4,
    "…": 3.5,
}
_STRIP_PUNCT_RE = re.compile(r"^[^\w]+|[^\w]+$")
_VOWEL_GROUP_RE = re.compile(r"[aeiouy]+")
_SPACED_DASH_RE = re.compile(r"\s+--?\s+")
_EMPTY_PARENS_RE = re.compile(r"(?<=\w)\(\)")
_DOTTED_IDENT_RE = re.compile(r"(?<=[A-Za-z_])\.(?=[A-Za-z_])")


def _prepare_spoken_text(text: str) -> str:
    """Normalize punctuation for natural TTS prosody without altering displayed text."""
    out = _SPACED_DASH_RE.sub(" — ", text)
    out = _EMPTY_PARENS_RE.sub("", out)
    out = _DOTTED_IDENT_RE.sub(" dot ", out)
    return out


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
    """Verify a Hugging Face token and check access to gated kyutai/pocket-tts voice-cloning weights."""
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
            "https://huggingface.co/kyutai/pocket-tts/resolve/main/languages/english/model.safetensors",
            headers=headers,
            follow_redirects=False,
        )
        if gate.status_code in (200, 302, 307):
            return username, True
        if gate.status_code == 403:
            return username, False
        return username, None


class TTSEngine:
    """Thread-safe Kyutai Pocket TTS engine with voice-state caching, prefetching, and LRU audio cache."""

    def __init__(
        self,
        voices_dir: Path = CUSTOM_VOICES_DIR,
        max_cache_items: int = 128,
        max_voice_states: int = 8,
    ) -> None:
        self.voices_dir = voices_dir
        self.max_cache_items = max_cache_items
        self.max_voice_states = max_voice_states
        self._model: TTSModel | None = None
        self._load_lock = threading.Lock()
        self._synth_lock = threading.Lock()
        self._cache_lock = threading.Lock()
        self._cache: OrderedDict[str, SynthesizedSentence] = OrderedDict()
        self._in_flight: set[str] = set()
        self._prefetch_epoch = 0
        self._voice_states: OrderedDict[str, Any] = OrderedDict()
        self._custom_voice_paths: dict[str, Path] = {}
        self._hf_token: str = DEFAULT_HF_TOKEN.strip()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="pocket-tts")

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def set_hf_token(self, token: str) -> None:
        """Apply a Hugging Face token for gated voice-cloning weights and reload model on next use if changed."""
        tok = (token or "").strip()
        if tok == self._hf_token:
            return
        self._hf_token = tok
        if tok:
            os.environ["HF_TOKEN"] = tok
        else:
            os.environ.pop("HF_TOKEN", None)
        with self._synth_lock, self._load_lock:
            self._model = None
            self._voice_states.clear()

    def load(self) -> TTSModel:
        if self._model is not None:
            return self._model
        with self._load_lock:
            if self._model is None:
                from pocket_tts import TTSModel

                logger.info("Loading Kyutai Pocket TTS model…")
                self._model = TTSModel.load_model()
                logger.info(
                    "Pocket TTS loaded (sample_rate=%s)",
                    getattr(self._model, "sample_rate", "unknown"),
                )
        return self._model

    def warmup(self, voice: str = DEFAULT_VOICE) -> None:
        """Pre-load the Pocket TTS model and voice state so the first playback starts immediately."""
        model = self.load()
        with self._synth_lock:
            self._get_voice_state(model, voice)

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
        """Return available built-in + custom voice names immediately without blocking on model load."""
        custom = self._scan_custom_voices()
        merged = list(BUILTIN_VOICES)
        for name in custom:
            if name not in merged:
                merged.append(name)
        return merged

    def _get_voice_state(self, model: TTSModel, voice: str) -> Any:
        name = voice or DEFAULT_VOICE
        if name not in _BUILTIN_VOICE_SET and name not in self._custom_voice_paths:
            self._scan_custom_voices()
        if name in self._custom_voice_paths:
            cache_key = name
            prompt_arg = str(self._custom_voice_paths[name])
        elif name in _BUILTIN_VOICE_SET:
            cache_key = name
            prompt_arg = name
        else:
            cache_key = DEFAULT_VOICE
            prompt_arg = DEFAULT_VOICE
        if cache_key not in self._voice_states:
            logger.info("Loading Pocket TTS voice state: %s", prompt_arg)
            self._voice_states[cache_key] = model.get_state_for_audio_prompt(prompt_arg)
        self._voice_states.move_to_end(cache_key)
        while len(self._voice_states) > self.max_voice_states:
            self._voice_states.popitem(last=False)
        return self._voice_states[cache_key]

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

    def _word_weight(self, word_text: str) -> float:
        """Estimate relative spoken duration weight for a word using syllables + punctuation pauses."""
        clean = _STRIP_PUNCT_RE.sub("", word_text).lower()
        if clean:
            vowels = len(_VOWEL_GROUP_RE.findall(clean))
            base = max(1.0, 0.55 * len(clean) + 1.35 * max(1, vowels))
        else:
            base = 1.0

        pause = 0.0
        for ch in reversed(word_text):
            if ch in _PUNCT_PAUSE_WEIGHTS:
                pause = _PUNCT_PAUSE_WEIGHTS[ch]
                break
            if ch.isalnum():
                break
        return base + pause

    def _compute_word_timings(
        self,
        sentence: Sentence,
        duration_sec: float,
    ) -> list[WordTiming]:
        """Compute monotonic, contiguous word timestamps summing to exact audio duration."""
        tokens = sentence.text.split()
        if not tokens:
            return []

        weights = [self._word_weight(tok) for tok in tokens]
        total_weight = sum(weights) or float(len(tokens))

        timings: list[WordTiming] = []
        cursor = 0.0
        last_idx = len(tokens) - 1
        for idx, weight in enumerate(weights):
            end = duration_sec if idx == last_idx else cursor + duration_sec * (weight / total_weight)
            timings.append(WordTiming(word_id=sentence.w0 + idx, start_sec=cursor, end_sec=end))
            cursor = end

        return timings

    @staticmethod
    def _spoken_and_key(book_id: str, chapter_id: int, sentence: Sentence, voice: str) -> tuple[str, str]:
        spoken = _prepare_spoken_text(sentence.text)
        key = make_cache_key(book_id, chapter_id, sentence.sentence_id, voice, spoken, w0=sentence.w0)
        return spoken, key

    def synthesize_sentence(
        self,
        book_id: str,
        chapter_id: int,
        sentence: Sentence,
        voice: str = DEFAULT_VOICE,
        *,
        _spoken_text: str | None = None,
        _cache_key: str | None = None,
    ) -> SynthesizedSentence:
        """Synthesize a single sentence at 1.0x (speed is applied via browser playbackRate)."""
        if _spoken_text is not None and _cache_key is not None:
            spoken_text, key = _spoken_text, _cache_key
        else:
            spoken_text, key = self._spoken_and_key(book_id, chapter_id, sentence, voice)
        cached = self.get_cached(key)
        if cached is not None:
            return cached

        model = self.load()
        with self._synth_lock:
            cached = self.get_cached(key)
            if cached is not None:
                return cached

            sample_rate = int(getattr(model, "sample_rate", 24000))
            if not any(ch.isalnum() for ch in spoken_text):
                samples = np.zeros(int(sample_rate * 0.2), dtype=np.float32)
            else:
                v_state = self._get_voice_state(model, voice)
                audio = model.generate_audio(v_state, spoken_text)
                if hasattr(audio, "detach"):
                    audio = audio.detach().cpu().numpy()
                samples = np.atleast_1d(np.asarray(audio, dtype=np.float32).squeeze())
                if samples.ndim > 1:
                    samples = samples[0]

            duration_sec = float(len(samples)) / float(sample_rate) if sample_rate > 0 else 0.0
            buf = io.BytesIO()
            sf.write(buf, samples, sample_rate, format="WAV", subtype="PCM_16")
            wav_bytes = buf.getvalue()

            timings = self._compute_word_timings(sentence, duration_sec)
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
        spoken_text, key = self._spoken_and_key(book_id, chapter_id, sentence, voice)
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
                _spoken_text=spoken_text,
                _cache_key=key,
            ),
        )

    def prefetch_sentence(
        self,
        book_id: str,
        chapter_id: int,
        sentence: Sentence,
        voice: str = DEFAULT_VOICE,
    ) -> None:
        """Schedule background synthesis for the next sentence if not already cached."""
        spoken_text, key = self._spoken_and_key(book_id, chapter_id, sentence, voice)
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
                    _spoken_text=spoken_text,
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
