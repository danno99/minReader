"""Core data models for minReader (PDF & EPUB Read-Along Web App)."""

from __future__ import annotations

import base64
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

CACHE_ROOT = Path(
    os.environ.get("MINREADER_DATA_DIR", str(Path.home() / ".cache" / "minreader"))
)
CACHE_BOOKS_DIR = Path(
    os.environ.get("MINREADER_CACHE_DIR", str(CACHE_ROOT / "books"))
)


@dataclass(slots=True)
class Word:
    """A single displayable, clickable word within a chapter."""

    word_id: int
    sentence_id: int
    text: str


@dataclass(slots=True)
class Sentence:
    """A sentence belonging to a chapter, composed of indexed words."""

    sentence_id: int
    chapter_id: int
    text: str
    words: list[Word] = field(default_factory=list)
    paragraph_index: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "sentence_id": self.sentence_id,
            "chapter_id": self.chapter_id,
            "text": self.text,
            "w0": self.words[0].word_id if self.words else 0,
            "paragraph_index": self.paragraph_index,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Sentence:
        sid = int(d["sentence_id"])
        text = str(d["text"])
        w0 = int(d.get("w0", 0))
        return cls(
            sentence_id=sid,
            chapter_id=int(d["chapter_id"]),
            text=text,
            words=[Word(word_id=w0 + i, sentence_id=sid, text=tok) for i, tok in enumerate(text.split())],
            paragraph_index=int(d.get("paragraph_index", 0)),
        )


@dataclass(slots=True)
class MediaItem:
    """An extracted image or picture from a PDF or EPUB (lazy-backed by disk when cached)."""

    media_id: str
    mime_type: str
    _data: bytes = b""
    alt: str = ""
    disk_path: Path | None = None

    def __init__(
        self,
        media_id: str,
        mime_type: str,
        data: bytes = b"",
        alt: str = "",
        disk_path: Path | None = None,
    ) -> None:
        self.media_id = media_id
        self.mime_type = mime_type
        self._data = data
        self.alt = alt
        self.disk_path = disk_path

    @property
    def data(self) -> bytes:
        if not self._data and self.disk_path is not None and self.disk_path.exists():
            return self.disk_path.read_bytes()
        return self._data

    def _extension(self) -> str:
        sub = self.mime_type.split("/")[-1].lower()
        return {"jpeg": "jpg", "svg+xml": "svg"}.get(sub, sub or "png")

    def to_dict(self, media_dir: Path | None = None) -> dict[str, Any]:
        if media_dir is not None:
            file_name = f"{self.media_id}.{self._extension()}"
            dest = media_dir / file_name
            if self.disk_path != dest:
                if not dest.exists():
                    media_dir.mkdir(parents=True, exist_ok=True)
                    tmp = dest.with_suffix(dest.suffix + ".tmp")
                    tmp.write_bytes(self.data)
                    tmp.replace(dest)
                self.disk_path = dest
                self._data = b""
            return {
                "media_id": self.media_id,
                "mime_type": self.mime_type,
                "file_name": file_name,
                "alt": self.alt,
            }
        return {
            "media_id": self.media_id,
            "mime_type": self.mime_type,
            "data_b64": base64.b64encode(self.data).decode("ascii"),
            "alt": self.alt,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any], media_dir: Path | None = None) -> MediaItem:
        if "file_name" in d and media_dir is not None:
            return cls(
                media_id=str(d["media_id"]),
                mime_type=str(d["mime_type"]),
                data=b"",
                alt=str(d.get("alt", "")),
                disk_path=media_dir / str(d["file_name"]),
            )
        data = base64.b64decode(d["data_b64"]) if "data_b64" in d else b""
        return cls(
            media_id=str(d["media_id"]),
            mime_type=str(d["mime_type"]),
            data=data,
            alt=str(d.get("alt", "")),
        )


@dataclass(slots=True)
class Chapter:
    """A readable chapter (EPUB) or page within a chapter group (PDF)."""

    chapter_id: int
    title: str
    sentences: list[Sentence] = field(default_factory=list)
    is_parsed: bool = True
    group_title: str = ""
    rendered_html: str = ""

    @property
    def word_count(self) -> int:
        for sent in reversed(self.sentences):
            if sent.words:
                return sent.words[-1].word_id + 1
        return 0

    def get_word(self, word_id: int) -> Word | None:
        lo, hi = 0, len(self.sentences) - 1
        while lo <= hi:
            mid = (lo + hi) >> 1
            words = self.sentences[mid].words
            if not words:
                return None
            if word_id < words[0].word_id:
                hi = mid - 1
            elif word_id > words[-1].word_id:
                lo = mid + 1
            else:
                return words[word_id - words[0].word_id]
        return None

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "chapter_id": self.chapter_id,
            "title": self.title,
        }
        if self.sentences:
            d["sentences"] = [s.to_dict() for s in self.sentences]
        if not self.is_parsed:
            d["is_parsed"] = False
        if self.group_title:
            d["group_title"] = self.group_title
        if self.rendered_html:
            d["rendered_html"] = self.rendered_html
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Chapter:
        return cls(
            chapter_id=int(d["chapter_id"]),
            title=str(d["title"]),
            sentences=[Sentence.from_dict(s) for s in d.get("sentences", [])],
            is_parsed=bool(d.get("is_parsed", True)),
            group_title=str(d.get("group_title", "")),
            rendered_html=str(d.get("rendered_html", "")),
        )


@dataclass(slots=True)
class Book:
    """Normalized representation of a parsed PDF or EPUB document."""

    book_id: str  # Full SHA-256 hex digest of the source file bytes
    title: str
    source_format: str  # "pdf" or "epub"
    chapters: list[Chapter] = field(default_factory=list)
    media: dict[str, MediaItem] = field(default_factory=dict)
    toc: list[tuple[int, str, int]] = field(default_factory=list)  # (level 1..2, title, 0-based page_idx)
    pdf_bytes: bytes | None = None  # In-memory only; never written to cache

    def to_dict(self, media_dir: Path | None = None) -> dict[str, Any]:
        d: dict[str, Any] = {
            "book_id": self.book_id,
            "title": self.title,
            "source_format": self.source_format,
            "chapters": [c.to_dict() for c in self.chapters],
            "media": {k: v.to_dict(media_dir=media_dir) for k, v in self.media.items()},
        }
        if self.toc:
            d["toc"] = [[lvl, title, page_idx] for lvl, title, page_idx in self.toc]
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any], media_dir: Path | None = None) -> Book:
        raw_toc = d.get("toc") or []
        toc = [
            (int(item[0]), str(item[1]), int(item[2]))
            for item in raw_toc
            if isinstance(item, (list, tuple)) and len(item) == 3
        ]
        return cls(
            book_id=str(d["book_id"]),
            title=str(d["title"]),
            source_format=str(d["source_format"]),
            chapters=[Chapter.from_dict(c) for c in d.get("chapters", [])],
            media={
                k: MediaItem.from_dict(v, media_dir=media_dir)
                for k, v in d.get("media", {}).items()
            },
            toc=toc,
            pdf_bytes=None,
        )


@dataclass(slots=True)
class WordTiming:
    """Timing interval for a single word within a synthesized sentence."""

    word_id: int
    start_sec: float
    end_sec: float

    def to_dict(self) -> dict[str, int | float]:
        return {
            "word_id": self.word_id,
            "start_sec": round(self.start_sec, 4),
            "end_sec": round(self.end_sec, 4),
        }
