"""Core data models for minReader (PDF & EPUB Read-Along Web App)."""

from __future__ import annotations

import json
import os
import re
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

_PAGE_MEDIA_RE = re.compile(r"-p(\d+)-")

CACHE_ROOT = Path(
    os.environ.get("MINREADER_DATA_DIR", str(Path.home() / ".cache" / "minreader"))
)
CACHE_BOOKS_DIR = Path(
    os.environ.get("MINREADER_CACHE_DIR", str(CACHE_ROOT / "books"))
)


def is_safe_book_id(book_id: str) -> bool:
    """Return True if book_id is a non-empty single path segment safe to join under CACHE_BOOKS_DIR."""
    return (
        bool(book_id)
        and book_id not in (".", "..")
        and "/" not in book_id
        and "\\" not in book_id
        and ".." not in book_id
    )


def atomic_write_bytes(path: Path, data: bytes) -> None:
    """Atomically write bytes to path via a unique temporary sibling file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        tmp.write_bytes(data)
        tmp.replace(path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def atomic_write_json(path: Path, data: dict[str, Any], *, indent: int | None = None) -> None:
    """Atomically write a JSON object to path via a unique temporary sibling file."""
    text = (
        json.dumps(data, ensure_ascii=False, indent=indent)
        if indent is not None
        else json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    )
    atomic_write_bytes(path, text.encode("utf-8"))


def read_json_dict(path: Path) -> dict[str, Any] | None:
    """Read and parse a JSON object file, returning None if missing, invalid, or non-dict."""
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


@dataclass(slots=True)
class Sentence:
    """A sentence belonging to a chapter, with its contiguous word-ID range [w0, w1)."""

    sentence_id: int
    text: str
    w0: int = 0
    word_count: int = 0

    @property
    def w1(self) -> int:
        return self.w0 + self.word_count


@dataclass(slots=True)
class MediaItem:
    """An extracted image or picture from a PDF or EPUB (lazy-backed by disk when cached)."""

    media_id: str
    mime_type: str
    _data: bytes = b""
    disk_path: Path | None = None

    def __init__(
        self,
        media_id: str,
        mime_type: str,
        data: bytes = b"",
        disk_path: Path | None = None,
    ) -> None:
        self.media_id = media_id
        self.mime_type = mime_type
        self._data = data
        self.disk_path = disk_path

    @property
    def data(self) -> bytes:
        if not self._data and self.disk_path is not None and self.disk_path.exists():
            return self.disk_path.read_bytes()
        return self._data

    @property
    def extension(self) -> str:
        sub = self.mime_type.split("/")[-1].lower()
        return {"jpeg": "jpg", "svg+xml": "svg"}.get(sub, sub or "png")

    def to_dict(self, media_dir: Path) -> dict[str, Any]:
        file_name = f"{self.media_id}.{self.extension}"
        dest = media_dir / file_name
        if self.disk_path != dest:
            if not dest.exists():
                atomic_write_bytes(dest, self.data)
            self.disk_path = dest
            self._data = b""
        return {
            "media_id": self.media_id,
            "mime_type": self.mime_type,
            "file_name": file_name,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any], media_dir: Path) -> MediaItem:
        return cls(
            media_id=str(d["media_id"]),
            mime_type=str(d["mime_type"]),
            disk_path=media_dir / str(d["file_name"]),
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
    parse_source: str = ""

    @property
    def word_count(self) -> int:
        return self.sentences[-1].w1 if self.sentences else 0

    def find_sentence_for_word(self, word_id: int) -> int | None:
        lo, hi = 0, len(self.sentences) - 1
        while lo <= hi:
            mid = (lo + hi) >> 1
            sent = self.sentences[mid]
            if word_id < sent.w0:
                hi = mid - 1
            elif word_id >= sent.w1:
                lo = mid + 1
            else:
                return sent.sentence_id
        return None

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "chapter_id": self.chapter_id,
            "title": self.title,
        }
        if self.sentences:
            d["sentences"] = [s.text for s in self.sentences]
        if not self.is_parsed:
            d["is_parsed"] = False
        if self.group_title:
            d["group_title"] = self.group_title
        if self.rendered_html:
            d["rendered_html"] = self.rendered_html
        if self.parse_source:
            d["parse_source"] = self.parse_source
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Chapter:
        sentences: list[Sentence] = []
        w0 = 0
        for sid, raw in enumerate(d.get("sentences", [])):
            if not isinstance(raw, str):
                raise ValueError("Incompatible cached sentence format")
            wc = len(raw.split())
            sentences.append(Sentence(sentence_id=sid, text=raw, w0=w0, word_count=wc))
            w0 += wc
        return cls(
            chapter_id=int(d["chapter_id"]),
            title=str(d["title"]),
            sentences=sentences,
            is_parsed=bool(d.get("is_parsed", True)),
            group_title=str(d.get("group_title", "")),
            rendered_html=str(d.get("rendered_html", "")),
            parse_source=str(d.get("parse_source", "")),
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
    _page_media_index: dict[int, set[str]] = field(default_factory=dict, repr=False, compare=False)

    def add_page_media(self, page_idx: int, item: MediaItem) -> None:
        """Register a media item for a 0-based PDF page and keep the page-media index in sync."""
        self.media[item.media_id] = item
        self._page_media_index.setdefault(page_idx, set()).add(item.media_id)

    def clear_page_media(self, page_idx: int) -> None:
        """Remove all media items belonging to a 0-based PDF page in O(page_media) time."""
        mids = self._page_media_index.pop(page_idx, None)
        if mids:
            for mid in mids:
                self.media.pop(mid, None)

    def get_page_media(self, page_idx: int) -> list[tuple[str, MediaItem]]:
        """Return (media_id, MediaItem) pairs belonging to a 0-based PDF page in O(page_media) time."""
        mids = self._page_media_index.get(page_idx)
        if not mids:
            return []
        return [(mid, self.media[mid]) for mid in mids if mid in self.media]

    def unparsed_skeleton(self, *, pdf_bytes: bytes | None = None) -> Book:
        """Return a fresh Book copy with identical metadata/TOC and all chapters reset to unparsed."""
        return Book(
            book_id=self.book_id,
            title=self.title,
            source_format=self.source_format,
            chapters=[
                Chapter(
                    chapter_id=c.chapter_id,
                    title=c.title,
                    is_parsed=False,
                    group_title=c.group_title,
                )
                for c in self.chapters
            ],
            toc=list(self.toc),
            pdf_bytes=pdf_bytes,
        )

    def to_dict(self, media_dir: Path) -> dict[str, Any]:
        d: dict[str, Any] = {
            "book_id": self.book_id,
            "title": self.title,
            "source_format": self.source_format,
            "chapters": [c.to_dict() for c in self.chapters],
            "media": {k: v.to_dict(media_dir) for k, v in self.media.items()},
        }
        if self.toc:
            d["toc"] = [[lvl, title, page_idx] for lvl, title, page_idx in self.toc]
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any], media_dir: Path) -> Book:
        raw_toc = d.get("toc") or []
        toc = [
            (int(item[0]), str(item[1]), int(item[2]))
            for item in raw_toc
            if isinstance(item, (list, tuple)) and len(item) == 3
        ]
        book_id = str(d["book_id"])
        media = {
            k: MediaItem.from_dict(v, media_dir)
            for k, v in d.get("media", {}).items()
        }
        page_media_index: dict[int, set[str]] = {}
        prefix_head = f"{book_id[:12]}-p" if book_id else ""
        for mid in media:
            if prefix_head and not mid.startswith(prefix_head):
                continue
            m = _PAGE_MEDIA_RE.search(mid)
            if m:
                p_idx = int(m.group(1)) - 1
                if p_idx >= 0:
                    page_media_index.setdefault(p_idx, set()).add(mid)
        return cls(
            book_id=book_id,
            title=str(d["title"]),
            source_format=str(d["source_format"]),
            chapters=[Chapter.from_dict(c) for c in d.get("chapters", [])],
            media=media,
            toc=toc,
            pdf_bytes=None,
            _page_media_index=page_media_index,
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
