"""Minimal async Hardcover.app GraphQL client for linking books and syncing reading progress.

Uses Hardcover's personal Bearer token (https://hardcover.app/settings) over httpx—zero extra dependencies.
Per-book Hardcover links are stored inside ~/.cache/minreader/books/{sha256}/hardcover.json.
"""

from __future__ import annotations

import datetime
import json
import logging
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import httpx

from models import CACHE_BOOKS_DIR, atomic_write_json, is_safe_book_id, read_json_dict

logger = logging.getLogger(__name__)

HARDCOVER_GRAPHQL_URL = "https://api.hardcover.app/v1/graphql"
DEFAULT_HARDCOVER_TOKEN = os.environ.get("MINREADER_HARDCOVER_TOKEN", "")

_hc_client: httpx.AsyncClient | None = None


def _get_hc_client() -> httpx.AsyncClient:
    global _hc_client
    if _hc_client is None or _hc_client.is_closed:
        _hc_client = httpx.AsyncClient(timeout=20.0)
    return _hc_client


async def close_hc_client_async() -> None:
    """Close the shared Hardcover HTTP client cleanly on shutdown."""
    global _hc_client
    if _hc_client is not None and not _hc_client.is_closed:
        await _hc_client.aclose()
    _hc_client = None


def _clean_token(token: str) -> str:
    tok = (token or "").strip()
    if tok.lower().startswith("bearer "):
        tok = tok[7:].strip()
    return tok


def _opt_int(val: Any) -> int | None:
    return int(val) if val is not None else None


def _first_me(data: dict[str, Any]) -> dict[str, Any]:
    me = data.get("me") or []
    if isinstance(me, list):
        return me[0] if me else {}
    return me if isinstance(me, dict) else {}


@dataclass(slots=True)
class HardcoverBook:
    """Linked or matched Hardcover.app book metadata."""

    book_id: int
    title: str
    authors: str = ""
    pages: int | None = None
    slug: str = ""
    edition_id: int | None = None
    user_book_id: int | None = None
    read_id: int | None = None
    progress_pages: int | None = None
    status_id: int | None = None
    cover_url: str = ""

    @property
    def url(self) -> str:
        return f"https://hardcover.app/books/{self.slug}" if self.slug else "https://hardcover.app"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> HardcoverBook:
        return cls(
            book_id=int(data["book_id"]),
            title=str(data.get("title") or ""),
            authors=str(data.get("authors") or ""),
            pages=_opt_int(data.get("pages")),
            slug=str(data.get("slug") or ""),
            edition_id=_opt_int(data.get("edition_id")),
            user_book_id=_opt_int(data.get("user_book_id")),
            read_id=_opt_int(data.get("read_id")),
            progress_pages=_opt_int(data.get("progress_pages")),
            status_id=_opt_int(data.get("status_id")),
            cover_url=str(data.get("cover_url") or ""),
        )


def _link_path(book_sha: str) -> Path:
    return CACHE_BOOKS_DIR / book_sha / "hardcover.json"


def load_hardcover_link(book_sha: str) -> HardcoverBook | None:
    if not is_safe_book_id(book_sha):
        return None
    data = read_json_dict(_link_path(book_sha))
    if data is None:
        return None
    try:
        return HardcoverBook.from_dict(data)
    except Exception:
        return None


def save_hardcover_link(book_sha: str, hc_book: HardcoverBook) -> None:
    if not is_safe_book_id(book_sha):
        return
    atomic_write_json(_link_path(book_sha), hc_book.to_dict(), indent=2)


def delete_hardcover_link(book_sha: str) -> None:
    if not is_safe_book_id(book_sha):
        return
    try:
        _link_path(book_sha).unlink(missing_ok=True)
    except Exception:
        pass


async def _gql(token: str, query: str, variables: dict[str, Any] | None = None) -> dict[str, Any]:
    tok = _clean_token(token)
    if not tok:
        raise RuntimeError("Hardcover API token is not set.")
    headers = {
        "Authorization": f"Bearer {tok}",
        "Content-Type": "application/json",
        "Accept": "application/json",
        "User-Agent": "minReader/0.1 (+https://github.com/danno99/minReader)",
    }
    payload: dict[str, Any] = {"query": query}
    if variables:
        payload["variables"] = variables
    resp = await _get_hc_client().post(HARDCOVER_GRAPHQL_URL, json=payload, headers=headers)
    if resp.is_error:
        detail = (resp.text or "").strip()[:240]
        raise RuntimeError(f"Hardcover HTTP {resp.status_code}: {detail or resp.reason_phrase}")
    body = resp.json()
    if body.get("errors"):
        msg = "; ".join(str(err.get("message") or err) for err in body["errors"])
        raise RuntimeError(f"Hardcover API error: {msg}")
    return body.get("data") or {}


async def _mutate(token: str, query: str, variables: dict[str, Any], key: str) -> dict[str, Any]:
    res = (await _gql(token, query, variables)).get(key) or {}
    if res.get("error"):
        raise RuntimeError(f"Hardcover: {res['error']}")
    return res


async def verify_token_async(token: str) -> str:
    """Verify the Hardcover API token and return the authenticated username."""
    me = _first_me(await _gql(token, "query { me { id username } }"))
    if not me.get("username"):
        raise RuntimeError("Could not verify Hardcover token.")
    return str(me["username"])


async def search_books_async(token: str, query: str, limit: int = 8) -> list[HardcoverBook]:
    """Search Hardcover books via Hardcover's native search() query (Typesense-backed)."""
    q = (query or "").strip()
    if not q:
        return []
    gql = """
    query SearchBooks($q: String!, $limit: Int!) {
      search(query: $q, query_type: "Book", per_page: $limit, page: 1) {
        results
      }
    }
    """
    data = await _gql(token, gql, {"q": q, "limit": limit})
    raw_results = (data.get("search") or {}).get("results") or {}
    if isinstance(raw_results, str):
        raw_results = json.loads(raw_results)
    results: list[HardcoverBook] = []
    for hit in raw_results.get("hits") or []:
        doc = (hit or {}).get("document") or hit or {}
        if not doc.get("id"):
            continue
        author_names = doc.get("author_names") or []
        authors = ", ".join(str(a) for a in author_names[:2] if a) if isinstance(author_names, list) else ""
        ed_id = doc.get("default_physical_edition_id") or doc.get("default_ebook_edition_id")
        raw_img = doc.get("image") or doc.get("cached_image")
        cover_url = str(raw_img.get("url") or "") if isinstance(raw_img, dict) else (str(raw_img) if isinstance(raw_img, str) else "")
        results.append(
            HardcoverBook(
                book_id=int(doc["id"]),
                title=str(doc.get("title") or ""),
                authors=authors,
                pages=int(doc["pages"]) if doc.get("pages") else None,
                slug=str(doc.get("slug") or ""),
                edition_id=int(ed_id) if ed_id else None,
                cover_url=cover_url,
            )
        )
    return results


async def fetch_user_book_state_async(token: str, hc_book: HardcoverBook) -> HardcoverBook:
    """Refresh user_book_id, latest read_id, status_id, progress_pages, and cover_url from Hardcover."""
    gql = """
    query GetUserBook($bookId: Int!) {
      me {
        user_books(where: { book_id: { _eq: $bookId } }, limit: 1) {
          id
          status_id
          edition_id
          book {
            image {
              url
            }
          }
          user_book_reads(limit: 1, order_by: { id: desc }) {
            id
            progress_pages
            finished_at
          }
        }
      }
    }
    """
    me = _first_me(await _gql(token, gql, {"bookId": hc_book.book_id}))
    ubs = me.get("user_books") or []
    if not ubs:
        hc_book.user_book_id = None
        hc_book.read_id = None
        hc_book.status_id = None
        hc_book.progress_pages = None
        return hc_book
    ub = ubs[0]
    hc_book.user_book_id = int(ub["id"])
    hc_book.status_id = _opt_int(ub.get("status_id"))
    if ub.get("edition_id"):
        hc_book.edition_id = int(ub["edition_id"])
    img_url = (((ub.get("book") or {}).get("image") or {}).get("url") or "")
    if img_url:
        hc_book.cover_url = str(img_url)
    reads = ub.get("user_book_reads") or []
    if reads:
        r = reads[0]
        hc_book.read_id = int(r["id"])
        hc_book.progress_pages = _opt_int(r.get("progress_pages"))
    else:
        hc_book.read_id = None
        hc_book.progress_pages = None
    return hc_book


def map_progress_to_hc_page(current_idx: int, total_chapters: int, hc_pages: int | None) -> tuple[int, int]:
    """Map 0-based reader position to Hardcover page number and percentage (0–100)."""
    total = max(1, total_chapters)
    ratio = min(1.0, max(0.0, (current_idx + 1) / total))
    pct = round(ratio * 100)
    if hc_pages and hc_pages > 0:
        hc_page = max(1, min(hc_pages, round(ratio * hc_pages)))
    else:
        hc_page = current_idx + 1
    return hc_page, pct


def map_hc_page_to_chapter_idx(hc_page: int, hc_pages: int | None, total_chapters: int) -> int:
    """Map a Hardcover page number back to a 0-based chapter/page index in minReader."""
    total = max(1, total_chapters)
    if hc_pages and hc_pages > 0:
        ratio = min(1.0, max(0.0, hc_page / hc_pages))
        return max(0, min(total - 1, round(ratio * total) - 1))
    return max(0, min(total - 1, hc_page - 1))


async def sync_progress_async(
    token: str,
    hc_book: HardcoverBook,
    current_idx: int,
    total_chapters: int,
    mark_finished: bool = False,
    force_refresh: bool = False,
) -> tuple[HardcoverBook, int, int]:
    """Sync reading progress to Hardcover (creates/updates user_book and user_book_read)."""
    if force_refresh or hc_book.user_book_id is None or hc_book.read_id is None:
        hc_book = await fetch_user_book_state_async(token, hc_book)
    hc_page, pct = map_progress_to_hc_page(current_idx, total_chapters, hc_book.pages)
    if mark_finished:
        pct = 100
        if hc_book.pages:
            hc_page = hc_book.pages

    target_status = 3 if mark_finished else 2  # 2 = Currently Reading, 3 = Read
    today = datetime.date.today().isoformat()

    # Ensure user_book exists and has the right status.
    if hc_book.user_book_id is None:
        ins_ub = """
        mutation InsertUserBook($bookId: Int!, $statusId: Int!, $editionId: Int) {
          insert_user_book(
            object: { book_id: $bookId, status_id: $statusId, edition_id: $editionId }
          ) { id error }
        }
        """
        ub_res = await _mutate(
            token,
            ins_ub,
            {"bookId": hc_book.book_id, "statusId": target_status, "editionId": hc_book.edition_id},
            "insert_user_book",
        )
        inserted_id = int(ub_res["id"]) if ub_res.get("id") else None
        if inserted_id is not None:
            hc_book.user_book_id = inserted_id
        hc_book.status_id = target_status
        hc_book = await fetch_user_book_state_async(token, hc_book)
        if hc_book.user_book_id is None and inserted_id is not None:
            hc_book.user_book_id = inserted_id
            hc_book.status_id = target_status
    elif hc_book.status_id != target_status:
        upd_ub = """
        mutation UpdateUserBook($id: Int!, $statusId: Int!) {
          update_user_book(id: $id, object: { status_id: $statusId }) { id error }
        }
        """
        await _mutate(token, upd_ub, {"id": hc_book.user_book_id, "statusId": target_status}, "update_user_book")
        hc_book.status_id = target_status
        # Re-fetch active read_id because changing status on Hardcover can create a new user_book_read.
        hc_book = await fetch_user_book_state_async(token, hc_book)

    if hc_book.user_book_id is None:
        raise RuntimeError("Hardcover did not return a user_book ID.")

    # Create or update the reading session progress.
    if hc_book.read_id is not None:
        upd_read = """
        mutation UpdateRead($id: Int!, $pages: Int!, $finishedAt: date) {
          update_user_book_read(
            id: $id
            object: { progress_pages: $pages, finished_at: $finishedAt }
          ) { id error }
        }
        """
        await _mutate(
            token,
            upd_read,
            {"id": hc_book.read_id, "pages": hc_page, "finishedAt": today if mark_finished else None},
            "update_user_book_read",
        )
    else:
        ins_read = """
        mutation InsertRead($userBookId: Int!, $pages: Int!, $editionId: Int, $startedAt: date, $finishedAt: date) {
          insert_user_book_read(
            user_book_id: $userBookId
            user_book_read: {
              edition_id: $editionId
              progress_pages: $pages
              started_at: $startedAt
              finished_at: $finishedAt
            }
          ) { id error }
        }
        """
        r_res = await _mutate(
            token,
            ins_read,
            {
                "userBookId": hc_book.user_book_id,
                "pages": hc_page,
                "editionId": hc_book.edition_id,
                "startedAt": today,
                "finishedAt": today if mark_finished else None,
            },
            "insert_user_book_read",
        )
        if r_res.get("id"):
            hc_book.read_id = int(r_res["id"])

    hc_book.progress_pages = hc_page
    return hc_book, hc_page, pct
