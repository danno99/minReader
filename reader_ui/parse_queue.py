"""Priority PDF parse queue, background preemption, and header status strip."""

from __future__ import annotations

import asyncio
import heapq
import logging
import time

from nicegui import ui

from config import LLM_PARALLEL
from models import Book
from parser import parse_pdf_page_async
from routes import register_media_items
from storage import get_page_media_snapshot, has_pdf_source

logger = logging.getLogger(__name__)


class ParseQueueMixin:
    """Manages priority-ordered PDF page parsing, preemption, and header queue telemetry."""

    def _queue_priority_key(self, page_idx: int) -> tuple[int, int, int]:
        anchor = self.state.chapter_idx
        if page_idx == anchor:
            return (0, 0, 0)
        priority_pages: set[int] = getattr(self, "priority_structured_pages", set())
        if page_idx in self.page_waiters and page_idx not in priority_pages:
            return (0, 1, abs(page_idx - anchor))
        # Immediate visible viewport window (next 2 pages below current) parses ahead of background TOC/Index.
        if 0 < (page_idx - anchor) <= 2:
            return (0, 2 + (page_idx - anchor), page_idx)
        if page_idx in priority_pages:
            return (1, 0 if page_idx in self.page_waiters else 1, page_idx)
        return (2, abs(page_idx - anchor), 0 if page_idx >= anchor else 1)

    def _set_priority_structured_pages(self, book: Book, pages: list[int]) -> None:
        """Prioritize discovered TOC, Index, and Glossary pages ahead of normal background pages."""
        if self.state.book is not book or book.source_format != "pdf":
            return
        self.priority_structured_pages = {p for p in pages if 0 <= p < len(book.chapters)}
        self._queue_heap = []
        self._queue_heap_anchor = None
        for p in pages:
            if 0 <= p < len(book.chapters) and not book.chapters[p].is_parsed and p not in self.active_workers:
                self._enqueue_page(p)
        self._pump_queue(book)

    def _enqueue_page(self, page_idx: int) -> None:
        if page_idx in self.pending_pages:
            return
        self.pending_pages.add(page_idx)
        heap = getattr(self, "_queue_heap", None)
        if heap is not None and getattr(self, "_queue_heap_anchor", None) == self.state.chapter_idx:
            tier, dist, side = self._queue_priority_key(page_idx)
            heapq.heappush(heap, (tier, dist, side, page_idx))

    def _pop_next_pending(self) -> int | None:
        """Pop the highest-priority pending page in O(log n) amortized time using a lazy priority heap."""
        if not self.pending_pages:
            return None
        anchor = self.state.chapter_idx
        heap: list[tuple[int, int, int, int]] | None = getattr(self, "_queue_heap", None)
        if heap is None or getattr(self, "_queue_heap_anchor", None) != anchor or not heap:
            heap = [(*self._queue_priority_key(p), p) for p in self.pending_pages]
            heapq.heapify(heap)
            self._queue_heap = heap
            self._queue_heap_anchor = anchor
        while heap:
            _tier, _dist, _side, p = heapq.heappop(heap)
            if p in self.pending_pages:
                self.pending_pages.discard(p)
                return p
        return None

    def _set_llm_busy(self, delta: int) -> None:
        self.inflight_llm_count = max(0, self.inflight_llm_count + delta)
        try:
            self.header_spinner.set_visibility(self.inflight_llm_count > 0 and not self.header_queue_bar.visible)
        except Exception:
            pass

    def _resolve_waiters(self, page_idx: int, exc: BaseException | None = None) -> None:
        for fut in self.page_waiters.pop(page_idx, ()):
            if not fut.done():
                if isinstance(exc, asyncio.CancelledError):
                    fut.cancel()
                elif exc is not None:
                    fut.set_exception(exc)
                else:
                    fut.set_result(page_idx)

    def _cancel_parse_tasks(self) -> None:
        self.pending_pages.clear()
        self.force_vision_pages.clear()
        self.priority_structured_pages = set()
        self._queue_heap = []
        self._queue_heap_anchor = None
        boot_task = getattr(self, "_bootstrap_task", None)
        if boot_task is not None and not boot_task.done():
            boot_task.cancel()
        self._bootstrap_task = None
        for task in list(self.active_workers.values()):
            if not task.done():
                task.cancel()
        self.active_workers.clear()
        for p_idx in list(self.page_waiters.keys()):
            self._resolve_waiters(p_idx, asyncio.CancelledError())
        try:
            self._update_header_status(force=True)
        except Exception:
            pass

    async def _preempt_background_pages(self, exclude: int | None = None) -> None:
        """Cancel in-flight speculative pages (no active waiters) and re-queue them so urgent work runs first."""
        cancelled: list[tuple[int, asyncio.Task]] = []
        self._preempting = True
        try:
            for p_idx, task in list(self.active_workers.items()):
                if task.done():
                    self.active_workers.pop(p_idx, None)
                    continue
                if p_idx != exclude and p_idx not in self.page_waiters:
                    task.cancel()
                    self._enqueue_page(p_idx)
                    cancelled.append((p_idx, task))
            if cancelled:
                await asyncio.gather(*(t for _, t in cancelled), return_exceptions=True)
                # Explicitly remove cancelled workers even if cancelled before their coroutine body started.
                for p_idx, task in cancelled:
                    if self.active_workers.get(p_idx) is task:
                        self.active_workers.pop(p_idx, None)
        finally:
            self._preempting = False

    async def toggle_parse_pause(self) -> None:
        self.parse_paused = not self.parse_paused
        if self.parse_paused:
            boot_task = getattr(self, "_bootstrap_task", None)
            if boot_task is not None and not boot_task.done():
                boot_task.cancel()
            self._bootstrap_task = None
            await self._preempt_background_pages()
        else:
            if (
                self.state.book.source_format == "pdf"
                and has_pdf_source(self.state.book)
                and getattr(self, "_bootstrap_task", None) is None
                and getattr(self, "_bootstrap_done_book_id", None) != self.state.book.book_id
                and hasattr(self, "_bootstrap_structured_pages_bg")
            ):
                self._bootstrap_task = asyncio.create_task(self._bootstrap_structured_pages_bg(self.state.book))
            if self.state.book.source_format == "pdf" and self.state.background_parse and not self.pending_pages:
                self._enqueue_full_book(self.state.book)
            else:
                self._pump_queue(self.state.book)
        self._update_header_status(force=True)

    def _pump_queue(self, book: Book) -> None:
        """Fill free LLM_PARALLEL slots with whichever queued pages are closest to state.chapter_idx."""
        if getattr(self, "_preempting", False):
            return
        if self.state.book is not book or book.source_format != "pdf" or not has_pdf_source(book):
            return
        for p_idx, task in list(self.active_workers.items()):
            if task.done():
                self.active_workers.pop(p_idx, None)
        while self.lookup_inflight == 0 and len(self.active_workers) < LLM_PARALLEL and self.pending_pages:
            if self.parse_paused:
                # Iterate the tiny page_waiters dict (0–1 entries) instead of scanning all pending_pages.
                urgent = [p for p in self.page_waiters if p in self.pending_pages]
                if not urgent:
                    break
                next_page = min(urgent, key=self._queue_priority_key)
                self.pending_pages.discard(next_page)
            else:
                next_page = self._pop_next_pending()
                if next_page is None:
                    break
            if not (0 <= next_page < len(book.chapters)) or book.chapters[next_page].is_parsed:
                self._resolve_waiters(next_page)
                continue
            if next_page in self.active_workers:
                continue
            self.active_workers[next_page] = asyncio.create_task(self._run_page_worker(book, next_page))
        try:
            self._update_header_status(force=not (self.active_workers or self.pending_pages))
        except Exception:
            pass

    def _schedule_batch(self, book: Book, start_idx: int) -> None:
        """Enqueue an LLM_PARALLEL-sized batch into the priority queue and pump workers."""
        if book.source_format != "pdf" or not (0 <= start_idx < len(book.chapters)):
            return
        for i in range(start_idx, min(len(book.chapters), start_idx + LLM_PARALLEL)):
            if not book.chapters[i].is_parsed and i not in self.active_workers:
                self._enqueue_page(i)
        self._pump_queue(book)

    def _enqueue_full_book(self, book: Book) -> None:
        """Enqueue all unparsed PDF pages into the priority queue and pump workers."""
        if book.source_format != "pdf":
            return
        for i, ch in enumerate(book.chapters):
            if not ch.is_parsed and i not in self.active_workers:
                self._enqueue_page(i)
        self._pump_queue(book)

    async def _run_page_worker(self, book: Book, page_idx: int) -> None:
        self._set_llm_busy(1)
        err: BaseException | None = None
        force_vision = page_idx in self.force_vision_pages
        try:
            await parse_pdf_page_async(
                book,
                page_idx,
                target_language=self.state.target_language,
                llm_config=self.state.llm_config,
                use_text_layer=self.state.smart_hybrid and not force_vision,
            )
            new_media = await asyncio.to_thread(get_page_media_snapshot, book, page_idx)
            if new_media:
                register_media_items(new_media)
            if self.state.book is book:
                self._refresh_toc_parsed_state(book, page_idx)
                if self.state.continuous_scroll and 0 <= page_idx < len(book.chapters):
                    self.js(f"window.minReader.notifyPageParsed({page_idx});")
        except asyncio.CancelledError:
            err = asyncio.CancelledError()
            raise
        except Exception as exc:
            err = exc
            logger.warning("Page %d parse failed: %s", page_idx + 1, exc)
            if self.state.book is book:
                self.js(f"window.minReader.notifyPageFailed({page_idx});")
        finally:
            self.force_vision_pages.discard(page_idx)
            self._set_llm_busy(-1)
            if self.active_workers.get(page_idx) is asyncio.current_task():
                self.active_workers.pop(page_idx, None)
            if self.state.book is book:
                self._resolve_waiters(page_idx, err)
                self._pump_queue(book)
            else:
                try:
                    self._update_header_status()
                except Exception:
                    pass

    async def _parse_page(self, book: Book, page_idx: int) -> None:
        """Enqueue a batch starting at page_idx and await only page_idx itself."""
        if not (0 <= page_idx < len(book.chapters)) or book.chapters[page_idx].is_parsed:
            return
        loop = asyncio.get_running_loop()
        fut: asyncio.Future = loop.create_future()
        self.page_waiters.setdefault(page_idx, []).append(fut)
        try:
            self._schedule_batch(book, page_idx)
            await fut
        finally:
            waiters = self.page_waiters.get(page_idx)
            if waiters and fut in waiters:
                waiters.remove(fut)
                if not waiters:
                    self.page_waiters.pop(page_idx, None)
            if not fut.done():
                fut.cancel()

    async def _reparse_current_page(self, *, force_vision: bool) -> bool:
        """Re-parse the current PDF page (smart or forced Vision) and restore prior state if it fails."""
        if self.in_library or self.state.book.source_format != "pdf":
            return False
        idx = self.state.chapter_idx
        if not (0 <= idx < len(self.state.book.chapters)):
            return False
        if idx in self.active_workers and not self.active_workers[idx].done():
            return False
        if not has_pdf_source(self.state.book):
            ui.notify("Original PDF not found for re-parsing.", type="warning")
            return False
        book = self.state.book
        prev_chapter = book.chapters[idx]
        was_parsed = prev_chapter.is_parsed
        if force_vision:
            self.force_vision_pages.add(idx)
        else:
            self.force_vision_pages.discard(idx)
        prev_chapter.is_parsed = False
        if hasattr(self, "invalidate_search_cache"):
            self.invalidate_search_cache(idx)
        try:
            await self.render_chapter(idx, preserve_scroll_dom=True)
        finally:
            if (
                self.state.book is book
                and 0 <= idx < len(book.chapters)
                and book.chapters[idx] is prev_chapter
                and not prev_chapter.is_parsed
                and was_parsed
            ):
                prev_chapter.is_parsed = True
        return (
            self.state.book is book
            and 0 <= idx < len(book.chapters)
            and book.chapters[idx].is_parsed
            and book.chapters[idx] is not prev_chapter
        )

    async def reparse_current_page(self) -> None:
        if await self._reparse_current_page(force_vision=True):
            idx = self.state.chapter_idx
            ui.notify(f"Re-parsed {self.state.book.chapters[idx].title} (Vision)", type="positive")

    def _update_header_status(self, suffix: str = "", *, force: bool = False) -> None:
        now = time.monotonic()
        if not force and not suffix and (self.active_workers or self.pending_pages):
            if now - getattr(self, "_last_status_update_ts", 0.0) < 0.25:
                return
        self._last_status_update_ts = now
        total = len(self.state.book.chapters)
        if not self.state.book.book_id or total == 0:
            if self.last_queue_sig != ("empty",):
                self.last_queue_sig = ("empty",)
                self.header_queue_html.set_content("")
                self.header_queue_bar.set_visibility(False)
                self.header_status_label.set_text("")
                self.header_status_label.set_visibility(False)
                self.header_queue_tooltip.set_text("")
                self.header_queue_tooltip.set_visibility(False)
            return

        if self.state.book.source_format == "pdf":
            parsed = sum(1 for c in self.state.book.chapters if c.is_parsed)
            active = [p + 1 for p in self.active_workers]
            queued_unparsed = [
                p for p in self.pending_pages if 0 <= p < total and not self.state.book.chapters[p].is_parsed
            ]
            queued_count = len(queued_unparsed)
            queued = [p + 1 for p in heapq.nsmallest(20, queued_unparsed, key=self._queue_priority_key)]
            if active or queued_count:
                pct = (parsed / total * 100.0) if total else 0.0
                paused_idle = self.parse_paused and not active
                dot_cls = "queue-dot is-paused" if paused_idle else "queue-dot"
                status_prefix = "Paused · " if paused_idle else ""
                strip_html = (
                    f'<span class="{dot_cls}"></span>'
                    f'<span class="queue-count">{status_prefix}{parsed}/{total}</span>'
                    '<span class="queue-progress-track">'
                    f'<span class="queue-progress-fill" style="width:{pct:.1f}%"></span>'
                    "</span>"
                )
                tip_lines: list[str] = []
                if paused_idle:
                    tip_lines.append("Background parsing paused")
                if active:
                    tip_lines.append("Processing now: " + ", ".join(f"Page {p}" for p in active))
                if queued:
                    tip_shown = " → ".join(f"Page {p}" for p in queued)
                    tip_extra = f" (+{queued_count - len(queued)} more)" if queued_count > len(queued) else ""
                    tip_lines.append(f"Up next: {tip_shown}{tip_extra}")
                tip_lines.append(f"Progress: {parsed}/{total} pages parsed")
                tip_text = "\n".join(tip_lines)

                sig = ("queue", strip_html, tip_text, self.parse_paused)
                if sig != self.last_queue_sig:
                    prev_mode = self.last_queue_sig[0] if self.last_queue_sig else None
                    prev_paused = self.last_queue_sig[3] if (self.last_queue_sig and len(self.last_queue_sig) > 3) else None
                    self.last_queue_sig = sig
                    self.header_queue_html.set_content(strip_html)
                    self.header_queue_tooltip.set_text(tip_text)
                    if prev_paused != self.parse_paused:
                        self.parse_pause_btn.props(f'icon={"play_arrow" if self.parse_paused else "pause"}')
                        self._set_toggle_cls(self.parse_pause_btn, self.parse_paused, "is-paused")
                    if prev_mode != "queue":
                        self.header_queue_bar.set_visibility(True)
                        self.header_spinner.set_visibility(False)
                        self.header_status_label.set_text("")
                        self.header_status_label.set_visibility(False)
                        self.header_queue_tooltip.set_visibility(True)
                return

            text = f"{parsed}/{total} parsed"
        else:
            text = f"{total} chapters"

        if suffix:
            text = f"{text} · {suffix}"
        idle_sig = ("idle", text)
        if idle_sig != self.last_queue_sig:
            prev_mode = self.last_queue_sig[0] if self.last_queue_sig else None
            self.last_queue_sig = idle_sig
            if prev_mode != "idle":
                self.header_queue_html.set_content("")
                self.header_queue_bar.set_visibility(False)
                self.header_queue_tooltip.set_text("")
                self.header_queue_tooltip.set_visibility(False)
                self.header_status_label.set_visibility(True)
            self.header_status_label.set_text(text)
