"""Regression tests for performance optimizations, concurrency fixes, and deduplication."""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pymupdf

import config
import llm
import parser
import pdf_layout
import pdf_profile
import storage
import structured_pages
from models import Book, Chapter, MediaItem, Sentence
from reader_ui.annotations import AnnotationsMixin
from reader_ui.parse_queue import ParseQueueMixin


class TestAuditFixes(unittest.TestCase):
    def test_lazy_import_tts_skips_pocket_tts_and_torch(self) -> None:
        """#1: Importing tts must not eagerly import pocket_tts or torch."""
        code = (
            "import sys, tts; "
            "assert 'pocket_tts' not in sys.modules, 'pocket_tts was imported eagerly'; "
            "assert 'torch' not in sys.modules, 'torch was imported eagerly'; "
            "assert tts.TTSEngine().get_voices()"
        )
        res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
        self.assertEqual(res.returncode, 0, msg=res.stderr or res.stdout)

    def test_deduplicate_pdf_parsing_across_tabs(self) -> None:
        """#2: Two independent Book instances requesting the same unparsed page parse it only once."""
        bid = "a" * 64

        def _make_book() -> Book:
            return Book(
                book_id=bid,
                title="Shared Book",
                source_format="pdf",
                chapters=[Chapter(chapter_id=0, title="Page 1", is_parsed=False)],
            )

        tab_a = _make_book()
        tab_b = _make_book()
        plan_calls = 0
        vision_calls = 0

        def _fake_plan(*args, **kwargs):
            nonlocal plan_calls
            plan_calls += 1
            return pdf_layout.PagePlan(mode="vision", page_jpg=b"\xff\xd8\xff\xd9")

        async def _fake_vision(*args, **kwargs):
            nonlocal vision_calls
            vision_calls += 1
            await asyncio.sleep(0.05)
            return "# Page 1\n\nShared parsed content."

        with tempfile.TemporaryDirectory() as tmp:
            with (
                mock.patch.object(storage, "CACHE_BOOKS_DIR", Path(tmp)),
                mock.patch.object(parser, "prepare_pdf_page_plan", side_effect=_fake_plan),
                mock.patch.object(parser, "llm_parse_page_async", side_effect=_fake_vision),
            ):
                async def _run():
                    cfg = config.LLMConfig(url="http://localhost:8080")
                    return await asyncio.gather(
                        parser.parse_pdf_page_async(tab_a, 0, llm_config=cfg),
                        parser.parse_pdf_page_async(tab_b, 0, llm_config=cfg),
                    )

                ch_a, ch_b = asyncio.run(_run())
                storage.flush_pending_saves()
                self.assertEqual(plan_calls, 1)
                self.assertEqual(vision_calls, 1)
                self.assertTrue(tab_a.chapters[0].is_parsed)
                self.assertTrue(tab_b.chapters[0].is_parsed)
                self.assertEqual(ch_a.rendered_html, ch_b.rendered_html)
                storage.delete_cached_book(bid)

    def test_global_llm_concurrency_limit(self) -> None:
        """#3: Concurrent table/page LLM calls never exceed MINREADER_LLM_PARALLEL in-flight."""
        inflight = 0
        peak = 0

        class _FakeResp:
            status_code = 200
            is_error = False
            is_success = True
            text = ""

            def json(self) -> dict:
                return {"choices": [{"finish_reason": "stop", "message": {"content": "| a | b |\n|---|---|\n| 1 | 2 |"}}]}

        class _FakeClient:
            is_closed = False

            async def post(self, *args, **kwargs):
                nonlocal inflight, peak
                inflight += 1
                peak = max(peak, inflight)
                await asyncio.sleep(0.03)
                inflight -= 1
                return _FakeResp()

        with (
            mock.patch.object(config, "LLM_PARALLEL", 2),
            mock.patch.object(llm, "_get_http_client", return_value=_FakeClient()),
        ):
            async def _run():
                cfg = config.LLMConfig(url="http://localhost:8080")
                await asyncio.gather(
                    *(llm.llm_parse_table_region_async(b"jpg", llm_config=cfg) for _ in range(6))
                )

            asyncio.run(_run())
            self.assertLessEqual(peak, 2)
            self.assertEqual(peak, 2)

    def test_multi_tab_progress_not_overwritten_and_adaptive_compaction(self) -> None:
        """#4 & #12: Delayed meta flushes preserve merged 48-page progress and threshold scales for large books."""
        self.assertEqual(storage._compact_threshold(50), 48)
        self.assertGreater(storage._compact_threshold(960), 48)

        bid = "b" * 64
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(storage, "CACHE_BOOKS_DIR", Path(tmp)):
                def _make_blank() -> Book:
                    return Book(
                        book_id=bid,
                        title="Dual Tab Book",
                        source_format="pdf",
                        chapters=[Chapter(chapter_id=i, title=f"Page {i + 1}", is_parsed=False) for i in range(50)],
                    )

                tab_a = _make_blank()
                tab_b = _make_blank()
                storage.save_cached_book(tab_a, target_language="Original")
                for i in range(48):
                    target = tab_a if i % 2 == 0 else tab_b
                    target.chapters[i] = Chapter(
                        chapter_id=i,
                        title=f"Page {i + 1}",
                        sentences=[Sentence(sentence_id=0, text=f"Page {i + 1} text.", w0=0, word_count=3)],
                        is_parsed=True,
                        rendered_html=f"<p>Page {i + 1} text.</p>",
                    )
                    storage.save_cached_chapter(target, i, target_language="Original")

                # Trigger an additional debounced meta update from tab_a (which only has 24 parsed in memory)
                storage.schedule_meta_update(tab_a, delay=0.0, target_language="Original")
                storage.flush_pending_saves()

                meta = json.loads((storage.book_cache_dir(bid) / "meta.json").read_text(encoding="utf-8"))
                self.assertEqual(meta["parsed_chapters"], 48)
                storage.delete_cached_book(bid)

    def test_deleted_book_cannot_reappear_from_stale_parse(self) -> None:
        """#11: Per-book generation token invalidates outstanding writes after delete_cached_book."""
        bid = "c" * 64
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(storage, "CACHE_BOOKS_DIR", Path(tmp)):
                book = Book(
                    book_id=bid,
                    title="Ephemeral Book",
                    source_format="pdf",
                    chapters=[Chapter(chapter_id=0, title="Page 1", is_parsed=False)],
                )
                storage.save_cached_book(book, target_language="Original")
                gen_before_delete = storage.get_book_generation(bid)

                storage.delete_cached_book(bid)
                self.assertFalse(storage.book_cache_dir(bid).exists())

                book.chapters[0] = Chapter(
                    chapter_id=0,
                    title="Page 1",
                    sentences=[Sentence(sentence_id=0, text="Ghost page.", w0=0, word_count=2)],
                    is_parsed=True,
                    rendered_html="<p>Ghost page.</p>",
                )
                res = storage.save_cached_chapter(
                    book, 0, target_language="Original", expected_generation=gen_before_delete
                )
                self.assertIsNone(res)
                storage.flush_pending_saves()
                self.assertFalse(storage.book_cache_dir(bid).exists())
                self.assertEqual(storage.list_cached_books(), [])

    def test_deleted_book_evicts_cached_pdf_profile(self) -> None:
        """#15: delete_cached_book evicts in-memory BookProfile cache."""
        bid = "d" * 64
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(storage, "CACHE_BOOKS_DIR", Path(tmp)):
                prof = pdf_profile.BookProfile(book_id=bid, page_count=10)
                pdf_profile.save_book_profile(prof)
                self.assertIsNotNone(pdf_profile.load_book_profile(bid))
                storage.delete_cached_book(bid)
                self.assertIsNone(pdf_profile.load_book_profile(bid))

    def test_concurrent_conventions_vision_verification_deduplicated(self) -> None:
        """#16: Concurrent page workers run conventions Vision verification at most once."""
        bid = "e" * 64
        vision_calls = 0

        async def _fake_classify(*args, **kwargs):
            nonlocal vision_calls
            vision_calls += 1
            await asyncio.sleep(0.05)
            return {1: "Note"}

        doc = pymupdf.open()
        page = doc.new_page(width=600, height=800)
        page.draw_rect(pymupdf.Rect(40, 120, 72, 152), color=(0, 0, 0), fill=(0.2, 0.4, 0.8))
        page.insert_text((90, 140), "Conventions: This icon signifies a note.", fontsize=11)
        pdf_bytes = doc.tobytes()
        doc.close()

        with tempfile.TemporaryDirectory() as tmp:
            with (
                mock.patch.object(storage, "CACHE_BOOKS_DIR", Path(tmp)),
                mock.patch.object(pdf_profile, "llm_classify_conventions_page_async", side_effect=_fake_classify),
            ):
                prof = pdf_profile.BookProfile(book_id=bid, page_count=1, conventions_pages=[0])

                async def _run():
                    await asyncio.gather(
                        pdf_profile.maybe_verify_conventions_with_vision_async(prof, pdf_bytes),
                        pdf_profile.maybe_verify_conventions_with_vision_async(prof, pdf_bytes),
                    )

                asyncio.run(_run())
                self.assertEqual(vision_calls, 1)
                self.assertTrue(prof.conventions_vision_checked)
                storage.delete_cached_book(bid)

    def test_smart_reparse_restores_is_parsed_on_failure(self) -> None:
        """#13 & #21: Unified _reparse_current_page restores is_parsed if re-parsing fails."""
        class _DummySession(ParseQueueMixin):
            def __init__(self) -> None:
                self.in_library = False
                self.active_workers = {}
                self.force_vision_pages = set()
                self.state = config.ReaderState(
                    book=Book(
                        book_id="f" * 64,
                        title="Test PDF",
                        source_format="pdf",
                        chapters=[Chapter(chapter_id=0, title="Page 1", is_parsed=True)],
                        pdf_bytes=b"%PDF-1.4",
                    ),
                    chapter_idx=0,
                )

            async def render_chapter(self, idx: int, preserve_scroll_dom: bool = False) -> None:
                # Simulate failure leaving chapter unparsed
                return None

        sess = _DummySession()
        ok = asyncio.run(sess._reparse_current_page(force_vision=False))
        self.assertFalse(ok)
        self.assertTrue(sess.state.book.chapters[0].is_parsed)

    def test_concurrent_annotation_saves_complete_in_order(self) -> None:
        """#14: Rapid annotation edits serialize so the latest snapshot always wins on disk."""
        bid = "1" * 64

        class _DummyAnnot(AnnotationsMixin):
            def __init__(self) -> None:
                self.state = config.ReaderState(book=Book(book_id=bid, title="B", source_format="epub"))
                self.book_annotations = {"bookmarks": [], "highlights": []}
                self._bookmarked_chapters = set()
                self._pending_annotations_save = None
                self._annotations_save_task = None

            def _update_bookmark_btn(self) -> None:
                pass

            def _push_highlights_to_client(self) -> None:
                pass

            def _refresh_notes_panel(self, *, force: bool = False) -> None:
                pass

        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(storage, "CACHE_BOOKS_DIR", Path(tmp)):
                sess = _DummyAnnot()

                async def _run():
                    for i in range(5):
                        sess.book_annotations["bookmarks"].append({"chapter_idx": i, "label": f"Ch {i}"})
                        sess._save_and_refresh_notes(highlights_changed=False)
                    if sess._annotations_save_task is not None:
                        await sess._annotations_save_task

                asyncio.run(_run())
                saved = storage.load_annotations(bid)
                self.assertEqual(len(saved["bookmarks"]), 5)
                storage.delete_cached_book(bid)

    def test_page_media_index_and_shared_page_geometry(self) -> None:
        """#7, #8, #19, #22: Book page-media index and shared PageGeometry work cleanly."""
        bid = "2" * 64
        book = Book(book_id=bid, title="Indexed", source_format="pdf")
        mid1 = pdf_layout.register_page_media(book, 0, "img", 0, b"png-data-1")
        mid2 = pdf_layout.register_page_media(book, 1, "img", 0, b"png-data-2")
        self.assertEqual([m for m, _ in book.get_page_media(0)], [mid1])
        self.assertEqual([m for m, _ in book.get_page_media(1)], [mid2])
        pdf_layout.purge_page_media(book, 0)
        self.assertEqual(book.get_page_media(0), [])
        self.assertEqual([m for m, _ in book.get_page_media(1)], [mid2])

        doc = pymupdf.open()
        page = doc.new_page(width=600, height=800)
        page.insert_text((72, 100), "Table of Contents", fontsize=16)
        page.insert_text((72, 140), "Chapter 1 Introduction .................... 1", fontsize=11)
        page.insert_text((72, 160), "Chapter 2 Architecture .................... 15", fontsize=11)
        page.insert_text((72, 180), "Chapter 3 Implementation .................. 32", fontsize=11)
        geom = structured_pages.analyze_page_geometry(page)
        self.assertIsNotNone(geom)
        kind = structured_pages.classify_pdf_page(page, geometry=geom)
        self.assertEqual(kind, "toc")
        doc.close()


if __name__ == "__main__":
    unittest.main()
