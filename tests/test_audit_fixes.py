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

    def test_math_table_falls_back_to_hybrid_vision(self) -> None:
        """Tables containing math symbols fall back to hybrid-tables Vision while clean tables stay direct."""
        doc = pymupdf.open()
        page = doc.new_page(width=504, height=666)
        page.insert_text((60, 50), "Summary of complexity bounds for the algorithm:", fontsize=10.5)
        # Grid table with a math symbol (≤) in a cell
        for y in (70, 92, 114, 136):
            page.draw_line((60, y), (420, y), color=(0.3, 0.3, 0.3), width=0.6)
        for x in (60, 200, 420):
            page.draw_line((x, 70), (x, 136), color=(0.3, 0.3, 0.3), width=0.6)
        page.insert_text((68, 85), "Method", fontsize=9.5)
        page.insert_text((208, 85), "Bound", fontsize=9.5)
        page.insert_text((68, 107), "Fast", fontsize=9.5)
        page.insert_text((208, 107), "x \u00b1 2 \u00d7 n log n", fontsize=9.5)
        page.insert_text((68, 129), "Exact", fontsize=9.5)
        page.insert_text((208, 129), "O(n^2)", fontsize=9.5)
        pdf_bytes = doc.tobytes()
        doc.close()

        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(storage, "CACHE_BOOKS_DIR", Path(tmp)):
                book = parser.open_pdf_lazy(pdf_bytes, "math_table.pdf")
                plan = pdf_layout.prepare_pdf_page_plan(book, 0, "Page 1", "", "Original", use_text_layer=True)
                self.assertEqual(plan.mode, "hybrid-tables")
                self.assertEqual(len(plan.table_crops), 1)
                storage.delete_cached_book(book.book_id)

    def test_segmented_line_grid_table_extracts_directly(self) -> None:
        """Packt/InDesign grid tables drawn with individual per-cell line segments extract directly as Markdown."""
        doc = pymupdf.open()
        p = doc.new_page(width=504, height=666)
        xs = [54, 174, 314, 450]
        ys = [90, 114, 152, 190, 236, 286]
        for y in ys:
            for i in range(len(xs) - 1):
                p.draw_line((xs[i], y), (xs[i + 1], y), color=(0, 0, 0), width=0.5)
        for x in xs:
            for j in range(len(ys) - 1):
                p.draw_line((x, ys[j]), (x, ys[j + 1]), color=(0, 0, 0), width=0.5)
        rows = [
            ("System type", "What it does well", "Where it needs care"),
            ("Chatbot", "Explains concepts and\nsummarizes provided text", "Does not know live state\nunless you provide it"),
            ("Copilot", "Helps a human write code,\nprompts, or documentation", "Still depends on the user to\ndrive the workflow"),
            ("Automation script", "Runs fixed logic with\npredictable inputs", "Struggles when the next step\ndepends on changing\ncontext"),
            ("AI agent", "Uses tools and context to\nsupport investigation", "Needs validation, logging,\npermissions, and human\noversight"),
        ]
        for r_i, row in enumerate(rows):
            for c_i, txt in enumerate(row):
                for l_i, ln in enumerate(txt.splitlines()):
                    p.insert_text((xs[c_i] + 6, ys[r_i] + 14 + l_i * 11), ln, fontsize=8.5, fontname="hebo" if r_i == 0 else "helv")
        p.insert_text((54, 304), "Table 1.1: Comparing chatbots, copilots, automation scripts, and AI agents", fontsize=8.5, fontname="heit")
        pdf_bytes = doc.tobytes()
        doc.close()

        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(storage, "CACHE_BOOKS_DIR", Path(tmp)):
                book = parser.open_pdf_lazy(pdf_bytes, "packt_table.pdf")
                plan = pdf_layout.prepare_pdf_page_plan(book, 0, "Page 1", "", "Original", use_text_layer=True)
                self.assertEqual(plan.mode, "direct-regions")
                self.assertEqual(plan.table_crops, [])
                md = pdf_layout.assemble_regions_markdown(plan.regions)
                self.assertIn("| System type | What it does well | Where it needs care |", md)
                self.assertIn("| Chatbot | Explains concepts and summarizes provided text | Does not know live state unless you provide it |", md)
                self.assertIn("| AI agent | Uses tools and context to support investigation | Needs validation, logging, permissions, and human oversight |", md)
                storage.delete_cached_book(book.book_id)

    def test_unruled_multirow_table_splits_rows_and_suppresses_duplicate_figure(self) -> None:
        """Tables with only header/footer rules split parallel multi-line cells into rows and suppress duplicate Figure images."""
        doc = pymupdf.open()
        p = doc.new_page(width=504, height=666)
        # Shaded 2-column table with header box + single body box (no row dividers) and a "Figure 1.5" caption
        p.draw_rect(pymupdf.Rect(72, 60, 432, 82), color=(0.3, 0.3, 0.3), fill=(0.85, 0.85, 0.85), width=0.6)
        p.draw_rect(pymupdf.Rect(72, 82, 432, 230), color=(0.3, 0.3, 0.3), fill=(0.82, 0.93, 0.99), width=0.6)
        p.draw_line((190, 60), (190, 230), color=(0.3, 0.3, 0.3), width=0.6)
        p.insert_text((100, 74), "vector number", fontsize=8.5, fontname="helv")
        p.insert_text((260, 74), "description", fontsize=8.5, fontname="helv")
        entries = [
            ("0", "divide error"),
            ("1", "debug exception"),
            ("2", "null interrupt"),
            ("3", "breakpoint"),
            ("14", "page fault"),
            ("32-255", "maskable interrupts"),
        ]
        for idx, (num, desc) in enumerate(entries):
            y = 100 + idx * 18
            p.insert_text((120, y), num, fontsize=8.5, fontname="helv")
            p.insert_text((205, y), desc, fontsize=8.5, fontname="helv")
        p.insert_text((120, 250), "Figure 1.5  Intel processor event-vector table.", fontsize=8.5, fontname="hebo")
        p.insert_text((72, 280), "In summary, interrupts are used throughout modern operating systems to handle asynchronous events.", fontsize=9.5, fontname="helv")
        pdf_bytes = doc.tobytes()
        doc.close()

        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(storage, "CACHE_BOOKS_DIR", Path(tmp)):
                book = parser.open_pdf_lazy(pdf_bytes, "osc_fig15.pdf")
                plan = pdf_layout.prepare_pdf_page_plan(book, 0, "Page 1", "", "Original", use_text_layer=True)
                self.assertEqual(plan.mode, "direct-regions")
                self.assertEqual(plan.img_items, [])
                md = pdf_layout.assemble_regions_markdown(plan.regions)
                self.assertIn("| vector number | description |", md)
                self.assertIn("| 0 | divide error |", md)
                self.assertIn("| 14 | page fault |", md)
                self.assertIn("| 32-255 | maskable interrupts |", md)
                storage.delete_cached_book(book.book_id)

    def test_vector_bullet_list_not_cropped_as_figure(self) -> None:
        """Chrome/Markdown-to-PDF nested lists with vector bullet squares/circles must extract as text, never a figure."""
        doc = pymupdf.open()
        p = doc.new_page(width=595, height=842)
        p.insert_text((50, 70), "Build a Large Language Model (From Scratch)", fontsize=16, fontname="hebo")
        items = [
            (0, "5 Pretraining on Unlabeled Data"),
            (1, "5.1.1 Using GPT to generate text"),
            (1, "5.1.2 Calculating the text generation loss"),
            (2, "Backpropagation"),
            (1, "Cross entropy loss"),
            (1, "Perplexity"),
            (1, "5.1.3 Calculating the training and validation set losses"),
            (2, "The cost of pretraining LLMs"),
            (2, "Training with variable lengths"),
        ]
        for idx, (lvl, text) in enumerate(items):
            y = 110 + idx * 18
            bx = 70 + lvl * 20
            p.draw_rect(pymupdf.Rect(bx, y - 5, bx + 3.5, y - 1.5), fill=(0, 0, 0))
            p.insert_text((bx + 10, y), text, fontsize=10, fontname="helv", color=(0.05, 0.2, 0.8))
        pdf_bytes = doc.tobytes()
        doc.close()

        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(storage, "CACHE_BOOKS_DIR", Path(tmp)):
                book = parser.open_pdf_lazy(pdf_bytes, "md_bullets.pdf")
                plan = pdf_layout.prepare_pdf_page_plan(book, 0, "Page 1", "", "Original", use_text_layer=True)
                self.assertEqual(plan.mode, "direct-regions")
                self.assertEqual(plan.img_items, [])
                md = pdf_layout.assemble_regions_markdown(plan.regions)
                self.assertIn("- 5 Pretraining on Unlabeled Data", md)
                self.assertIn("  - 5.1.1 Using GPT to generate text", md)
                self.assertIn("    - Backpropagation", md)
                self.assertIn("  - Cross entropy loss", md)
                self.assertNotIn("[[FIGURE_", md)
                storage.delete_cached_book(book.book_id)

    def test_hyperlinked_markdown_toc_populates_sidebar_without_page_numbers(self) -> None:
        """Browser/Markdown-to-PDF TOCs with LINK_GOTO hyperlinks and no printed page numbers populate sidebar TOC."""
        doc = pymupdf.open()
        doc.new_page(width=595, height=842)
        for i in range(1, 30):
            pg = doc.new_page(width=595, height=842)
            pg.insert_text((50, 70), f"Body page {i + 1}", fontsize=11)
        p0 = doc[0]
        p0.insert_text((50, 60), "Build a Large Language Model (From Scratch)", fontsize=15, fontname="hebo")
        p0.insert_text((50, 88), "Table of Contents", fontsize=13, fontname="hebo")
        entries = [
            (0, "1. Understanding LLM", 3),
            (0, "2. Working with Text Data", 8),
            (1, "2.1 Understanding word embeddings", 9),
            (1, "2.2 Tokenizing text", 12),
            (0, "3. Coding Attention Mechanisms", 18),
            (0, "4. Implementing a GPT model", 25),
        ]
        for idx, (lvl, title, target_page) in enumerate(entries):
            y = 115 + idx * 20
            x = 70 + lvl * 20
            p0.insert_text((x, y), title, fontsize=10, fontname="helv", color=(0.05, 0.2, 0.8))
            p0.insert_link({"kind": pymupdf.LINK_GOTO, "from": pymupdf.Rect(x, y - 10, x + 220, y + 3), "page": target_page})
        pdf_bytes = doc.tobytes()
        doc.close()

        book = parser.open_pdf_lazy(pdf_bytes, "build_llm_md.pdf")
        titles = [t for _lvl, t, _p in book.toc]
        self.assertIn("1. Understanding LLM", titles)
        self.assertIn("2. Working with Text Data", titles)
        self.assertIn("3. Coding Attention Mechanisms", titles)
        self.assertIn("4. Implementing a GPT model", titles)


if __name__ == "__main__":
    unittest.main()
