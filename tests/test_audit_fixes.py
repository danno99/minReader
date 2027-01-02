"""Regression tests for performance optimizations, concurrency fixes, and deduplication."""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock
from tests.helpers import temp_cache_dir

import pymupdf

import config
import llm
import parser
import pdf_layout
import pdf_profile
import storage
import structured_pages
from models import Book, Chapter, Sentence
from reader_ui.annotations import AnnotationsMixin
from reader_ui.parse_queue import ParseQueueMixin


class TestAuditFixes(unittest.TestCase):
    def test_lazy_import_tts_skips_neutts(self) -> None:
        """#1: Importing tts must not eagerly import neutts or torch."""
        code = (
            "import sys, tts; "
            "assert 'neutts' not in sys.modules, 'neutts was imported eagerly'; "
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
        with temp_cache_dir():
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
        with temp_cache_dir():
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
        with temp_cache_dir():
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

        with temp_cache_dir():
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

        with temp_cache_dir():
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

        with temp_cache_dir():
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

        with temp_cache_dir():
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
            (3, "Gradient accumulation"),
            (1, "Cross entropy loss"),
            (1, "Perplexity"),
            (1, "5.1.3 Calculating the training and validation set losses"),
            (2, "The cost of pretraining LLMs"),
            (3, "Training with variable lengths"),
        ]
        for idx, (lvl, text) in enumerate(items):
            y = 110 + idx * 18
            bx = 70 + lvl * 22
            p.draw_rect(pymupdf.Rect(bx, y - 5, bx + 4.0, y - 1.0), fill=(0, 0, 0))
            p.insert_text((bx + 12, y), text, fontsize=10, fontname="helv", color=(0.05, 0.2, 0.8))
        pdf_bytes = doc.tobytes()
        doc.close()

        with temp_cache_dir():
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

    def test_hyperlinked_toc_preserves_multilevel_indents_and_strips_print_header(self) -> None:
        """Multi-level hyperlinked TOCs must strip Chrome print headers and preserve 3+ indent levels."""
        doc = pymupdf.open()
        for i in range(15):
            pg = doc.new_page(width=595, height=842)
            if i > 0:
                pg.insert_text((50, 70), f"Body page {i + 1}", fontsize=11)
        p0 = doc[0]
        # Chrome print-to-PDF header + footer
        p0.insert_text((28, 28), "Building LLMs From Scratch.md", fontsize=8, fontname="helv")
        p0.insert_text((515, 28), "2025-05-03", fontsize=8, fontname="helv")
        p0.insert_text((285, 815), "3 / 15", fontsize=8, fontname="helv")

        rows = [
            (0, "Appendix A. PyTorch", 2),
            (1, "A.4 Automatic differentiation made easy", 3),
            (2, "Partial derivatives and gradients", 4),
            (1, "A.9 Optimizing training performance", 5),
            (2, "A.9.1 PyTorch computations on GPU", 6),
            (0, "Appendix B. References and Further Reading", 7),
            (1, "Chapter 1: Understanding LLM", 8),
            (1, "Chapter 2: Working with Text Data", 9),
            (0, "Other", 10),
            (1, "About the Book", 11),
        ]
        for idx, (lvl, title, dest_p) in enumerate(rows):
            y = 75 + idx * 18
            x = 95 + lvl * 20
            p0.insert_text((x, y), title, fontsize=9, fontname="helv", color=(0.05, 0.2, 0.8))
            p0.insert_link({"kind": pymupdf.LINK_GOTO, "from": pymupdf.Rect(x, y - 10, x + 220, y + 3), "page": dest_p})

        pdf_bytes = doc.tobytes()
        doc.close()
        reloaded = pymupdf.open(stream=pdf_bytes, filetype="pdf")
        _hd, items = structured_pages.extract_toc_from_pdf_page(reloaded, reloaded[0], "test_multilevel_toc")
        by_title = {it.title: it for it in items}
        self.assertNotIn("Building LLMs From Scratch.md 2025-05", by_title)
        self.assertEqual(by_title["Appendix A. PyTorch"].level, 0)
        self.assertEqual(by_title["A.4 Automatic differentiation made easy"].level, 1)
        self.assertEqual(by_title["Partial derivatives and gradients"].level, 2)
        self.assertEqual(by_title["A.9.1 PyTorch computations on GPU"].level, 2)
        self.assertEqual(by_title["Appendix B. References and Further Reading"].level, 0)
        self.assertEqual(by_title["Chapter 1: Understanding LLM"].level, 1)
        self.assertFalse(by_title["Chapter 1: Understanding LLM"].is_heading)
        self.assertEqual(by_title["Other"].level, 0)
        self.assertEqual(by_title["About the Book"].level, 1)
        reloaded.close()

    def test_toc_infers_hierarchy_from_section_numbering_even_when_flat(self) -> None:
        """Dotted section numbers (1 -> 1.1 -> 1.1.1, A.9 -> A.9.1) infer nested levels even without x0 indentation."""
        doc = pymupdf.open()
        for i in range(15):
            doc.new_page(width=595, height=842)
        p0 = doc[0]
        p0.insert_text((50, 50), "Table of Contents", fontsize=14, fontname="hebo")
        flat_rows = [
            ("Chapter 1: Understanding LLM", "1"),
            ("1.1 What is an LLM?", "2"),
            ("1.1.1 Transformer basics", "3"),
            ("Appendix A. PyTorch", "10"),
            ("A.9 Optimizing training performance", "11"),
            ("A.9.1 PyTorch computations on GPU", "12"),
        ]
        for idx, (title, pg_lbl) in enumerate(flat_rows):
            y = 85 + idx * 18
            # All at the exact same x0 = 60
            p0.insert_text((60, y), title, fontsize=10, fontname="helv")
            p0.insert_text((500, y), pg_lbl, fontsize=10, fontname="helv")

        _hd, items = structured_pages.extract_toc_from_pdf_page(doc, p0, "test_num_depth")
        by_title = {it.title: it for it in items}
        self.assertEqual(by_title["Chapter 1: Understanding LLM"].level, 0)
        self.assertEqual(by_title["1.1 What is an LLM?"].level, 1)
        self.assertEqual(by_title["1.1.1 Transformer basics"].level, 2)
        self.assertEqual(by_title["Appendix A. PyTorch"].level, 0)
        self.assertEqual(by_title["A.9 Optimizing training performance"].level, 1)
        self.assertEqual(by_title["A.9.1 PyTorch computations on GPU"].level, 2)
        doc.close()

    def test_llm_toc_and_index_refinement_and_glossary_formatting(self) -> None:
        """Text-LLM refinement for TOC, Index, and Glossary preserves clickable links and falls back cleanly."""
        # 1. TOC refinement: lossless links + skip noise + sub-level refinement
        toc_items = [
            structured_pages.TocItem(level=0, title="Stray Header", page_label="1", pdf_page_idx=0),
            structured_pages.TocItem(level=0, title="Appendix B. References", page_label="139", pdf_page_idx=138, is_heading=True),
            structured_pages.TocItem(level=0, title="Chapter 1: Understanding LLM", page_label="139", pdf_page_idx=138, is_heading=True),
            structured_pages.TocItem(level=1, title="A.9.1 GPU computations", page_label="136", pdf_page_idx=135),
        ]
        refined_toc = structured_pages.apply_toc_llm_refinement(
            toc_items,
            {0: (0, "S"), 1: (0, "H"), 2: (1, "N"), 3: (2, "N")},
        )
        self.assertEqual(len(refined_toc), 3)
        self.assertEqual(refined_toc[0].title, "Appendix B. References")
        self.assertTrue(refined_toc[0].is_heading)
        self.assertEqual(refined_toc[1].title, "Chapter 1: Understanding LLM")
        self.assertFalse(refined_toc[1].is_heading)
        self.assertEqual(refined_toc[1].level, 1)
        self.assertEqual(refined_toc[1].pdf_page_idx, 138)
        self.assertEqual(refined_toc[2].level, 2)
        self.assertEqual(refined_toc[2].pdf_page_idx, 135)

        # 2. Index refinement: merge wrapped line + preserve clickable refs + skip noise
        idx_entries = [
            structured_pages.IndexEntry(kind="header", text="A", level=0),
            structured_pages.IndexEntry(kind="entry", text="attention", level=0, refs=[("42", 41)]),
            structured_pages.IndexEntry(kind="entry", text="mechanism", level=0, refs=[("45", 44)]),
            structured_pages.IndexEntry(kind="entry", text="multi-head", level=0, refs=[("46", 45)]),
            structured_pages.IndexEntry(kind="entry", text="412 Index", level=0),
        ]
        refined_idx = structured_pages.apply_index_llm_refinement(
            idx_entries,
            {0: (0, "H"), 1: (0, "E"), 2: (0, "M"), 3: (1, "E"), 4: (0, "S")},
        )
        self.assertEqual(len(refined_idx), 3)
        self.assertEqual(refined_idx[1].text, "attention mechanism")
        self.assertEqual(refined_idx[1].refs, [("42", 41), ("45", 44)])
        self.assertEqual(refined_idx[2].text, "multi-head")
        self.assertEqual(refined_idx[2].level, 1)

        # 3. Glossary classification + direct-glossary plan + LLM formatting
        doc = pymupdf.open()
        p = doc.new_page(width=595, height=842)
        p.insert_text((50, 60), "Glossary", fontsize=16, fontname="hebo")
        p.insert_text((50, 100), "Attention", fontsize=10, fontname="hebo")
        p.insert_text((110, 100), "A mechanism that weights token relationships.", fontsize=10, fontname="helv")
        p.insert_text((50, 125), "Embedding", fontsize=10, fontname="hebo")
        p.insert_text((110, 125), "A dense vector representation of a token.", fontsize=10, fontname="helv")
        p.insert_text((50, 150), "Logit", fontsize=10, fontname="hebo")
        p.insert_text((110, 150), "An unnormalized prediction score before softmax.", fontsize=10, fontname="helv")
        p.insert_text((50, 175), "Token", fontsize=10, fontname="hebo")
        p.insert_text((110, 175), "A subword unit produced by a tokenizer.", fontsize=10, fontname="helv")
        pdf_bytes = doc.tobytes()
        doc.close()

        with temp_cache_dir():
            book = parser.open_pdf_lazy(pdf_bytes, "glossary_test.pdf")
            plan = pdf_layout.prepare_pdf_page_plan(book, 0, "Page 1", "Glossary", "Original", use_text_layer=True)
            self.assertEqual(plan.mode, "direct-glossary")
            self.assertIn("Attention", plan.glossary_text)

            async def _fake_glossary_llm(raw_text: str, **_kw) -> str:
                return "## Glossary\n\n**Attention** — A mechanism that weights token relationships.\n\n**Token** — A subword unit produced by a tokenizer."

            with mock.patch.object(parser, "llm_format_glossary_page_async", side_effect=_fake_glossary_llm):
                ch = asyncio.run(
                    parser.parse_pdf_page_async(
                        book,
                        0,
                        llm_config=config.LLMConfig(url="http://mock-llm:8080", model="test-model"),
                        target_language="Original",
                    )
                )
            self.assertEqual(ch.parse_source, "llm-glossary:test-model")
            self.assertIn("Attention", ch.rendered_html)
            storage.delete_cached_book(book.book_id)

    def test_discover_structured_pages_and_priority_queue_ordering(self) -> None:
        """TOC, Glossary, and Index pages are discovered and prioritized ahead of body pages."""
        doc = pymupdf.open()
        # Page 0: TOC
        p0 = doc.new_page(width=595, height=842)
        p0.insert_text((50, 60), "Table of Contents", fontsize=14, fontname="hebo")
        p0.insert_text((50, 95), "Chapter 1: Intro .................. 2", fontsize=10)
        p0.insert_text((50, 115), "Chapter 2: Details ................ 3", fontsize=10)
        p0.insert_text((50, 135), "Glossary .......................... 4", fontsize=10)
        p0.insert_text((50, 155), "Index ............................. 5", fontsize=10)
        # Pages 1-2: Body prose
        for pno in (1, 2):
            pg = doc.new_page(width=595, height=842)
            pg.insert_text((50, 80), f"Chapter {pno}: Body text paragraph about systems.", fontsize=10)
        # Page 3: Glossary
        p3 = doc.new_page(width=595, height=842)
        p3.insert_text((50, 60), "Glossary", fontsize=14, fontname="hebo")
        p3.insert_text((50, 95), "API  Application Programming Interface.", fontsize=10)
        p3.insert_text((50, 115), "CPU  Central Processing Unit.", fontsize=10)
        p3.insert_text((50, 135), "GPU  Graphics Processing Unit.", fontsize=10)
        # Page 4: Index
        p4 = doc.new_page(width=595, height=842)
        p4.insert_text((50, 60), "Index", fontsize=14, fontname="hebo")
        p4.insert_text((50, 95), "A", fontsize=11, fontname="hebo")
        p4.insert_text((50, 115), "agents, 2, 3", fontsize=10)
        p4.insert_text((50, 135), "attention, 3", fontsize=10)
        pdf_bytes = doc.tobytes()
        doc.close()

        book = parser.open_pdf_lazy(pdf_bytes, "structured_priority.pdf")
        found = parser.discover_structured_pdf_pages(book)
        self.assertIn(0, found["toc"])
        self.assertIn(3, found["glossary"])
        self.assertIn(4, found["index"])

        # Verify queue pops current page (1) + immediate viewport (+1..+2), then structured pages (0, 4), then far body page (5).
        from reader_ui.parse_queue import ParseQueueMixin

        class _DummyQueue(ParseQueueMixin):
            def __init__(self) -> None:
                self.state = type("S", (), {"chapter_idx": 1})()
                self.pending_pages = {0, 1, 2, 3, 4, 5}
                self.page_waiters: dict = {}
                self.priority_structured_pages = {0, 3, 4}

        q = _DummyQueue()
        pop_order = [q._pop_next_pending() for _ in range(6)]
        self.assertEqual(pop_order, [1, 2, 3, 0, 4, 5])

    def test_multipage_hyperlinked_toc_detects_all_pages_and_unwraps_root_in_sidebar(self) -> None:
        """Multi-page hyperlinked TOCs detect continuation pages (pp. 2-3) as 'toc' and unwrap root book title."""
        doc = pymupdf.open()
        for i in range(60):
            pg = doc.new_page(width=595, height=842)
            if i >= 3:
                pg.insert_text((50, 70), f"Body page {i + 1}", fontsize=11)

        # Page 0: Title + Table of Contents + root wrapper + Chapters 1-4
        p0 = doc[0]
        p0.insert_text((50, 50), "Build a Large Language Model (From Scratch)", fontsize=15, fontname="hebo")
        p0.insert_text((50, 75), "Table of Contents", fontsize=12, fontname="hebo")
        p0_rows = [
            (0, "Build a Large Language Model (From Scratch)", 0),
            (1, "1. Understanding LLM", 3),
            (1, "2. Working with Text Data", 8),
            (2, "2.1 Understanding word embeddings", 9),
            (1, "3. Coding Attention Mechanisms", 16),
            (1, "4. Implementing a GPT model", 24),
        ]
        for idx, (lvl, title, dest_p) in enumerate(p0_rows):
            y = 100 + idx * 18
            x = 70 + lvl * 20
            p0.insert_text((x, y), title, fontsize=9, fontname="helv")
            p0.insert_link({"kind": pymupdf.LINK_GOTO, "from": pymupdf.Rect(x, y - 10, x + 240, y + 3), "page": dest_p})

        # Page 1: TOC continuation (NO "Table of Contents" heading!)
        p1 = doc[1]
        p1_rows = [
            (0, "5. Pretraining on Unlabeled Data", 30),
            (1, "5.1 Evaluating generative text models", 31),
            (1, "5.2 Training an LLM", 34),
            (0, "6. Fine-tuning for classification", 40),
            (1, "6.1 Different categories of fine-tuning", 41),
            (0, "7. Fine-tuning to follow instructions", 48),
            (1, "7.1 Preparing a dataset", 49),
        ]
        for idx, (lvl, title, dest_p) in enumerate(p1_rows):
            y = 70 + idx * 18
            x = 70 + lvl * 20
            p1.insert_text((x, y), title, fontsize=9, fontname="helv")
            p1.insert_link({"kind": pymupdf.LINK_GOTO, "from": pymupdf.Rect(x, y - 10, x + 240, y + 3), "page": dest_p})

        pdf_bytes = doc.tobytes()
        doc.close()

        reloaded = pymupdf.open(stream=pdf_bytes, filetype="pdf")
        # Both page 0 AND continuation page 1 must classify as 'toc' even without allow_short_toc_continuation!
        self.assertEqual(structured_pages.classify_pdf_page(reloaded[0]), "toc")
        self.assertEqual(structured_pages.classify_pdf_page(reloaded[1]), "toc")
        reloaded.close()

        book = parser.open_pdf_lazy(pdf_bytes, "multipage_md_toc.pdf")
        l1_titles = [t for lvl, t, _p in book.toc if lvl == 1]
        self.assertIn("1. Understanding LLM", l1_titles)
        self.assertIn("2. Working with Text Data", l1_titles)
        self.assertIn("4. Implementing a GPT model", l1_titles)
        self.assertIn("5. Pretraining on Unlabeled Data", l1_titles)
        self.assertIn("6. Fine-tuning for classification", l1_titles)
        self.assertIn("7. Fine-tuning to follow instructions", l1_titles)

    def test_blank_verso_page_with_white_bg_or_margin_number_is_blank_not_vision(self) -> None:
        """Blank PDF verso pages containing a white background rect or only a margin rule/page number must return mode='blank'."""
        doc = pymupdf.open()
        # Page 0: blank white verso page with full-page white background fill + top margin rule
        p0 = doc.new_page(width=595, height=842)
        p0.draw_rect(pymupdf.Rect(0, 0, 595, 842), fill=(1, 1, 1), color=None)
        p0.draw_line((40, 48), (555, 48), color=(0.5, 0.5, 0.5), width=0.5)
        # Page 1: blank verso page with only a standalone bottom margin page number
        p1 = doc.new_page(width=595, height=842)
        p1.insert_text((290, 810), "13", fontsize=9, fontname="helv")
        pdf_bytes = doc.tobytes()
        doc.close()

        with temp_cache_dir():
            book = parser.open_pdf_lazy(pdf_bytes, "blank_verso.pdf")
            plan0 = pdf_layout.prepare_pdf_page_plan(book, 0, "Page 1", "Table of Contents", "Original", use_text_layer=True)
            plan1 = pdf_layout.prepare_pdf_page_plan(book, 1, "Page 2", "Table of Contents", "Original", use_text_layer=True)
            self.assertEqual(plan0.mode, "blank")
            self.assertEqual(plan1.mode, "blank")
            storage.delete_cached_book(book.book_id)

    def test_borderless_credits_key_value_block_extracts_directly_without_vision(self) -> None:
        """Copyright/credits pages with borderless 2-column key-value rows must extract directly, not trigger Vision."""
        doc = pymupdf.open()
        p = doc.new_page(width=595, height=842)
        credits = [
            ("Publisher", "Laurie Rosatone"),
            ("Editorial Director", "Don Fowley"),
            ("Development Editor", "Ryann Dannelly"),
            ("Freelance Developmental Editor", "Chris Nelson/Factotum"),
            ("Executive Marketing Manager", "Glenn Wilson"),
            ("Senior Content Manager", "Valerie Zaborski"),
            ("Senior Production Editor", "Ken Santor"),
            ("Media Specialist", "Ashley Patterson"),
            ("Cover Designer", "Tom Nery"),
        ]
        for idx, (role, name) in enumerate(credits):
            y = 75 + idx * 14
            p.insert_text((85, y), role, fontsize=8.5, fontname="helv")
            p.insert_text((265, y), name, fontsize=8.5, fontname="helv")
        p.insert_text((85, 230), "This book was set in Palatino by the author using LaTeX.", fontsize=8.5, fontname="helv")
        p.insert_text((85, 250), "Copyright © 2018 John Wiley & Sons, Inc. All rights reserved.", fontsize=8.5, fontname="helv")
        pdf_bytes = doc.tobytes()
        doc.close()

        with temp_cache_dir():
            book = parser.open_pdf_lazy(pdf_bytes, "copyright_credits.pdf")
            plan = pdf_layout.prepare_pdf_page_plan(book, 0, "Page 6", "Copyright", "Original", use_text_layer=True)
            self.assertEqual(plan.mode, "direct-regions")
            md = pdf_layout.assemble_regions_markdown(plan.regions)
            self.assertIn("- **Publisher:** Laurie Rosatone", md)
            self.assertIn("- **Editorial Director:** Don Fowley", md)
            self.assertIn("- **Cover Designer:** Tom Nery", md)
            self.assertIn("This book was set in Palatino", md)
            storage.delete_cached_book(book.book_id)

    def test_toc_refinement_preserves_other_tab_pages_and_respects_delete(self) -> None:
        """#1 & #2: TOC refinement merges concurrent page deltas and never recreates a deleted book."""
        doc = pymupdf.open()
        for i in range(10):
            pg = doc.new_page(width=595, height=842)
            pg.insert_text((50, 70), f"Body page {i + 1}", fontsize=11)
        p0 = doc[0]
        p0.insert_text((50, 50), "Table of Contents", fontsize=14, fontname="hebo")
        for idx, (title, dest) in enumerate([("Chapter 1", 2), ("Chapter 2", 5), ("Chapter 3", 8)]):
            y = 90 + idx * 20
            p0.insert_text((60, y), title, fontsize=10)
            p0.insert_link({"kind": pymupdf.LINK_GOTO, "from": pymupdf.Rect(60, y - 10, 220, y + 3), "page": dest})
        pdf_bytes = doc.tobytes()
        doc.close()

        with temp_cache_dir():
            book_a = parser.open_pdf_lazy(pdf_bytes, "toc_race.pdf")
            book_a.toc = []
            storage.save_cached_book(book_a)

            # Simulate Tab B saving page 6 while Tab A refines the TOC.
            book_b = storage.load_cached_book(book_a.book_id)
            assert book_b is not None
            book_b.chapters[6] = Chapter(
                chapter_id=6,
                title="Page 7",
                sentences=[Sentence(0, "Tab B page six.", 0, 4)],
                is_parsed=True,
                rendered_html="<p>Tab B page six.</p>",
            )
            storage.save_cached_chapter(book_b, 6)

            async def _fake_toc_llm(rows_spec, **_kw):
                return {idx: (0, "H") for idx, *_ in rows_spec}

            with mock.patch.object(parser, "llm_refine_toc_items_async", side_effect=_fake_toc_llm):
                updated = asyncio.run(
                    parser.refine_book_toc_with_llm_async(
                        book_a,
                        [0],
                        llm_config=config.LLMConfig(url="http://mock:8080"),
                    )
                )
            self.assertTrue(updated)
            reloaded = storage.load_cached_book(book_a.book_id)
            assert reloaded is not None
            self.assertTrue(reloaded.chapters[6].is_parsed)
            self.assertEqual(reloaded.chapters[6].sentences[0].text, "Tab B page six.")

            # #2: Deleting book during TOC refinement must NOT recreate it on disk.
            book_a.toc = []
            parser._refined_toc_cache.clear()

            async def _deleting_toc_llm(rows_spec, **_kw):
                storage.delete_cached_book(book_a.book_id)
                return {idx: (0, "H") for idx, *_ in rows_spec}

            with mock.patch.object(parser, "llm_refine_toc_items_async", side_effect=_deleting_toc_llm):
                updated2 = asyncio.run(
                    parser.refine_book_toc_with_llm_async(
                        book_a,
                        [0],
                        llm_config=config.LLMConfig(url="http://mock:8080"),
                    )
                )
            self.assertFalse(updated2)
            self.assertFalse(storage.book_cache_dir(book_a.book_id).exists())

    def test_failed_parse_tasks_do_not_leak_and_dedup_chapters_are_independent(self) -> None:
        """#3 & #8: Failed parse tasks evict cleanly from _inflight_page_parses; deduped tabs get distinct Chapters."""
        doc = pymupdf.open()
        for i in range(2):
            pg = doc.new_page(width=595, height=842)
            pg.insert_text((50, 80), f"Sample body paragraph on page {i + 1} for deduplication testing.", fontsize=11)
        pdf_bytes = doc.tobytes()
        doc.close()
        with temp_cache_dir():
            book1 = parser.open_pdf_lazy(pdf_bytes, "leak_test.pdf")
            book2 = parser.open_pdf_lazy(pdf_bytes, "leak_test.pdf")

            async def _fail_impl(*_a, **_kw):
                raise RuntimeError("LLM down")

            parser._inflight_page_parses.clear()
            with mock.patch.object(parser, "_parse_pdf_page_impl", side_effect=_fail_impl):
                for _ in range(10):
                    with self.assertRaises(RuntimeError):
                        asyncio.run(parser.parse_pdf_page_async(book1, 0))
            self.assertEqual(len(parser._inflight_page_parses), 0)

            # #8: Two tabs deduplicating page 0 get independent mutable Chapter instances.
            async def _run_dedup():
                return await asyncio.gather(
                    parser.parse_pdf_page_async(book1, 0, llm_config=config.LLMConfig(url="")),
                    parser.parse_pdf_page_async(book2, 0, llm_config=config.LLMConfig(url="")),
                )

            ch1, ch2 = asyncio.run(_run_dedup())
            self.assertIsNot(ch1, ch2)
            ch1.is_parsed = False
            self.assertTrue(ch2.is_parsed)
            storage.delete_cached_book(book1.book_id)

    def test_tts_generation_sync_loading_reset_search_cache_and_cross_tab_annotations(self) -> None:
        """#4, #5, #6, #7, #9: TTS sync/loading, search cache identity, annotation 3-way merge, and glossary translation."""
        # #4 & #5: Verify play() receives synth_generation after pause, and render_chapter clears is_synthesizing.
        from reader_ui.session import ReaderSession

        js_calls: list[str] = []

        class _DummyBtn:
            def props(self, *_a, **_kw):
                pass

        class _DummySession(ReaderSession):
            def __init__(self) -> None:
                self.state = config.ReaderState()
                self.state.book = Book(
                    book_id="b1",
                    title="T",
                    source_format="epub",
                    chapters=[
                        Chapter(0, "C1", [Sentence(0, "Hello world.", 0, 2)], is_parsed=True),
                        Chapter(1, "C2", [Sentence(0, "Second chapter.", 0, 2)], is_parsed=True),
                    ],
                )
                self.state.loaded_synth = type(
                    "Synth", (), {"book_id": "b1", "chapter_id": 0, "sentence_id": 0, "voice": self.state.voice}
                )()
                self.state.is_playing = True
                self.state.synth_generation = 5
                self.is_synthesizing = True
                self.play_btn = _DummyBtn()
                self.nav_back = []
                self.nav_forward = []
                self.pending_pages = set()
                self.active_workers = {}
                self.book_title_label = type("L", (), {"set_text": lambda *_a: None})()

            def js(self, code: str) -> None:
                js_calls.append(code)

            def _maybe_schedule_hc_sync(self) -> None:
                pass

            def prefetch_next(self, lookahead: int = 3) -> None:
                pass

            def _sync_canvas_format(self) -> None:
                pass

            def _set_active_chapter_button(self, _i: int) -> None:
                pass

            def update_page_nav(self) -> None:
                pass

        sess = _DummySession()
        # Pause increments synth_generation to 6 and clears is_synthesizing
        asyncio.run(sess.toggle_play())
        self.assertEqual(sess.state.synth_generation, 6)
        self.assertFalse(sess.is_synthesizing)
        # Resume passes gen=6 to JS play(6) so audio-ended matches!
        asyncio.run(sess.toggle_play())
        self.assertTrue(any("window.minReader.play(6)" in c for c in js_calls))

        # #5: Navigating to chapter 1 during synthesis clears is_synthesizing
        sess.is_synthesizing = True
        asyncio.run(sess.render_chapter(1, record_history=False))
        self.assertFalse(sess.is_synthesizing)

        # #6: Search cache returns fresh text when chapter is replaced at the same index
        ann_mixin = AnnotationsMixin()
        ann_mixin.state = config.ReaderState()
        ch_old = Chapter(0, "P1", [Sentence(0, "old alpha text", 0, 3)], is_parsed=True)
        ch_new = Chapter(0, "P1", [Sentence(0, "new beta text", 0, 3)], is_parsed=True)
        joined_old, _ = ann_mixin._get_chapter_search_entry("b1", 0, ch_old)
        self.assertIn("alpha", joined_old)
        joined_new, _ = ann_mixin._get_chapter_search_entry("b1", 0, ch_new)
        self.assertIn("beta", joined_new)
        self.assertNotIn("alpha", joined_new)

        # #7: Cross-tab 3-way annotation merge retains bookmarks from both tabs & honors deletes
        with temp_cache_dir():
            bid = "a" * 64
            base = {"bookmarks": [], "highlights": []}
            up_b1, del_b1, up_h1, del_h1 = storage.diff_annotations(
                base,
                {"bookmarks": [{"chapter_idx": 5, "label": "P6"}], "highlights": []},
            )
            storage.apply_annotation_deltas(
                bid,
                upsert_bookmarks=up_b1,
                delete_bookmarks=del_b1,
                upsert_highlights=up_h1,
                delete_highlights=del_h1,
            )
            up_b2, del_b2, up_h2, del_h2 = storage.diff_annotations(
                base,
                {"bookmarks": [{"chapter_idx": 10, "label": "P11"}], "highlights": []},
            )
            storage.apply_annotation_deltas(
                bid,
                upsert_bookmarks=up_b2,
                delete_bookmarks=del_b2,
                upsert_highlights=up_h2,
                delete_highlights=del_h2,
            )
            loaded = storage.load_annotations(bid)
            bm_idxs = {b["chapter_idx"] for b in loaded["bookmarks"]}
            self.assertEqual(bm_idxs, {5, 10})
            # Deleting bookmark 5 with base containing {5} removes 5 while keeping 10
            up_b3, del_b3, up_h3, del_h3 = storage.diff_annotations(
                {"bookmarks": [{"chapter_idx": 5}], "highlights": []},
                {"bookmarks": [], "highlights": []},
            )
            storage.apply_annotation_deltas(
                bid,
                upsert_bookmarks=up_b3,
                delete_bookmarks=del_b3,
                upsert_highlights=up_h3,
                delete_highlights=del_h3,
            )
            loaded2 = storage.load_annotations(bid)
            self.assertEqual({b["chapter_idx"] for b in loaded2["bookmarks"]}, {10})

        # #9: Failed glossary translation raises instead of caching English text under Spanish
        doc = pymupdf.open()
        p = doc.new_page(width=595, height=842)
        p.insert_text((50, 60), "Glossary", fontsize=16, fontname="hebo")
        for idx, (term, dfn) in enumerate([("API", "Interface."), ("CPU", "Processor."), ("GPU", "Graphics."), ("RAM", "Memory.")]):
            p.insert_text((50, 100 + idx * 20), f"{term}  {dfn}", fontsize=10)
        g_bytes = doc.tobytes()
        doc.close()
        with temp_cache_dir():
            g_book = parser.open_pdf_lazy(g_bytes, "gloss_es.pdf")

            async def _fail_es(*_a, **_kw):
                raise RuntimeError("LLM offline")

            with mock.patch.object(parser, "llm_format_glossary_page_async", side_effect=_fail_es):
                with self.assertRaises(RuntimeError):
                    asyncio.run(
                        parser.parse_pdf_page_async(
                            g_book,
                            0,
                            llm_config=config.LLMConfig(url="http://mock:8080"),
                            target_language="Spanish",
                        )
                    )
            self.assertFalse(g_book.chapters[0].is_parsed)
            storage.delete_cached_book(g_book.book_id)

    def test_perf_optimizations_discovery_cache_single_toc_llm_bootstrap_cancel_and_lockfree_gen(self) -> None:
        """#10, #11, #13, #14: Cached discovery, single TOC LLM call, tracked bootstrap cancel, non-blocking generation."""
        # #14: get_book_generation() must not block when cache_write_lock is held by another thread.
        acquired = threading.Event()
        release = threading.Event()

        def _hold_write_lock() -> None:
            with storage.cache_write_lock:
                acquired.set()
                release.wait(timeout=3.0)

        holder = threading.Thread(target=_hold_write_lock, daemon=True)
        holder.start()
        self.assertTrue(acquired.wait(timeout=2.0))
        try:
            t0 = time.perf_counter()
            gen = storage.get_book_generation("nonexistent_book")
            elapsed = time.perf_counter() - t0
            self.assertEqual(gen, 0)
            self.assertLess(elapsed, 0.25)
        finally:
            release.set()
            holder.join(timeout=2.0)

        # #10 & #11: Strict heading hint ('Database indexing' ignored), cached discovery, and 1 TOC LLM call (not 2).
        self.assertIsNone(parser._STRUCTURED_GROUP_HINT_RE.match("Database indexing"))
        self.assertIsNotNone(parser._STRUCTURED_GROUP_HINT_RE.match("Index"))
        self.assertIsNotNone(parser._STRUCTURED_GROUP_HINT_RE.match("Table of Contents"))
        self.assertIsNotNone(parser._STRUCTURED_GROUP_HINT_RE.match("Glossary"))

        doc = pymupdf.open()
        for i in range(8):
            pg = doc.new_page(width=595, height=842)
            pg.insert_text((50, 70), f"Body page {i + 1}", fontsize=11)
        p0 = doc[0]
        p0.insert_text((50, 50), "Table of Contents", fontsize=14, fontname="hebo")
        for idx, (title, dest) in enumerate([("Chapter 1", 2), ("Chapter 2", 4), ("Chapter 3", 6), ("Chapter 4", 7)]):
            y = 90 + idx * 20
            p0.insert_text((60, y), title, fontsize=10)
            p0.insert_link({"kind": pymupdf.LINK_GOTO, "from": pymupdf.Rect(60, y - 10, 220, y + 3), "page": dest})
        pdf_bytes = doc.tobytes()
        doc.close()

        with temp_cache_dir():
            book = parser.open_pdf_lazy(pdf_bytes, "perf_toc.pdf", save_cover=True)
            book.toc = []
            storage.save_cached_book(book)

            # First discovery scans and persists into BookProfile.structured_pages; second call uses cache (0 classify calls).
            found1 = parser.discover_structured_pdf_pages(book)
            self.assertIn(0, found1["toc"])
            with mock.patch.object(parser, "classify_pdf_page", side_effect=AssertionError("should use cached discovery")):
                found2 = parser.discover_structured_pdf_pages(book)
            self.assertEqual(found1, found2)

            # #11: refine_book_toc_with_llm_async invokes llm_refine_toc_items_async only ONCE per TOC page.
            llm_calls = 0

            async def _counting_toc_llm(rows_spec, **_kw):
                nonlocal llm_calls
                llm_calls += 1
                return {idx: (0, "H") for idx, *_ in rows_spec}

            parser._refined_toc_cache.clear()
            with mock.patch.object(parser, "llm_refine_toc_items_async", side_effect=_counting_toc_llm):
                updated = asyncio.run(
                    parser.refine_book_toc_with_llm_async(
                        book,
                        [0],
                        llm_config=config.LLMConfig(url="http://mock:8080"),
                    )
                )
            self.assertTrue(updated)
            self.assertEqual(llm_calls, 1)
            storage.delete_cached_book(book.book_id)

        # #13: _cancel_parse_tasks cancels and clears tracked _bootstrap_task.
        async def _verify_bootstrap_cancel() -> None:
            class _Q(ParseQueueMixin):
                def __init__(self) -> None:
                    self.pending_pages = set()
                    self.force_vision_pages = set()
                    self.active_workers = {}
                    self.page_waiters = {}
                    self._bootstrap_task = asyncio.create_task(asyncio.sleep(60))

                def _update_header_status(self, **_kw) -> None:
                    pass

            q = _Q()
            t = q._bootstrap_task
            q._cancel_parse_tasks()
            self.assertIsNone(q._bootstrap_task)
            with self.assertRaises(asyncio.CancelledError):
                await t

        asyncio.run(_verify_bootstrap_cancel())

    def test_reliability_fixes_annotations_skeleton_persistence_seek_lang_and_pause(self) -> None:
        """#1-#7: Record-level annotation merge/rebase, Original PDF skeleton, cache-write rollback, seek gen, lang race, TOC pause."""
        # #1: Tab B adding bm 10 must NOT overwrite Tab A's edited note on bm 5!
        with temp_cache_dir():
            bid = "b" * 64
            initial = {"bookmarks": [{"chapter_idx": 5, "label": "P6", "note": "orig"}], "highlights": []}
            storage.apply_annotation_deltas(bid, upsert_bookmarks={5: initial["bookmarks"][0]})
            # Tab A edits bm 5's note
            up_ba, del_ba, up_ha, del_ha = storage.diff_annotations(
                initial,
                {"bookmarks": [{"chapter_idx": 5, "label": "P6", "note": "tabA edited"}], "highlights": []},
            )
            storage.apply_annotation_deltas(
                bid,
                upsert_bookmarks=up_ba,
                delete_bookmarks=del_ba,
                upsert_highlights=up_ha,
                delete_highlights=del_ha,
            )
            # Tab B (still holding initial base) only adds bm 10 without editing bm 5
            up_bb, del_bb, up_hb, del_hb = storage.diff_annotations(
                initial,
                {
                    "bookmarks": [
                        {"chapter_idx": 5, "label": "P6", "note": "orig"},
                        {"chapter_idx": 10, "label": "P11", "note": ""},
                    ],
                    "highlights": [],
                },
            )
            storage.apply_annotation_deltas(
                bid,
                upsert_bookmarks=up_bb,
                delete_bookmarks=del_bb,
                upsert_highlights=up_hb,
                delete_highlights=del_hb,
            )
            loaded = storage.load_annotations(bid)
            by_idx = {b["chapter_idx"]: b for b in loaded["bookmarks"]}
            self.assertEqual(by_idx[5]["note"], "tabA edited")
            self.assertIn(10, by_idx)

            # #2: Adding then immediately removing a bookmark rebases queued save so bookmark is NOT left behind.
            async def _test_add_remove_rebase() -> None:
                ann = AnnotationsMixin()
                ann.in_library = False
                ann._last_bookmark_active = None
                ann.state = config.ReaderState()
                ann.state.book = Book(book_id=bid, title="T", source_format="epub")
                ann.book_annotations = {"bookmarks": [], "highlights": []}
                ann._annotations_base_snap = {"bookmarks": [], "highlights": []}
                ann._annotations_base_book_id = bid
                ann.bookmark_btn = type("B", (), {"props": lambda *_a, **_kw: None})()
                ann._push_highlights_to_client = lambda: None
                ann._refresh_notes_panel = lambda: None
                storage.book_annotations_path(bid).unlink(missing_ok=True)
                storage.apply_annotation_deltas(bid)
                # Add bm 7, let first save start in flight, then immediately remove bm 7
                ann.book_annotations["bookmarks"].append({"chapter_idx": 7, "label": "P8", "note": ""})
                ann._save_and_refresh_notes(highlights_changed=False)
                await asyncio.sleep(0)
                ann.book_annotations["bookmarks"].clear()
                ann._save_and_refresh_notes(highlights_changed=False)
                if ann._annotations_save_task is not None:
                    await ann._annotations_save_task
                final = storage.load_annotations(bid)
                self.assertEqual(final["bookmarks"], [])

            asyncio.run(_test_add_remove_rebase())

        # #3: PDF imported in Spanish preserves Original skeleton so reopening in Original or French succeeds.
        doc = pymupdf.open()
        pg = doc.new_page(width=595, height=842)
        pg.insert_text((50, 80), "Hello world body text.", fontsize=11)
        pdf_bytes = doc.tobytes()
        doc.close()
        with temp_cache_dir():
            es_book, _ = parser.parse_book_bytes(pdf_bytes, "spanish_import.pdf", target_language="Spanish")
            orig = storage.load_cached_book_or_default(es_book.book_id, "Original")
            fr = storage.load_cached_book_or_default(es_book.book_id, "French")
            self.assertIsNotNone(orig)
            self.assertIsNotNone(fr)
            assert orig is not None and fr is not None
            self.assertEqual(len(orig.chapters), 1)
            self.assertFalse(orig.chapters[0].is_parsed)
            self.assertFalse(fr.chapters[0].is_parsed)

            # #4: Failed save_cached_chapter rolls back book.chapters[0] so page stays unparsed and retryable.
            with mock.patch.object(parser, "save_cached_chapter", side_effect=OSError("disk full")):
                with self.assertRaises(OSError):
                    asyncio.run(
                        parser.parse_pdf_page_async(orig, 0, llm_config=config.LLMConfig(url=""))
                    )
            self.assertFalse(orig.chapters[0].is_parsed)
            # Retry succeeds and persists
            ch = asyncio.run(parser.parse_pdf_page_async(orig, 0, llm_config=config.LLMConfig(url="")))
            self.assertTrue(ch.is_parsed)
            self.assertTrue(orig.chapters[0].is_parsed)
            storage.delete_cached_book(es_book.book_id)

        # #5 & #6: seek_to_word on already-loaded sentence increments synth_generation; rapid language switches don't race.
        from reader_ui.session import ReaderSession

        js_calls: list[str] = []

        class _Sess(ReaderSession):
            def __init__(self) -> None:
                self.state = config.ReaderState()
                self.in_library = False
                self.book_generation = 1
                self.state.book = Book(
                    book_id="c" * 64,
                    title="T",
                    source_format="pdf",
                    chapters=[Chapter(0, "P1", [Sentence(0, "First sentence.", 0, 2)], is_parsed=True)],
                )
                self.state.loaded_synth = type(
                    "S",
                    (),
                    {
                        "book_id": "c" * 64,
                        "chapter_id": 0,
                        "sentence_id": 0,
                        "voice": self.state.voice,
                        "timings": [type("T", (), {"word_id": 0, "start_sec": 0.0})()],
                    },
                )()
                self.state.synth_generation = 10
                self.is_synthesizing = True
                self.play_btn = type("B", (), {"props": lambda *_a, **_kw: None})()

            def js(self, code: str) -> None:
                js_calls.append(code)

            def _cancel_all_work(self) -> None:
                pass

            def refresh_chapter_list(self) -> None:
                pass

            async def render_book_view(self, _idx: int) -> None:
                pass

        s = _Sess()
        asyncio.run(s.seek_to_word(0, auto_play=True))
        self.assertEqual(s.state.synth_generation, 11)
        self.assertFalse(s.is_synthesizing)
        self.assertTrue(any("seekWithinCurrent(0.0000, 0, 0, true, 11)" in c for c in js_calls))

        # #6: Out-of-order language change (Spanish slow, French fast) leaves French active, not Spanish.
        async def _test_lang_race() -> None:
            gate = asyncio.Event()
            orig_load = storage.load_cached_book

            def _slow_load(bid: str, lang: str = "Original"):
                if lang == "Spanish":
                    # Block briefly so French finishes first
                    time.sleep(0.08)
                return None

            with (
                mock.patch("reader_ui.session.flush_pending_saves", lambda: None),
                mock.patch("reader_ui.session.load_cached_book", side_effect=_slow_load),
                mock.patch("reader_ui.session.has_pdf_source", lambda _b: True),
                mock.patch("reader_ui.session.save_settings", lambda _st: None),
            ):
                t_es = asyncio.create_task(s.on_language_change(type("E", (), {"value": "Spanish"})()))
                await asyncio.sleep(0.01)
                t_fr = asyncio.create_task(s.on_language_change(type("E", (), {"value": "French"})()))
                await asyncio.gather(t_es, t_fr)
            self.assertEqual(s.state.target_language, "French")
            _ = (gate, orig_load)

        asyncio.run(_test_lang_race())

        # #7: Pausing stops refine_book_toc_with_llm_async before starting subsequent TOC pages.
        started_pages: list[int] = []
        paused = False

        async def _fake_parse(_b: Book, p_idx: int) -> None:
            nonlocal paused
            started_pages.append(p_idx)
            paused = True  # User clicks Pause while page 0 is parsing

        toc_book = Book(
            book_id="d" * 64,
            title="TOC",
            source_format="pdf",
            chapters=[Chapter(i, f"Page {i + 1}", is_parsed=False) for i in range(4)],
        )
        res = asyncio.run(
            parser.refine_book_toc_with_llm_async(
                toc_book,
                [0, 1, 2],
                llm_config=config.LLMConfig(url="http://mock:8080"),
                should_stop=lambda: paused,
                parse_page_fn=_fake_parse,
            )
        )
        self.assertFalse(res)
        self.assertEqual(started_pages, [0])

    def test_toc_failure_caches_deterministic_and_join_prose_tail_and_library_gc(self) -> None:
        """#8, #9, #10: Failed TOC LLM isn't retried twice; join_prose_lines handles hyphens/URLs; show_library clears caches."""
        # #8: When first TOC LLM call fails, refine_book_toc_with_llm_async reuses cached deterministic items (1 call total).
        doc = pymupdf.open()
        for i in range(8):
            pg = doc.new_page(width=595, height=842)
            pg.insert_text((50, 70), f"Body page {i + 1}", fontsize=11)
        p0 = doc[0]
        p0.insert_text((50, 50), "Table of Contents", fontsize=14, fontname="hebo")
        for idx, (title, dest) in enumerate([("Chapter 1", 2), ("Chapter 2", 4), ("Chapter 3", 6), ("Chapter 4", 7)]):
            y = 90 + idx * 20
            p0.insert_text((60, y), title, fontsize=10)
            p0.insert_link({"kind": pymupdf.LINK_GOTO, "from": pymupdf.Rect(60, y - 10, 220, y + 3), "page": dest})
        pdf_bytes = doc.tobytes()
        doc.close()

        with temp_cache_dir():
            book = parser.open_pdf_lazy(pdf_bytes, "toc_fail_once.pdf")
            book.toc = []
            storage.save_cached_book(book)
            calls = 0

            async def _fail_toc_llm(*_a, **_kw):
                nonlocal calls
                calls += 1
                raise RuntimeError("LLM offline")

            parser._refined_toc_cache.clear()
            with mock.patch.object(parser, "llm_refine_toc_items_async", side_effect=_fail_toc_llm):
                updated = asyncio.run(
                    parser.refine_book_toc_with_llm_async(
                        book,
                        [0],
                        llm_config=config.LLMConfig(url="http://mock:8080"),
                    )
                )
            self.assertTrue(updated)
            self.assertEqual(calls, 1)
            storage.delete_cached_book(book.book_id)

        # #9: join_prose_lines preserves de-hyphenation, keep-hyphen prefixes, and URL stitching.
        self.assertEqual(pdf_layout.join_prose_lines("A long para with computa-", "tion here."), "A long para with computation here.")
        self.assertEqual(pdf_layout.join_prose_lines("Uses self-", "attention."), "Uses self-attention.")
        self.assertEqual(pdf_layout.join_prose_lines("Visit https://example.com/", "docs"), "Visit https://example.com/docs")
        self.assertEqual(pdf_layout.join_prose_lines("Visit *https://example.com/*", "*docs*"), "Visit *https://example.com/docs*")

    def test_reimport_preserves_original_overlapping_ann_deltas_failed_write_progress_and_resume_bootstrap(self) -> None:
        """Final 4 reliability regressions: preserve Original on reimport, op-delta annotations, progress count on write fail, resume bootstrap."""
        doc = pymupdf.open()
        for i in range(2):
            pg = doc.new_page(width=595, height=842)
            pg.insert_text((50, 80), f"Original page {i + 1} content.", fontsize=11)
        pdf_bytes = doc.tobytes()
        doc.close()

        with temp_cache_dir():
            # #1a: Reimporting a PDF in Spanish must NOT wipe already-parsed Original pages.
            orig_book, _ = parser.parse_book_bytes(pdf_bytes, "reimport.pdf", target_language="Original")
            asyncio.run(parser.parse_pdf_page_async(orig_book, 0, llm_config=config.LLMConfig(url="")))
            asyncio.run(parser.parse_pdf_page_async(orig_book, 1, llm_config=config.LLMConfig(url="")))
            _es_book, _ = parser.parse_book_bytes(pdf_bytes, "reimport.pdf", target_language="Spanish")
            reloaded_orig = storage.load_cached_book(orig_book.book_id, "Original")
            assert reloaded_orig is not None
            self.assertEqual(sum(1 for c in reloaded_orig.chapters if c.is_parsed), 2)

            # #1b: Recover older translation-only cache (no original.json) when opening in Original.
            storage.book_cache_path(orig_book.book_id, "Original").unlink(missing_ok=True)
            recovered = storage.load_cached_book_or_default(orig_book.book_id, "Original")
            self.assertIsNotNone(recovered)
            assert recovered is not None
            self.assertEqual(len(recovered.chapters), 2)
            self.assertTrue(all(not c.is_parsed for c in recovered.chapters))
            storage.delete_cached_book(orig_book.book_id)

            # #2: Overlapping saves across tabs (Tab A adds 1, Tab B adds 2, Tab A adds 3) -> {1, 2, 3}.
            async def _test_overlapping_tabs() -> None:
                bid = "e" * 64
                ann = AnnotationsMixin()
                ann.in_library = False
                ann._last_bookmark_active = None
                ann.state = config.ReaderState()
                ann.state.book = Book(book_id=bid, title="T", source_format="epub")
                ann.book_annotations = {"bookmarks": [], "highlights": []}
                ann._annotations_base_snap = {"bookmarks": [], "highlights": []}
                ann._annotations_base_book_id = bid
                ann.bookmark_btn = type("B", (), {"props": lambda *_a, **_kw: None})()
                ann._push_highlights_to_client = lambda: None
                ann._refresh_notes_panel = lambda: None
                storage.apply_annotation_deltas(bid)

                # Tab A adds bm 1 (starts saving in flight)
                ann.book_annotations["bookmarks"].append({"chapter_idx": 1, "label": "P2", "note": ""})
                ann._save_and_refresh_notes(highlights_changed=False)
                # Tab B writes bm 2 directly to disk while Tab A's save 1 is in flight
                storage.apply_annotation_deltas(bid, upsert_bookmarks={2: {"chapter_idx": 2, "label": "P3", "note": ""}})
                # Tab A adds bm 3 before save 1 finishes
                ann.book_annotations["bookmarks"].append({"chapter_idx": 3, "label": "P4", "note": ""})
                ann._save_and_refresh_notes(highlights_changed=False)
                if ann._annotations_save_task is not None:
                    await ann._annotations_save_task
                final = storage.load_annotations(bid)
                self.assertEqual({b["chapter_idx"] for b in final["bookmarks"]}, {1, 2, 3})

            asyncio.run(_test_overlapping_tabs())

            # #3: Failed atomic_write_json must NOT inflate _parsed_page_sets or commit book.chapters[0].
            fail_book, _ = parser.parse_book_bytes(pdf_bytes, "fail_write.pdf", target_language="Original")
            lang_key = (fail_book.book_id, storage._lang_slug("Original"))
            storage._parsed_page_sets.pop(lang_key, None)
            with mock.patch.object(storage, "atomic_write_json", side_effect=OSError("disk full")):
                with self.assertRaises(OSError):
                    asyncio.run(parser.parse_pdf_page_async(fail_book, 0, llm_config=config.LLMConfig(url="")))
            self.assertFalse(fail_book.chapters[0].is_parsed)
            self.assertNotIn(0, storage._parsed_page_sets.get(lang_key, set()))
            storage.delete_cached_book(fail_book.book_id)

        # #4: Pausing cancels _bootstrap_task; resuming restarts _bootstrap_structured_pages_bg.
        async def _test_pause_resume_bootstrap() -> None:
            restarted = asyncio.Event()

            class _PQ(ParseQueueMixin):
                def __init__(self) -> None:
                    self.parse_paused = False
                    self.lookup_inflight = 0
                    self.state = config.ReaderState()
                    self.state.background_parse = False
                    self.state.book = Book(
                        book_id="f" * 64,
                        title="P",
                        source_format="pdf",
                        chapters=[Chapter(0, "Page 1", is_parsed=False)],
                        pdf_bytes=pdf_bytes,
                    )
                    self.pending_pages = set()
                    self.force_vision_pages = set()
                    self.active_workers = {}
                    self.page_waiters = {}
                    self._bootstrap_task = asyncio.create_task(asyncio.sleep(60))

                async def _bootstrap_structured_pages_bg(self, _book: Book) -> None:
                    restarted.set()

                def _update_header_status(self, **_kw) -> None:
                    pass

            pq = _PQ()
            first_task = pq._bootstrap_task
            await pq.toggle_parse_pause()  # Pause
            self.assertTrue(pq.parse_paused)
            self.assertIsNone(pq._bootstrap_task)
            with self.assertRaises(asyncio.CancelledError):
                await first_task
            await pq.toggle_parse_pause()  # Resume
            self.assertFalse(pq.parse_paused)
            await asyncio.wait_for(restarted.wait(), timeout=2.0)

        asyncio.run(_test_pause_resume_bootstrap())

    def test_annotation_retry_on_failure_multi_book_queues_and_per_lang_library_progress(self) -> None:
        """Extended edge cases: failed annotation retry, per-book pending queues, and per-language library progress."""
        with temp_cache_dir():
            # #1 & #2: Temporary failure retains bm 1 for retry; switching books keeps Book A's queued save.
            async def _test_ann_retry_and_book_switch() -> None:
                bid_a = "1" * 64
                bid_b = "2" * 64
                ann = AnnotationsMixin()
                ann.in_library = False
                ann._last_bookmark_active = None
                ann.state = config.ReaderState()
                ann.state.book = Book(book_id=bid_a, title="A", source_format="epub")
                ann.book_annotations = {"bookmarks": [], "highlights": []}
                ann._annotations_base_snap = {"bookmarks": [], "highlights": []}
                ann._annotations_base_book_id = bid_a
                ann._pending_annotations_saves = {}
                ann.bookmark_btn = type("B", (), {"props": lambda *_a, **_kw: None})()
                ann._push_highlights_to_client = lambda: None
                ann._refresh_notes_panel = lambda: None

                # First save fails transiently -> bm 1 must remain queued
                ann.book_annotations["bookmarks"].append({"chapter_idx": 1, "label": "P2", "note": ""})
                with mock.patch("reader_ui.annotations.apply_annotation_deltas", side_effect=OSError("temp io")):
                    ann._save_and_refresh_notes(highlights_changed=False)
                    if ann._annotations_save_task is not None:
                        await ann._annotations_save_task
                self.assertIn(bid_a, ann._pending_annotations_saves)

                # Switch to Book B and add bm 4 while Book A's bm 1 is still pending -> BOTH must persist!
                ann.state.book = Book(book_id=bid_b, title="B", source_format="epub")
                ann.book_annotations = {"bookmarks": [{"chapter_idx": 4, "label": "P5", "note": ""}], "highlights": []}
                ann._annotations_base_snap = {"bookmarks": [], "highlights": []}
                ann._annotations_base_book_id = bid_b
                ann._save_and_refresh_notes(highlights_changed=False)
                if ann._annotations_save_task is not None:
                    await ann._annotations_save_task

                saved_a = storage.load_annotations(bid_a)
                saved_b = storage.load_annotations(bid_b)
                self.assertEqual({b["chapter_idx"] for b in saved_a["bookmarks"]}, {1})
                self.assertEqual({b["chapter_idx"] for b in saved_b["bookmarks"]}, {4})

            asyncio.run(_test_ann_retry_and_book_switch())

            # #3: Per-language library progress (Original=2/3, Spanish=0/3 after importing Spanish).
            doc = pymupdf.open()
            for i in range(3):
                pg = doc.new_page(width=595, height=842)
                pg.insert_text((50, 80), f"Page {i + 1} prose content.", fontsize=11)
            pdf_bytes = doc.tobytes()
            doc.close()

            orig_book, _ = parser.parse_book_bytes(pdf_bytes, "lang_prog.pdf", target_language="Original")
            asyncio.run(parser.parse_pdf_page_async(orig_book, 0, llm_config=config.LLMConfig(url="")))
            asyncio.run(parser.parse_pdf_page_async(orig_book, 1, llm_config=config.LLMConfig(url="")))
            storage.flush_pending_saves()
            _es_book, _ = parser.parse_book_bytes(pdf_bytes, "lang_prog.pdf", target_language="Spanish")
            storage.flush_pending_saves()

            orig_list = storage.list_cached_books("Original")
            es_list = storage.list_cached_books("Spanish")
            self.assertEqual(orig_list[0]["parsed_chapters"], 2)
            self.assertEqual(es_list[0]["parsed_chapters"], 0)
            storage.delete_cached_book(orig_book.book_id)

    def test_auto_retry_isolation_gen_discard_concurrent_lang_meta_and_library_lang_refresh(self) -> None:
        """Final 5 edge cases: auto retry, per-book isolation, obsolete gen discard, per-lang meta queue, library lang refresh."""
        with temp_cache_dir():
            # #1, #2, #3: Auto-retry succeeds after 1 transient error; failing book A doesn't block book B; deleted book gen discards stale deltas.
            async def _test_ann_resilience() -> None:
                bid_retry = "3" * 64
                bid_fail = "4" * 64
                bid_ok = "5" * 64
                bid_del = "6" * 64
                ann = AnnotationsMixin()
                ann.in_library = False
                ann._last_bookmark_active = None
                ann.state = config.ReaderState()
                ann.state.book = Book(book_id=bid_retry, title="R", source_format="epub")
                ann.book_annotations = {"bookmarks": [], "highlights": []}
                ann._annotations_base_snap = {"bookmarks": [], "highlights": []}
                ann._annotations_base_book_id = bid_retry
                ann._pending_annotations_saves = {}
                ann.bookmark_btn = type("B", (), {"props": lambda *_a, **_kw: None})()
                ann._push_highlights_to_client = lambda: None
                ann._refresh_notes_panel = lambda: None

                real_apply = storage.apply_annotation_deltas
                retry_attempts = 0

                def _flaky_apply(book_id: str, **kw):
                    nonlocal retry_attempts
                    if book_id == bid_fail:
                        raise OSError("persistent error")
                    if book_id == bid_retry:
                        retry_attempts += 1
                        if retry_attempts == 1:
                            raise OSError("transient error")
                    return real_apply(book_id, **kw)

                # Queue all 4 books: bid_fail (always fails), bid_ok (succeeds), bid_retry (fails once then auto-retries), bid_del (obsolete gen)
                ann._pending_annotations_saves[bid_fail] = ({1: {"chapter_idx": 1, "label": "P2", "note": ""}}, set(), {}, set(), storage.get_book_generation(bid_fail))
                ann._pending_annotations_saves[bid_ok] = ({2: {"chapter_idx": 2, "label": "P3", "note": ""}}, set(), {}, set(), storage.get_book_generation(bid_ok))
                ann._pending_annotations_saves[bid_retry] = ({3: {"chapter_idx": 3, "label": "P4", "note": ""}}, set(), {}, set(), storage.get_book_generation(bid_retry))
                stale_gen = storage.get_book_generation(bid_del)
                ann._pending_annotations_saves[bid_del] = ({9: {"chapter_idx": 9, "label": "P10", "note": ""}}, set(), {}, set(), stale_gen)
                storage.delete_cached_book(bid_del)  # Increments generation -> stale_gen is now obsolete!

                with mock.patch("reader_ui.annotations.apply_annotation_deltas", side_effect=_flaky_apply):
                    await ann._flush_annotations_saves()

                # #1: bid_retry auto-retried and saved bm 3 without needing another user edit
                self.assertEqual({b["chapter_idx"] for b in storage.load_annotations(bid_retry)["bookmarks"]}, {3})
                # #2: bid_ok saved bm 2 even though bid_fail failed persistently
                self.assertEqual({b["chapter_idx"] for b in storage.load_annotations(bid_ok)["bookmarks"]}, {2})
                # #3: bid_del was discarded (not resurrected) and removed from pending queue
                self.assertEqual(storage.load_annotations(bid_del)["bookmarks"], [])
                self.assertNotIn(bid_del, ann._pending_annotations_saves)

            asyncio.run(_test_ann_resilience())

            # #4: Concurrent debounced meta saves for Original and Spanish do NOT overwrite each other.
            doc = pymupdf.open()
            for i in range(2):
                pg = doc.new_page(width=595, height=842)
                pg.insert_text((50, 80), f"Page {i + 1} text.", fontsize=11)
            pdf_bytes = doc.tobytes()
            doc.close()

            b_orig, _ = parser.parse_book_bytes(pdf_bytes, "dual_lang.pdf", target_language="Original")
            b_es, _ = parser.parse_book_bytes(pdf_bytes, "dual_lang.pdf", target_language="Spanish")
            b_orig.chapters[0].is_parsed = True
            b_es.chapters[0].is_parsed = True
            storage.save_cached_chapter(b_orig, 0, "Original")
            storage.save_cached_chapter(b_es, 0, "Spanish")
            storage.flush_pending_saves()
            self.assertEqual(storage.list_cached_books("Original")[0]["parsed_chapters"], 1)
            self.assertEqual(storage.list_cached_books("Spanish")[0]["parsed_chapters"], 1)
            storage.delete_cached_book(b_orig.book_id)

        # #5: Changing language while in_library triggers _refresh_library_grid_async.
        from reader_ui.session import ReaderSession

        async def _test_lib_lang_refresh() -> None:
            refreshed = asyncio.Event()

            class _LibSess(ReaderSession):
                def __init__(self) -> None:
                    self.state = config.ReaderState()
                    self.in_library = True
                    self._lang_change_gen = 0

                async def _refresh_library_grid_async(self) -> None:
                    refreshed.set()

            ls = _LibSess()
            with mock.patch("reader_ui.session.save_settings", lambda _st: None):
                await ls.on_language_change(type("E", (), {"value": "Spanish"})())
            self.assertEqual(ls.state.target_language, "Spanish")
            await asyncio.wait_for(refreshed.wait(), timeout=2.0)

        asyncio.run(_test_lib_lang_refresh())

    def test_inline_superscript_footnote_markers_and_bottom_footnotes_rule(self) -> None:
        """Inline superscript footnote numbers render as <sup> (skipped by TTS) and bottom footnotes format under ---."""
        doc = pymupdf.open()
        p = doc.new_page(width=595, height=842)
        p.insert_text((72, 120), 'The model can be improved simply when more data is available."', fontsize=10.5, fontname="helv")
        # Two separate superscript spans with a gap between "1," and "2"
        p.insert_text((376, 116), "1,", fontsize=6.5, fontname="helv")
        p.insert_text((388, 116), "2", fontsize=6.5, fontname="helv")
        p.insert_text((72, 134), "These are still the best practices for working with foundation models in production today.", fontsize=10.5, fontname="helv")
        p.insert_text((72, 148), "Faster and cheaper models continue to unlock new applications across every domain of work.", fontsize=10.5, fontname="helv")
        p.insert_text((72, 162), "Software engineering and applied machine learning keep evolving rapidly each year.", fontsize=10.5, fontname="helv")
        # Short left-aligned footnote separator rule
        p.draw_line((72, 680), (210, 680), color=(0.3, 0.3, 0.3), width=0.8)
        p.insert_text((72, 700), "1 An author of the AlexNet paper, Ilya Sutskever, went on to cofound OpenAI,", fontsize=8.5, fontname="helv")
        p.insert_text((82, 712), "turning this lesson into reality with GPT models.", fontsize=8.5, fontname="helv")
        # Separate number span with spatial gap (no literal space char, like O'Reilly PDFs)
        p.insert_text((72, 730), "2", fontsize=8.0, fontname="helv")
        p.insert_text((82, 730), "Even my small project in 2017 used a language model to evaluate quality.", fontsize=8.5, fontname="helv")
        pdf_bytes = doc.tobytes()
        doc.close()

        with temp_cache_dir():
            book = parser.open_pdf_lazy(pdf_bytes, "footnotes_test.pdf")
            plan = pdf_layout.prepare_pdf_page_plan(book, 0, "Page 1", "", "Original", use_text_layer=True)
            self.assertEqual(plan.mode, "direct-regions")
            md = pdf_layout.assemble_regions_markdown(plan.regions)
            self.assertIn('<sup class="fn-ref">1, 2</sup>\n\nThese are still', md)
            self.assertIn("---", md)
            self.assertIn("<sup>1</sup> An author of the AlexNet paper", md)
            self.assertIn("turning this lesson into reality with GPT models.", md)
            self.assertIn("<sup>2</sup> Even my small project in 2017", md)

            ch = asyncio.run(parser.parse_pdf_page_async(book, 0, llm_config=config.LLMConfig(url="")))
            self.assertIn('<sup class="fn-ref">1, 2</sup>', ch.rendered_html)
            # TTS spoken sentences must NOT narrate the superscript footnote numbers "1, 2"
            spoken = " ".join(s.text for s in ch.sentences)
            self.assertNotIn("1, 2", spoken)
            storage.delete_cached_book(book.book_id)

    def test_angle_bracket_tokens_preserved_in_prose_and_tables(self) -> None:
        """Literal <BOS>/<EOS> tokens in PDF prose and tables survive Markdown -> HTML without disappearing."""
        doc = pymupdf.open()
        p = doc.new_page(width=595, height=842)
        # Draw a simple 2-column ruled table containing <BOS> and <EOS>
        x0, x1, x2 = 72, 280, 460
        ys = [100, 122, 144, 166]
        for y in ys:
            p.draw_line((x0, y), (x2, y), color=(0.3, 0.3, 0.3), width=0.6)
        for x in (x0, x1, x2):
            p.draw_line((x, ys[0]), (x, ys[-1]), color=(0.3, 0.3, 0.3), width=0.6)
        p.insert_text((78, 115), "Input (context)", fontsize=9.5, fontname="helv")
        p.insert_text((286, 115), "Output (next token)", fontsize=9.5, fontname="helv")
        p.insert_text((78, 137), "<BOS>", fontsize=9.5, fontname="helv")
        p.insert_text((286, 137), "I", fontsize=9.5, fontname="helv")
        p.insert_text((78, 159), "<BOS>, I, love", fontsize=9.5, fontname="helv")
        p.insert_text((286, 159), "<EOS>", fontsize=9.5, fontname="helv")
        # Body prose with <BOS>, <EOS>, and wrapped end-of-sequence
        p.insert_text((72, 210), "In Table 1-1, <BOS> and <EOS> mark the beginning and end of a sequence.", fontsize=10.5, fontname="helv")
        p.insert_text((72, 224), "Each marker is treated as one special token by the model. The end-of-", fontsize=10.5, fontname="helv")
        p.insert_text((72, 238), "sequence marker helps language models know when to end responses.", fontsize=10.5, fontname="helv")
        pdf_bytes = doc.tobytes()
        doc.close()

        with temp_cache_dir():
            book = parser.open_pdf_lazy(pdf_bytes, "angle_tokens.pdf")
            ch = asyncio.run(parser.parse_pdf_page_async(book, 0, llm_config=config.LLMConfig(url="")))
            self.assertIn("&lt;BOS&gt;", ch.rendered_html)
            self.assertIn("&lt;EOS&gt;", ch.rendered_html)
            spoken = " ".join(s.text for s in ch.sentences)
            self.assertIn("<BOS>", spoken)
            self.assertIn("<EOS>", spoken)
            self.assertIn("end-of-sequence", spoken)
            storage.delete_cached_book(book.book_id)

    def test_join_prose_lines_unicode_hyphens(self) -> None:
        """Unicode hyphens (U+2010/U+2011) and soft hyphens (U+00AD) at line breaks dehyphenate cleanly."""
        self.assertEqual(pdf_layout.join_prose_lines("data labeling is expen\u2010", "sive."), "data labeling is expensive.")
        self.assertEqual(pdf_layout.join_prose_lines("data labeling is expen\u2011", "sive."), "data labeling is expensive.")
        self.assertEqual(pdf_layout.join_prose_lines("data labeling is expen\u00ad", "sive."), "data labeling is expensive.")
        self.assertEqual(pdf_layout.join_prose_lines("the end-of\u2010", "sequence marker"), "the end-of-sequence marker")

    def test_bottom_footnote_above_footer_rule_not_stripped(self) -> None:
        """A bottom footnote above a full-width O'Reilly footer rule must not be stripped as a running footer."""
        doc = pymupdf.open()
        p = doc.new_page(width=595, height=842)
        p.insert_text((72, 120), "A language model encodes statistical information about one or more languages.", fontsize=10.5, fontname="helv")
        p.insert_text((72, 134), "Intuitively, this information tells us how likely a word is to appear in a context.", fontsize=10.5, fontname="helv")
        p.insert_text((72, 148), "For example, given the context My favorite color is blank, it predicts blue.", fontsize=10.5, fontname="helv")
        # Short footnote rule + full-width footer rule batched into ONE PDF drawing path
        shape = p.new_shape()
        shape.draw_line((72, 745), (170, 745))
        shape.draw_line((72, 785), (520, 785))
        shape.finish(color=(0.3, 0.3, 0.3), width=0.6)
        shape.commit()
        p.insert_text((72, 760), "1", fontsize=8.0, fontname="helv")
        p.insert_text((80, 760), "Short note.", fontsize=8.5, fontname="helv")
        p.insert_text((72, 800), "2 | Chapter 1: Introduction to Building AI Applications", fontsize=8.5, fontname="helv")
        pdf_bytes = doc.tobytes()
        doc.close()

        with temp_cache_dir():
            book = parser.open_pdf_lazy(pdf_bytes, "oreilly_fn.pdf")
            plan = pdf_layout.prepare_pdf_page_plan(book, 0, "Page 1", "", "Original", use_text_layer=True)
            md = pdf_layout.assemble_regions_markdown(plan.regions)
            self.assertIn("---", md)
            self.assertIn("<sup>1</sup> Short note.", md)
            self.assertNotIn("Chapter 1: Introduction", md)
            storage.delete_cached_book(book.book_id)

    def test_epub_unit_superscripts_preserved_in_tts(self) -> None:
        """Legitimate superscripts like 30 m² and 2 m³ stay in TTS speech while footnote refs are skipped."""
        from bs4 import BeautifulSoup

        html = (
            '<p>The room is 30 m<sup>2</sup> and holds 2 m<sup>3</sup> of air'
            '<sup><a href="#fn1">1</a></sup> with (x+1)<sup>2</sup> and 10<sup>6</sup> particles'
            '<sup class="fn-ref">2</sup>.</p>'
        )
        soup = BeautifulSoup(html, "html.parser")
        ch = parser._wrap_soup_to_chapter(0, "Units", soup, include_header=False)
        spoken = " ".join(s.text for s in ch.sentences)
        self.assertIn("30 m 2", spoken)
        self.assertIn("2 m 3", spoken)
        self.assertIn("(x+1) 2", spoken)
        self.assertIn("10 6", spoken)
        self.assertNotIn("air 1", spoken)
        self.assertNotIn("particles 2", spoken)

    def test_failed_bookmarks_from_old_generation_not_merged_on_new_edit(self) -> None:
        """A new edit after deleting and reimporting a book must not merge stale queued edits from the old generation."""
        with temp_cache_dir():
            book_id = "e" * 64
            storage.save_cached_book(
                Book(book_id=book_id, title="Gen Test", source_format="pdf", chapters=[Chapter(chapter_id=0, title="P1", is_parsed=True)])
            )

            class _FakeAnnot(AnnotationsMixin):
                def __init__(self, b: Book) -> None:
                    self.state = config.ReaderState(book=b)
                    self.book_annotations = {"bookmarks": [], "highlights": []}
                    self._annotations_base_snap = {"bookmarks": [], "highlights": []}
                    self._annotations_base_book_id = b.book_id
                    self._pending_annotations_saves = {}
                    self._annotations_save_task = None
                    self._bookmarked_chapters = set()

                def _update_bookmark_btn(self) -> None:
                    pass

                def _push_highlights_to_client(self) -> None:
                    pass

                def _refresh_notes_panel(self, force: bool = False) -> None:
                    pass

            async def _run() -> None:
                old_gen = storage.get_book_generation(book_id)
                sess = _FakeAnnot(Book(book_id=book_id, title="Gen Test", source_format="pdf", chapters=[Chapter(chapter_id=0, title="P1")]))
                # Simulate a failed bookmark from the old generation still sitting in pending_map.
                sess._pending_annotations_saves[book_id] = (
                    {0: {"chapter_idx": 0, "label": "Stale BM", "created_at": 1.0}},
                    set(),
                    {},
                    set(),
                    old_gen,
                )
                # Delete and reimport the book (advances generation).
                storage.delete_cached_book(book_id)
                storage.save_cached_book(
                    Book(book_id=book_id, title="Gen Test", source_format="pdf", chapters=[Chapter(chapter_id=0, title="P1", is_parsed=True), Chapter(chapter_id=1, title="P2", is_parsed=True)])
                )
                # New edit on the reimported book (bookmark page 2).
                sess.book_annotations["bookmarks"] = [{"chapter_idx": 1, "label": "New BM", "created_at": 2.0}]
                sess._save_and_refresh_notes(highlights_changed=False)
                if sess._annotations_save_task is not None:
                    await sess._annotations_save_task
                saved = storage.load_annotations(book_id)
                self.assertEqual([b["chapter_idx"] for b in saved["bookmarks"]], [1])

            asyncio.run(_run())

    def test_soft_hyphen_line_break_in_pdf_extraction(self) -> None:
        """End-of-line soft hyphens (U+00AD) join cleanly on both first and subsequent paragraph lines."""
        doc = pymupdf.open()
        p = doc.new_page(width=595, height=842)
        p.insert_text((72, 120), "Data labeling is a major bottleneck for modern machine learning teams.", fontsize=10.5, fontname="helv")
        p.insert_text((72, 134), "A drawback of supervision is that data labeling is expen\u00ad", fontsize=10.5, fontname="helv")
        p.insert_text((72, 148), "sive and time-consuming for large datasets in Python 3.14", fontsize=10.5, fontname="helv")
        p.insert_text((72, 162), "Deployments across production systems.", fontsize=10.5, fontname="helv")
        pdf_bytes = doc.tobytes()
        doc.close()

        with temp_cache_dir():
            book = parser.open_pdf_lazy(pdf_bytes, "soft_hyphen.pdf")
            plan = pdf_layout.prepare_pdf_page_plan(book, 0, "Page 1", "", "Original", use_text_layer=True)
            md = pdf_layout.assemble_regions_markdown(plan.regions)
            self.assertIn("expensive", md)
            self.assertNotIn("expen sive", md)
            self.assertNotIn("\u00ad", md)
            # Version number "3.14" at end of line must NOT trigger a false paragraph break
            self.assertIn("Python 3.14 Deployments", md)
            storage.delete_cached_book(book.book_id)

    def test_rapid_library_language_changes_ignore_stale_refresh(self) -> None:
        """Out-of-order library grid refreshes from rapid language switches must not overwrite the latest language."""
        from reader_ui.library import LibraryMixin

        async def _run() -> None:
            started_first = asyncio.Event()
            release_first = asyncio.Event()
            rendered_langs: list[str] = []

            class _FakeLib(LibraryMixin):
                def __init__(self) -> None:
                    self.state = config.ReaderState(target_language="Spanish")
                    self.in_library = True
                    self.library_books_cache = []
                    self._lib_refresh_gen = 0

                def refresh_library_grid(self) -> None:
                    rendered_langs.append(self.library_books_cache[0]["lang"])

            lib = _FakeLib()
            loop = asyncio.get_running_loop()

            def _slow_list(lang: str) -> list[dict]:
                if lang == "Spanish":
                    loop.call_soon_threadsafe(started_first.set)
                    while not release_first.is_set():
                        time.sleep(0.01)
                return [{"lang": lang}]

            with mock.patch("reader_ui.library.list_cached_books", side_effect=_slow_list):
                t1 = asyncio.create_task(lib._refresh_library_grid_async())
                await asyncio.wait_for(started_first.wait(), timeout=2.0)
                lib.state.target_language = "French"
                t2 = asyncio.create_task(lib._refresh_library_grid_async())
                await t2
                release_first.set()
                await t1

            self.assertEqual(lib.library_books_cache, [{"lang": "French"}])
            self.assertEqual(rendered_langs, ["French"])

        asyncio.run(_run())

    def test_list_cached_books_reads_per_language_counts_directly(self) -> None:
        """Per-language parsed counts are stored in parsed_by_lang and read directly without legacy migration."""
        with temp_cache_dir():
            book_id = "f" * 64
            b_orig = Book(
                book_id=book_id,
                title="Multi Lang",
                source_format="pdf",
                chapters=[Chapter(chapter_id=0, title="P1", is_parsed=True), Chapter(chapter_id=1, title="P2", is_parsed=True), Chapter(chapter_id=2, title="P3", is_parsed=False)],
            )
            b_es = Book(
                book_id=book_id,
                title="Multi Lang",
                source_format="pdf",
                chapters=[Chapter(chapter_id=0, title="P1", is_parsed=True), Chapter(chapter_id=1, title="P2", is_parsed=False), Chapter(chapter_id=2, title="P3", is_parsed=False)],
            )
            storage.save_cached_book(b_orig, target_language="Original")
            storage.save_cached_book(b_es, target_language="Spanish")
            self.assertEqual(storage.list_cached_books("Original")[0]["parsed_chapters"], 2)
            self.assertEqual(storage.list_cached_books("Spanish")[0]["parsed_chapters"], 1)
            self.assertEqual(storage.list_cached_books("French")[0]["parsed_chapters"], 0)

    def test_pdf_exponents_and_italic_footnote_paragraph_break(self) -> None:
        """PDF extraction preserves (x+y)², (a-b)², 30m² in TTS and breaks paragraphs after italic sentence + footnote."""
        doc = pymupdf.open()
        p = doc.new_page(width=595, height=842)
        p.insert_text((72, 120), "Compute (x+y)", fontsize=10.5, fontname="helv")
        p.insert_text((146, 116), "2", fontsize=6.5, fontname="helv")
        p.insert_text((154, 120), "and (a-b)", fontsize=10.5, fontname="helv")
        p.insert_text((196, 116), "2", fontsize=6.5, fontname="helv")
        p.insert_text((204, 120), "over 30m", fontsize=10.5, fontname="helv")
        p.insert_text((250, 116), "2", fontsize=6.5, fontname="helv")
        p.insert_text((258, 120), "area in this experiment across all test rooms.", fontsize=10.5, fontname="helv")
        p.insert_text((72, 134), "This italic remark ends here.", fontsize=10.5, fontname="hebo")
        p.insert_text((218, 130), "1", fontsize=6.5, fontname="helv")
        p.insert_text((72, 148), "Next paragraph starts cleanly after the bold sentence and footnote marker.", fontsize=10.5, fontname="helv")
        p.insert_text((72, 162), "Verify sin", fontsize=10.5, fontname="helv")
        p.insert_text((118, 158), "2", fontsize=6.5, fontname="helv")
        p.insert_text((123, 162), "(x) + cos", fontsize=10.5, fontname="helv")
        p.insert_text((168, 158), "2", fontsize=6.5, fontname="helv")
        p.insert_text((173, 162), "(x) and tan", fontsize=10.5, fontname="helv")
        p.insert_text((226, 158), "2", fontsize=6.5, fontname="helv")
        p.insert_text((231, 162), "(x) on", fontsize=10.5, fontname="helv")
        p.insert_text((264, 162), "ImageNet", fontsize=10.5, fontname="hebo")
        p.insert_text((312, 158), "5", fontsize=6.5, fontname="helv")
        p.insert_text((318, 162), "benchmarks.", fontsize=10.5, fontname="helv")
        pdf_bytes = doc.tobytes()
        doc.close()

        with temp_cache_dir():
            book = parser.open_pdf_lazy(pdf_bytes, "exp_fn.pdf")
            plan = pdf_layout.prepare_pdf_page_plan(book, 0, "Page 1", "", "Original", use_text_layer=True)
            md = pdf_layout.assemble_regions_markdown(plan.regions)
            self.assertIn("(x+y)<sup>2</sup>", md)
            self.assertIn("(a-b)<sup>2</sup>", md)
            self.assertIn("30m<sup>2</sup>", md)
            self.assertIn("sin<sup>2</sup>(x)", md)
            self.assertIn("cos<sup>2</sup>(x)", md)
            self.assertIn("tan<sup>2</sup>(x)", md)
            self.assertIn('**ImageNet**<sup class="fn-ref">5</sup>', md)
            self.assertIn('<sup class="fn-ref">1</sup>\n\nNext paragraph', md)
            ch = asyncio.run(parser.parse_pdf_page_async(book, 0, llm_config=config.LLMConfig(url="")))
            spoken = " ".join(s.text for s in ch.sentences)
            self.assertIn("(x+y) 2", spoken)
            self.assertIn("(a-b) 2", spoken)
            self.assertIn("30m 2", spoken)
            self.assertIn("sin 2 (x)", spoken)
            self.assertIn("cos 2 (x)", spoken)
            self.assertIn("tan 2 (x)", spoken)
            self.assertNotIn("here. 1", spoken)
            self.assertNotIn("ImageNet 5", spoken)
            storage.delete_cached_book(book.book_id)

    def test_horizontal_ruled_terminal_blocks_not_sliced_as_table(self) -> None:
        """Code/terminal listings framed by horizontal rules (e.g. No Starch Press) must not be sliced into a fake table."""
        doc = pymupdf.open()
        p = doc.new_page(width=595, height=842)
        p.insert_text((72, 120), "Open a new command window and enter python in lowercase.", fontsize=10.5, fontname="helv")
        # Terminal block 1 framed by top & bottom horizontal rules
        p.draw_line((72, 140), (500, 140), color=(0.2, 0.2, 0.2), width=0.6)
        p.insert_text((72, 155), "C:\\> python", fontsize=9.5, fontname="cour")
        p.insert_text((72, 168), 'Python 3.x.x (main, Jun 13:29:14) [MSC v.1932 64 bit (AMD64)] on win32', fontsize=9.5, fontname="cour")
        p.insert_text((72, 181), 'Type "help", "copyright", "credits" or "license" for more information.', fontsize=9.5, fontname="cour")
        p.insert_text((72, 194), ">>>", fontsize=9.5, fontname="cour")
        p.draw_line((72, 204), (500, 204), color=(0.2, 0.2, 0.2), width=0.6)
        # Prose note between two ruled terminal blocks
        p.insert_text((72, 224), "If you don't see this output or something similar, see the detailed setup instructions.", fontsize=10.0, fontname="hebo")
        p.insert_text((72, 244), "Enter the following line in your Python session:", fontsize=10.5, fontname="helv")
        # Terminal block 2 framed by top & bottom horizontal rules
        p.draw_line((72, 260), (500, 260), color=(0.2, 0.2, 0.2), width=0.6)
        p.insert_text((72, 275), '>>> print("Hello Python interpreter!")', fontsize=9.5, fontname="cour")
        p.insert_text((72, 288), "Hello Python interpreter!", fontsize=9.5, fontname="cour")
        p.insert_text((72, 301), ">>>", fontsize=9.5, fontname="cour")
        p.draw_line((72, 311), (500, 311), color=(0.2, 0.2, 0.2), width=0.6)
        pdf_bytes = doc.tobytes()
        doc.close()

        with temp_cache_dir():
            book = parser.open_pdf_lazy(pdf_bytes, "ruled_code.pdf")
            plan = pdf_layout.prepare_pdf_page_plan(book, 0, "Page 1", "", "Original", use_text_layer=True)
            # Must NEVER slice the horizontal-ruled terminal listings into a fake multi-column table.
            self.assertEqual(plan.table_crops, [])
            self.assertFalse(any(r.kind == "table" for r in plan.regions))
            storage.delete_cached_book(book.book_id)

        # Single horizontal-ruled terminal block (2 rules) stays direct-regions as a clean code block.
        doc2 = pymupdf.open()
        p2 = doc2.new_page(width=595, height=842)
        p2.insert_text((72, 120), "Enter the following line in your Python session:", fontsize=10.5, fontname="helv")
        p2.draw_line((72, 140), (500, 140), color=(0.2, 0.2, 0.2), width=0.6)
        p2.insert_text((72, 155), '>>> print("Hello Python interpreter!")', fontsize=9.5, fontname="cour")
        p2.insert_text((72, 168), "Hello Python interpreter!", fontsize=9.5, fontname="cour")
        p2.insert_text((72, 181), ">>>", fontsize=9.5, fontname="cour")
        p2.draw_line((72, 191), (500, 191), color=(0.2, 0.2, 0.2), width=0.6)
        pdf_bytes2 = doc2.tobytes()
        doc2.close()
        with temp_cache_dir():
            book2 = parser.open_pdf_lazy(pdf_bytes2, "ruled_code_single.pdf")
            plan2 = pdf_layout.prepare_pdf_page_plan(book2, 0, "Page 1", "", "Original", use_text_layer=True)
            self.assertEqual(plan2.mode, "direct-regions")
            self.assertFalse(any(r.kind == "table" for r in plan2.regions))
            md2 = pdf_layout.assemble_regions_markdown(plan2.regions)
            self.assertIn('>>> print("Hello Python interpreter!")', md2)
            storage.delete_cached_book(book2.book_id)

    def test_webdings_menu_arrow_remapped_to_unicode(self) -> None:
        """Webdings/Wingdings menu arrows ('4' -> '▸') remap cleanly to Unicode instead of leaking literal '4'."""
        txt, is_db, ok = pdf_layout._remap_dingbat_span("ABCDEF+Webdings", "4")
        self.assertEqual((txt, is_db, ok), ("▸", True, True))
        txt2, is_db2, ok2 = pdf_layout._remap_dingbat_span("Wingdings-3", "4")
        self.assertEqual((txt2, is_db2, ok2), ("▸", True, True))
        # Unmapped dingbat glyph signals fallback rather than silently leaking ASCII
        _txt3, is_db3, ok3 = pdf_layout._remap_dingbat_span("Webdings", "Z")
        self.assertTrue(is_db3)
        self.assertFalse(ok3)

    def test_fixed_width_single_span_table_preserved(self) -> None:
        """A genuine 3-column fixed-width table with spaces between columns inside one span stays a table."""
        doc = pymupdf.open()
        p = doc.new_page(width=595, height=842)
        p.insert_text((72, 100), "Summary of supported runtime versions:", fontsize=10.5, fontname="helv")
        p.draw_line((72, 118), (480, 118), color=(0.2, 0.2, 0.2), width=0.6)
        p.insert_text((72, 132), "Runtime      Version      Status", fontsize=9.5, fontname="cour")
        p.draw_line((72, 138), (480, 138), color=(0.2, 0.2, 0.2), width=0.6)
        p.insert_text((72, 152), "Python       3.14         Active", fontsize=9.5, fontname="cour")
        p.draw_line((72, 158), (480, 158), color=(0.2, 0.2, 0.2), width=0.6)
        p.insert_text((72, 172), "Node         22.0         Active", fontsize=9.5, fontname="cour")
        p.draw_line((72, 178), (480, 178), color=(0.2, 0.2, 0.2), width=0.6)
        pdf_bytes = doc.tobytes()
        doc.close()

        with temp_cache_dir():
            book = parser.open_pdf_lazy(pdf_bytes, "fixed_tbl.pdf")
            plan = pdf_layout.prepare_pdf_page_plan(book, 0, "Page 1", "", "Original", use_text_layer=True)
            self.assertEqual(plan.mode, "direct-regions")
            self.assertTrue(any(r.kind == "table" for r in plan.regions))
            md = pdf_layout.assemble_regions_markdown(plan.regions)
            self.assertIn("| Runtime | Version | Status |", md)
            storage.delete_cached_book(book.book_id)

    def test_short_bold_subheading_tight_above_prose_stays_heading(self) -> None:
        """A short standalone bold subheading after a paragraph gap must stay ### instead of merging into the next line."""
        doc = pymupdf.open()
        p = doc.new_page(width=595, height=842)
        p.insert_text((72, 120), "Python 2 was included on older versions of macOS, but it is an outdated version", fontsize=10.5, fontname="helv")
        p.insert_text((72, 134), "that you should not use for modern software development projects.", fontsize=10.5, fontname="helv")
        # Clear gap above, tight gap below (same body font size, bold, short line)
        p.insert_text((72, 160), "Checking Whether Python 3 Is Installed", fontsize=10.5, fontname="hebo")
        p.insert_text((72, 174), "Open a terminal window by going to Applications and Utilities to launch Terminal.", fontsize=10.5, fontname="helv")
        p.insert_text((72, 188), "You can also press Command-spacebar, type terminal, and then press ENTER.", fontsize=10.5, fontname="helv")
        pdf_bytes = doc.tobytes()
        doc.close()

        with temp_cache_dir():
            book = parser.open_pdf_lazy(pdf_bytes, "bold_subhead.pdf")
            plan = pdf_layout.prepare_pdf_page_plan(book, 0, "Page 1", "", "Original", use_text_layer=True)
            md = pdf_layout.assemble_regions_markdown(plan.regions)
            self.assertIn("### Checking Whether Python 3 Is Installed\n\nOpen a terminal window", md)
            storage.delete_cached_book(book.book_id)

    def test_left_margin_dark_note_badge_renders_as_callout(self) -> None:
        """A left-margin dark pill badge (e.g. No Starch Press [NOTE] beside italic text) renders as a callout."""
        doc = pymupdf.open()
        p = doc.new_page(width=595, height=842)
        p.insert_text((110, 120), "Python is not installed by default on the latest versions of macOS, so you will", fontsize=10.5, fontname="helv")
        p.insert_text((110, 134), "need to install it if you have not already done so before starting this chapter.", fontsize=10.5, fontname="helv")
        # Dark filled [NOTE] pill in left margin (vector glyph / no text layer) beside italic note paragraph
        p.draw_rect(pymupdf.Rect(58, 152, 98, 165), color=(0, 0, 0), fill=(0, 0, 0))
        p.insert_text((110, 162), "Python 2 was included on older versions of macOS, but it is an outdated", fontsize=10.0, fontname="heit")
        p.insert_text((110, 175), "version that you should not use.", fontsize=10.0, fontname="heit")
        # Thick black horizontal stroke (InDesign paragraph-rule [NOTE] pill, fill=None, width=12) + white "NOTE" text
        p.draw_line((58, 198), (98, 198), color=(0, 0, 0), width=12.0)
        p.insert_text((64, 201), "NOTE", fontsize=7.5, fontname="hebo", color=(1, 1, 1))
        p.insert_text((110, 201), "On newer macOS systems, you will see a percent sign as a terminal prompt.", fontsize=10.0, fontname="heit")
        p.insert_text((110, 224), "Checking Whether Python 3 Is Installed", fontsize=10.5, fontname="hebo")
        p.insert_text((110, 238), "Open a terminal window by going to Applications and Utilities to launch Terminal.", fontsize=10.5, fontname="helv")
        pdf_bytes = doc.tobytes()
        doc.close()

        with temp_cache_dir():
            book = parser.open_pdf_lazy(pdf_bytes, "nostarch_note.pdf")
            plan = pdf_layout.prepare_pdf_page_plan(book, 0, "Page 1", "", "Original", use_text_layer=True)
            self.assertEqual(plan.mode, "direct-regions")
            md = pdf_layout.assemble_regions_markdown(plan.regions)
            self.assertIn("> **Note**\n>\n> *Python 2 was included on older versions of macOS", md)
            self.assertIn("version that you should not use.*", md)
            self.assertIn("> **Note**\n>\n> *On newer macOS systems, you will see a percent sign", md)
            self.assertNotIn("NOTE On newer", md)
            storage.delete_cached_book(book.book_id)

    def test_visible_viewport_pages_prioritized_ahead_of_structured_pages(self) -> None:
        """Current page and next 2 visible pages parse ahead of background TOC/Index priority pages."""
        class _DummyQueue(ParseQueueMixin):
            def __init__(self) -> None:
                self.state = config.ReaderState(chapter_idx=45)
                self.page_waiters = {}
                self.priority_structured_pages = {10, 11, 12, 500}

        q = _DummyQueue()
        k_cur = q._queue_priority_key(45)
        k_next1 = q._queue_priority_key(46)
        k_next2 = q._queue_priority_key(47)
        k_toc = q._queue_priority_key(10)
        k_far = q._queue_priority_key(48)
        self.assertLess(k_cur, k_next1)
        self.assertLess(k_next1, k_next2)
        self.assertLess(k_next2, k_toc)
        self.assertLess(k_toc, k_far)
        # Active page 65 must outrank a background TOC page (index 1) even when page 1 has a bootstrap waiter.
        q.state.chapter_idx = 65
        q.priority_structured_pages = {1, 2}
        q.page_waiters = {1: [object()]}
        self.assertLess(q._queue_priority_key(65), q._queue_priority_key(1))

    def test_recurring_margin_icons_discovered_without_conventions_page(self) -> None:
        """Books without a Conventions page still discover recurring left-margin pill badges and schedule Vision classification."""
        doc = pymupdf.open()
        for i in range(6):
            p = doc.new_page(width=595, height=842)
            p.insert_text((110, 120), f"Body paragraph on page {i + 1} with normal prose text across the line.", fontsize=10.5, fontname="helv")
            if i in (1, 3, 4):
                # Recurring 40x12pt left-margin pill badge (no Conventions page anywhere in the book)
                p.draw_rect(pymupdf.Rect(58, 152, 98, 164), color=(0, 0, 0), fill=(0, 0, 0))
                p.insert_text((110, 162), "Important side note aligned right beside the recurring margin badge.", fontsize=10.0, fontname="heit")
        prof = pdf_profile.build_book_profile(doc, "no_conv_book", persist=False)
        doc.close()
        self.assertEqual(len(prof.icons), 1)
        self.assertEqual(prof.icons[0].source, "recurring")
        self.assertGreaterEqual(prof.icons[0].occurrences, 2)
        self.assertTrue(prof.needs_conventions_vision())
        self.assertTrue(bool(prof.conventions_pages))

        # Verify assigned Warning and Ignore roles on recurring pill badges are honored during rendering
        with temp_cache_dir():
            doc_r = pymupdf.open()
            for i in range(4):
                pg = doc_r.new_page(width=595, height=842)
                pg.insert_text((110, 120), "Normal body prose paragraph spanning across the page width cleanly.", fontsize=10.5, fontname="helv")
                pg.draw_rect(pymupdf.Rect(58, 152, 98, 164), color=(0, 0, 0), fill=(0, 0, 0))
                pg.insert_text((110, 162), "Caution text aligned right beside the recurring badge.", fontsize=10.0, fontname="heit")
                pg.draw_line((58, 198), (98, 198), color=(0, 0, 0), width=12.0)
                pg.insert_text((64, 201), "TIP", fontsize=7.5, fontname="hebo", color=(1, 1, 1))
                pg.insert_text((110, 201), "Use virtual environments for every new project.", fontsize=10.0, fontname="helv")
            pdf_b = doc_r.tobytes()
            doc_r.close()
            bk = parser.open_pdf_lazy(pdf_b, "badge_roles.pdf")
            pr = pdf_profile.load_book_profile(bk.book_id)
            assert pr is not None and pr.icons
            # Assign Warning to the solid pill icon
            for ic in pr.icons:
                if ic.source == "recurring":
                    ic.role = "Warning"
            pdf_profile.save_book_profile(pr)
            plan_w = pdf_layout.prepare_pdf_page_plan(bk, 0, "Page 1", "", "Original", use_text_layer=True)
            md_w = pdf_layout.assemble_regions_markdown(plan_w.regions)
            self.assertIn("> **Warning**\n>\n> *Caution text", md_w)
            self.assertIn("> **Tip**\n>\n> Use virtual environments", md_w)
            # Assign Ignore to the solid pill icon -> must NOT render as Note
            for ic in pr.icons:
                if ic.source == "recurring":
                    ic.role = "Ignore"
            pdf_profile.save_book_profile(pr)
            plan_i = pdf_layout.prepare_pdf_page_plan(bk, 0, "Page 1", "", "Original", use_text_layer=True)
            md_i = pdf_layout.assemble_regions_markdown(plan_i.regions)
            self.assertNotIn("> **Note**", md_i)
            self.assertNotIn("> **Warning**", md_i)
            storage.delete_cached_book(bk.book_id)

        # Verify build_book_profile does not duplicate extract_small_icon_candidates calls on probe pages
        doc_d = pymupdf.open()
        for i in range(40):
            pg = doc_d.new_page(width=595, height=842)
            pg.insert_text((110, 120), f"Body page {i + 1} with sufficient text across the line.", fontsize=10.5, fontname="helv")
            pg.draw_rect(pymupdf.Rect(58, 152, 98, 164), color=(0, 0, 0), fill=(0, 0, 0))
            pg.insert_text((110, 162), "Side note beside recurring pill.", fontsize=10.0, fontname="heit")
        with mock.patch.object(pdf_profile, "extract_small_icon_candidates", wraps=pdf_profile.extract_small_icon_candidates) as spy:
            pdf_profile.build_book_profile(doc_d, "no_dup_icon_scan", persist=False)
            self.assertLessEqual(spy.call_count, 40)
        doc_d.close()

    def test_wrapped_prose_line_with_long_inline_code_not_fenced_code_block(self) -> None:
        """A wrapped prose line like 'than `length_of_persons_name`.' (>80% mono chars) stays prose, not a code block."""
        doc = pymupdf.open()
        p = doc.new_page(width=595, height=842)
        p.insert_text((72, 120), "• Variable names should be short but descriptive. For example, name is better", fontsize=10.5, fontname="helv")
        p.insert_text((82, 134), "than", fontsize=10.5, fontname="helv")
        p.insert_text((106, 134), "length_of_persons_name", fontsize=9.5, fontname="cour")
        p.insert_text((232, 134), ".", fontsize=10.5, fontname="helv")
        p.insert_text((72, 152), "• Be careful when using the lowercase letter l and the uppercase letter O.", fontsize=10.5, fontname="helv")
        pdf_bytes = doc.tobytes()
        doc.close()

        with temp_cache_dir():
            book = parser.open_pdf_lazy(pdf_bytes, "inline_code_wrap.pdf")
            plan = pdf_layout.prepare_pdf_page_plan(book, 0, "Page 1", "", "Original", use_text_layer=True)
            self.assertEqual(plan.mode, "direct-regions")
            self.assertFalse(any(r.kind == "code" for r in plan.regions))
            md = pdf_layout.assemble_regions_markdown(plan.regions)
            self.assertIn("than `length_of_persons_name`.", md)
            self.assertNotIn("```", md)
            storage.delete_cached_book(book.book_id)

    def test_annotated_code_with_vector_arrow_routes_to_vision(self) -> None:
        """Code blocks with vector pointer arrows to side-margin prose annotations (e.g. Manning) route to Vision."""
        doc = pymupdf.open()
        p = doc.new_page(width=595, height=842)
        p.insert_text((72, 110), "The same approach works for the following Bicep template:", fontsize=10.5, fontname="helv")
        p.insert_text((72, 134), "resource storageAccount 'Microsoft.Storage/storageAccounts@2021-02-01' = {", fontsize=9.0, fontname="cour")
        p.insert_text((88, 148), "name: 'ThisIsWrong'", fontsize=9.0, fontname="cour")
        # Vector pointer arrow between code and side-margin annotation
        p.draw_line((260, 145), (320, 145), color=(0.3, 0.3, 0.3), width=0.8)
        p.draw_line((320, 145), (320, 175), color=(0.3, 0.3, 0.3), width=0.8)
        p.insert_text((330, 148), "The name of this", fontsize=9.0, fontname="hebo")
        p.insert_text((88, 162), "kind: 'StorageV2'", fontsize=9.0, fontname="cour")
        p.insert_text((330, 162), "storage account", fontsize=9.0, fontname="hebo")
        p.insert_text((88, 176), "sku: {", fontsize=9.0, fontname="cour")
        p.insert_text((330, 176), "is invalid.", fontsize=9.0, fontname="hebo")
        p.insert_text((104, 190), "name: 'Premium_LRS'", fontsize=9.0, fontname="cour")
        p.insert_text((88, 204), "}", fontsize=9.0, fontname="cour")
        p.insert_text((72, 218), "}", fontsize=9.0, fontname="cour")
        pdf_bytes = doc.tobytes()
        doc.close()

        with temp_cache_dir():
            book = parser.open_pdf_lazy(pdf_bytes, "manning_code_arrow.pdf")
            plan = pdf_layout.prepare_pdf_page_plan(book, 0, "Page 1", "", "Original", use_text_layer=True)
            self.assertEqual(plan.mode, "vision-page")
            storage.delete_cached_book(book.book_id)

    def test_protect_markdown_math_preserves_fences_and_trailing_prose(self) -> None:
        """_protect_markdown_math must not inject stray backticks or skip math after fenced code blocks."""
        md = "Before $x + 1$\n\n```python\na = 1\n```\n\nAfter $y + 2$ and $$z = 3$$"
        protected, slots = parser._protect_markdown_math(md)
        self.assertIn("```python\na = 1\n```", protected)
        self.assertNotIn("``````", protected)
        self.assertNotIn("$x + 1$", protected)
        self.assertNotIn("$y + 2$", protected)
        self.assertNotIn("$$z = 3$$", protected)
        self.assertEqual(len(slots), 3)
        joined_slots = " ".join(slots.values())
        self.assertIn("$x + 1$", joined_slots)
        self.assertIn("$y + 2$", joined_slots)
        self.assertIn("$$z = 3$$", joined_slots)

    def test_hl_key_uses_start_wid_and_end_wid_fallback(self) -> None:
        """ID-less highlights must key on start_wid/end_wid rather than colliding on -1:-1."""
        k1 = storage._hl_key({"chapter_idx": 2, "start_wid": 3, "end_wid": 7})
        k2 = storage._hl_key({"chapter_idx": 2, "start_wid": 10, "end_wid": 14})
        self.assertEqual(k1, "2:3:7")
        self.assertEqual(k2, "2:10:14")
        self.assertNotEqual(k1, k2)

    def test_apply_assist_preset_saves_once_and_guards_reentrancy(self) -> None:
        """apply_assist_preset must suppress cascading on_change saves/JS calls during control sync."""
        from reader_ui.panels import PanelsMixin

        panel = PanelsMixin()
        panel.state = config.ReaderState()
        panel.js_calls = []
        panel.js = lambda code: panel.js_calls.append(code)
        panel._set_toggle_cls = lambda *_a, **_kw: None
        panel.canvas_html = type("C", (), {})()
        sync_ran = []

        class _FakeSelect:
            def set_value(self, val):
                panel.on_font_change(type("E", (), {"value": val})())

        panel.font_select = _FakeSelect()

        def _fake_sync():
            sync_ran.append(True)
            panel.on_tts_follow_change(type("E", (), {"value": panel.state.tts_follow_style})())
            panel.on_assist_toggle("bionic_reading", panel.state.bionic_reading)

        panel._sync_assist_controls = _fake_sync

        with mock.patch("reader_ui.panels.save_settings") as mock_save:
            panel.apply_assist_preset("dyslexia")
            self.assertEqual(mock_save.call_count, 1)
        self.assertEqual(sync_ran, [True])
        self.assertFalse(getattr(panel, "_syncing_assist", False))
        # Only one batched _apply_typography() call, not cascaded by set_value callbacks.
        self.assertEqual(len(panel.js_calls), 1)
        self.assertIn("applyTypographyBundle(", panel.js_calls[0])

    def test_toggle_parse_pause_does_not_rerun_completed_bootstrap(self) -> None:
        """Resuming PDF parsing after bootstrap completed must not spawn _bootstrap_structured_pages_bg again."""
        from reader_ui.parse_queue import ParseQueueMixin

        q = ParseQueueMixin()
        q.state = config.ReaderState()
        q.state.book = Book(book_id="c" * 64, title="Doc", source_format="pdf", pdf_bytes=b"%PDF")
        q.state.background_parse = False
        q.parse_paused = True
        q._bootstrap_task = None
        q._bootstrap_done_book_id = q.state.book.book_id
        q.pending_pages = set()
        q.active_workers = {}
        q.page_waiters = {}
        q.lookup_inflight = 0
        q._update_header_status = lambda **_kw: None
        q._preempt_background_pages = mock.AsyncMock()
        boot_calls = []

        async def _fake_boot(book):
            boot_calls.append(book.book_id)

        q._bootstrap_structured_pages_bg = _fake_boot
        asyncio.run(q.toggle_parse_pause())
        self.assertEqual(boot_calls, [])
        self.assertFalse(q.parse_paused)

    def test_deferred_raster_render_skips_superseded_image(self) -> None:
        """A raster image superseded by a caption-anchored composite vector band must never be registered."""
        doc = pymupdf.open()
        p = doc.new_page(width=595, height=842)
        pix = pymupdf.Pixmap(pymupdf.csRGB, (0, 0, 120, 80), False)
        pix.set_rect(pix.irect, (220, 230, 240))
        p.insert_image(pymupdf.Rect(100, 100, 240, 180), pixmap=pix)
        # Surrounding vector diagram elements in the same caption band so Tier 1 produces a composite vec figure.
        p.draw_rect(pymupdf.Rect(90, 90, 360, 200), color=(0.2, 0.2, 0.2), width=1.2)
        p.draw_line((245, 140), (330, 140), color=(0.1, 0.4, 0.8), width=1.5)
        p.insert_text((100, 222), "Figure 1-1. Composite architecture diagram", fontsize=10, fontname="helv")
        p.insert_text((72, 260), "This paragraph explains the architecture shown in the diagram above.", fontsize=10.5, fontname="helv")
        pdf_bytes = doc.tobytes()
        doc.close()

        with temp_cache_dir():
            book = parser.open_pdf_lazy(pdf_bytes, "deferred_raster.pdf")
            plan = pdf_layout.prepare_pdf_page_plan(book, 0, "Page 1", "", "Original", use_text_layer=True)
            self.assertEqual(len(plan.img_items), 1)
            self.assertIn("-vec", plan.img_items[0])
            self.assertFalse(any("-img" in mid for mid in book.media))
            storage.delete_cached_book(book.book_id)

    def test_pixel_inspection_gated_by_unaccounted_raster_proximity(self) -> None:
        """Clean digital pages with an extracted figure away from prose skip 72-DPI pixel inspection."""
        doc = pymupdf.open()
        p = doc.new_page(width=595, height=842)
        pix = pymupdf.Pixmap(pymupdf.csRGB, (0, 0, 120, 80), False)
        pix.set_rect(pix.irect, (80, 120, 180))
        p.insert_image(pymupdf.Rect(100, 80, 260, 170), pixmap=pix)
        p.insert_text(
            (72, 240),
            "This is a clean paragraph of digital body text well below the extracted figure above.",
            fontsize=10.5,
            fontname="helv",
        )
        pdf_bytes = doc.tobytes()
        doc.close()

        with temp_cache_dir():
            book = parser.open_pdf_lazy(pdf_bytes, "gated_pixels.pdf")
            with mock.patch("pdf_layout.inspect_prose_page_pixels", wraps=pdf_layout.inspect_prose_page_pixels) as spy:
                plan = pdf_layout.prepare_pdf_page_plan(book, 0, "Page 1", "", "Original", use_text_layer=True)
            self.assertEqual(plan.mode, "direct-regions")
            self.assertEqual(spy.call_count, 0)
            storage.delete_cached_book(book.book_id)

        # Full-page background raster behind prose stays unaccounted and MUST trigger pixel inspection.
        doc2 = pymupdf.open()
        p2 = doc2.new_page(width=595, height=842)
        bg = pymupdf.Pixmap(pymupdf.csRGB, (0, 0, 100, 100), False)
        bg.set_rect(bg.irect, (238, 240, 245))
        p2.insert_image(pymupdf.Rect(10, 10, 585, 832), pixmap=bg, overlay=False, keep_proportion=False)
        for i in range(6):
            p2.insert_text(
                (72, 120 + i * 24),
                f"Background-backed paragraph line {i} with enough characters to count as real body prose text.",
                fontsize=10.5,
                fontname="helv",
            )
        pdf_bytes2 = doc2.tobytes()
        doc2.close()

        with temp_cache_dir():
            book2 = parser.open_pdf_lazy(pdf_bytes2, "bg_raster.pdf")
            with mock.patch("pdf_layout.inspect_prose_page_pixels", wraps=pdf_layout.inspect_prose_page_pixels) as spy2:
                pdf_layout.prepare_pdf_page_plan(book2, 0, "Page 1", "", "Original", use_text_layer=True)
            self.assertGreaterEqual(spy2.call_count, 1)
            storage.delete_cached_book(book2.book_id)

    def test_structured_detect_margin_rules_unpacks_batched_drawings(self) -> None:
        """structured_pages._detect_margin_rules must unpack batched multi-line PyMuPDF drawings."""
        batched = [
            {
                "rect": pymupdf.Rect(40, 60, 550, 760),
                "color": (0.2, 0.2, 0.2),
                "fill": None,
                "items": [
                    ("l", pymupdf.Point(50, 62), pymupdf.Point(540, 62)),
                    ("l", pymupdf.Point(50, 748), pymupdf.Point(540, 748)),
                ],
            }
        ]
        rows = [
            structured_pages._VisualRow(y0=40, y1=52, x0=50, x1=200, text="Contents", size=9.0, is_bold=False, is_italic=False, spans=[]),
            structured_pages._VisualRow(y0=120, y1=134, x0=50, x1=300, text="1. Intro", size=10.5, is_bold=False, is_italic=False, spans=[]),
            structured_pages._VisualRow(y0=760, y1=772, x0=280, x1=310, text="12", size=9.0, is_bold=False, is_italic=False, spans=[]),
        ]
        top_y, bot_y = structured_pages._detect_margin_rules(None, rows, 595.0, 842.0, 10.5, drawings=batched)
        self.assertEqual(top_y, 62.0)
        self.assertEqual(bot_y, 748.0)

    def test_prepare_epub_soup_nested_divs_convert_only_leaves(self) -> None:
        """_prepare_epub_soup must convert leaf text <div>s to <p> while keeping wrapper <div>s intact."""
        raw_html = b"<html><body><div id='outer'><div id='inner'><div id='leaf'>Hello world</div></div></div></body></html>"
        _hd, _soup, body, has_content = parser._prepare_epub_soup(raw_html, "ch1.xhtml", {})
        self.assertTrue(has_content)
        ps = body.find_all("p")
        self.assertEqual(len(ps), 1)
        self.assertEqual(ps[0].get_text(strip=True), "Hello world")
        self.assertEqual(len(body.find_all("div")), 2)

    def test_top_shaded_callout_title_preserved_and_order_restored(self) -> None:
        """Top-of-page shaded callout boxes keep their all-caps title and restore to the top when Vision defers them."""
        from bs4 import BeautifulSoup

        callout_lines = [
            "The basic unit of computer storage is the bit. A bit can contain one of two values,",
            "zero and one. All other storage in a computer is based on collections of bits.",
            "Given enough bits, it is amazing how many things a computer can represent.",
        ]
        prose_lines = [
            "can be changed but cannot be changed frequently. In addition, it is low speed,",
            "and so it contains mostly static programs and data that are not frequently used.",
            "All forms of memory provide an array of bytes. Each byte has its own address.",
        ]

        def _make_osc_pdf(use_tint_image: bool) -> bytes:
            doc = pymupdf.open()
            # Add 6 body pages with recurring header so BookProfile learns top_cutoff_frac
            for i in range(6):
                pg = doc.new_page(width=504, height=666)
                pg.insert_text((54, 42), f"{6 + i}   Chapter 1   Introduction", fontsize=8.5, fontname="helv")
                pg.insert_text((54, 96), "Normal body prose introducing operating system memory hierarchy concepts.", fontsize=10.0, fontname="helv")
                pg.insert_text((54, 112), "Each storage device provides a distinct tradeoff between speed and capacity.", fontsize=10.0, fontname="helv")
            # Target page (index 6): running header + top-of-page shaded box (title at y=68, < 0.105*666!) + mid-sentence prose
            p = doc.new_page(width=504, height=666)
            p.insert_text((54, 42), "12   Chapter 1   Introduction", fontsize=8.5, fontname="helv")
            box = pymupdf.Rect(54, 56, 450, 152)
            if use_tint_image:
                tint = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 2, 2), False)
                tint.set_rect(tint.irect, (215, 224, 232))
                p.insert_image(box, pixmap=tint, overlay=False, keep_proportion=False)
            else:
                p.draw_rect(box, fill=(0.84, 0.88, 0.91), color=None)
            p.insert_text((170, 68), "STORAGE DEFINITIONS AND NOTATION", fontsize=9.0, fontname="hebo")
            for li, line in enumerate(callout_lines):
                p.insert_text((66, 92 + li * 16), line, fontsize=9.5, fontname="helv")
            for li, line in enumerate(prose_lines):
                p.insert_text((54, 190 + li * 16), line, fontsize=10.0, fontname="helv")
            data = doc.tobytes()
            doc.close()
            return data

        vision_bq_only = (
            "can be changed but cannot be changed frequently. In addition, it is low speed, "
            "and so it contains mostly static programs and data that are not frequently used.\n\n"
            "All forms of memory provide an array of bytes. Each byte has its own address.\n\n"
            "> The basic unit of computer storage is the bit. A bit can contain one of two values, "
            "zero and one. All other storage in a computer is based on collections of bits. "
            "Given enough bits, it is amazing how many things a computer can represent."
        )
        vision_detached_title = (
            "can be changed but cannot be changed frequently. In addition, it is low speed, "
            "and so it contains mostly static programs and data that are not frequently used.\n\n"
            "All forms of memory provide an array of bytes. Each byte has its own address.\n\n"
            "### STORAGE DEFINITIONS AND NOTATION\n\n"
            "> The basic unit of computer storage is the bit. A bit can contain one of two values, "
            "zero and one. All other storage in a computer is based on collections of bits. "
            "Given enough bits, it is amazing how many things a computer can represent."
        )

        for use_tint in (False, True):
            pdf_bytes = _make_osc_pdf(use_tint)
            for label, vision_md, check_title in (
                ("bq_only", vision_bq_only, False),
                ("detached_title", vision_detached_title, True),
            ):
                with self.subTest(use_tint_image=use_tint, variant=label):
                    with temp_cache_dir():
                        book = parser.open_pdf_lazy(pdf_bytes, f"osc_{use_tint}_{label}.pdf")
                        plan = pdf_layout.prepare_pdf_page_plan(book, 6, "Page 7", "", "Original", use_text_layer=True)
                        self.assertEqual(plan.mode, "vision-page")
                        self.assertTrue(any("Chapter 1" in m for m in plan.margin_lines))
                        self.assertFalse(any("STORAGE DEFINITIONS" in m for m in plan.margin_lines))
                        assert plan.clip_rect is not None
                        self.assertLessEqual(plan.clip_rect.y0, 62.0)
                        self.assertTrue(any("STORAGE DEFINITIONS AND NOTATION" in r[4] for r in plan.vision_rows))

                        with mock.patch.object(
                            parser,
                            "llm_parse_page_async",
                            new=mock.AsyncMock(return_value=vision_md),
                        ):
                            ch = asyncio.run(parser.parse_pdf_page_async(book, 6, use_text_layer=True))
                        plain = BeautifulSoup(ch.rendered_html, "html.parser").get_text(" ", strip=True)
                        self.assertLess(plain.index("The basic unit"), plain.index("can be changed"))
                        self.assertIn("<blockquote", ch.rendered_html)
                        self.assertLess(ch.rendered_html.index("<blockquote"), ch.rendered_html.index(">can<"))
                        if check_title:
                            self.assertIn('class="callout-note"', ch.rendered_html)
                            self.assertIn("STORAGE DEFINITIONS AND NOTATION", plain)
                            self.assertLess(ch.rendered_html.index('class="callout-note"'), ch.rendered_html.index(">can<"))
                            self.assertLess(plain.index("STORAGE DEFINITIONS AND NOTATION"), plain.index("The basic unit"))
                        storage.delete_cached_book(book.book_id)

    def test_reconcile_vision_callout_order_mid_bottom_twocol_and_heading_safety(self) -> None:
        """PDF-grounded reordering handles mid/bottom moves, ignores cross-column quotes, and preserves unmatched headings."""
        # 1. Mid-page callout moved to bottom -> restored between Para 1 and Para 2
        rows_mid = [
            (54.0, 80.0, 450.0, 94.0, "Alpha paragraph begins the topic with clear introductory context for readers."),
            (54.0, 120.0, 450.0, 134.0, "Middle callout explains an important subtlety about memory alignment rules here."),
            (54.0, 160.0, 450.0, 174.0, "Beta paragraph continues after the callout box with concrete follow up details."),
        ]
        md_mid = (
            "Alpha paragraph begins the topic with clear introductory context for readers.\n\n"
            "Beta paragraph continues after the callout box with concrete follow up details.\n\n"
            "> Middle callout explains an important subtlety about memory alignment rules here."
        )
        res_mid = pdf_layout.reconcile_vision_callouts(md_mid, page_rows=rows_mid)
        self.assertLess(res_mid.index("Alpha paragraph"), res_mid.index("> Middle callout"))
        self.assertLess(res_mid.index("> Middle callout"), res_mid.index("Beta paragraph"))

        # 2. Bottom-of-page callout moved to top -> restored to bottom
        rows_bot = [
            (54.0, 80.0, 450.0, 94.0, "Opening paragraph discusses scheduling queues across multi core processor systems."),
            (54.0, 120.0, 450.0, 134.0, "Second paragraph compares round robin behavior against priority based dispatch."),
            (54.0, 200.0, 450.0, 214.0, "Bottom summary box captures the key takeaway about starvation prevention logic."),
        ]
        md_bot = (
            "> Bottom summary box captures the key takeaway about starvation prevention logic.\n\n"
            "Opening paragraph discusses scheduling queues across multi core processor systems.\n\n"
            "Second paragraph compares round robin behavior against priority based dispatch."
        )
        res_bot = pdf_layout.reconcile_vision_callouts(md_bot, page_rows=rows_bot)
        self.assertLess(res_bot.index("Second paragraph"), res_bot.index("> Bottom summary"))

        # 3. Two-column layout: Column 2 top callout must NOT jump above Column 1 prose
        rows_2col = [
            (40.0, 180.0, 240.0, 194.0, "Left column prose discusses basic virtual memory paging tables and translation."),
            (280.0, 80.0, 480.0, 94.0, "Right column sidebar highlights hardware TLB flush overhead during context switches."),
        ]
        md_2col = (
            "Left column prose discusses basic virtual memory paging tables and translation.\n\n"
            "> Right column sidebar highlights hardware TLB flush overhead during context switches."
        )
        res_2col = pdf_layout.reconcile_vision_callouts(md_2col, page_rows=rows_2col)
        self.assertLess(res_2col.index("Left column prose"), res_2col.index("> Right column sidebar"))

        # 4. Heading-attachment safety: unmatched heading stays glued to its body paragraph
        rows_hdr = [
            (54.0, 70.0, 450.0, 84.0, "Top note reminds readers that kernel space addresses remain protected from user mode."),
            (54.0, 140.0, 450.0, 154.0, "Body text directly below the section heading explains privilege rings in modern CPUs."),
        ]
        md_hdr = (
            "## Unmatched Section Title\n\n"
            "Body text directly below the section heading explains privilege rings in modern CPUs.\n\n"
            "> Top note reminds readers that kernel space addresses remain protected from user mode."
        )
        res_hdr = pdf_layout.reconcile_vision_callouts(md_hdr, page_rows=rows_hdr)
        self.assertLess(res_hdr.index("> Top note"), res_hdr.index("## Unmatched Section Title"))
        self.assertLess(res_hdr.index("## Unmatched Section Title"), res_hdr.index("Body text directly below"))

    def test_schedule_reading_position_coalesces_and_flushes(self) -> None:
        """schedule_reading_position coalesces rapid updates and writes the latest position on flush."""
        bid = "e" * 64
        with temp_cache_dir("books"):
            book = Book(
                book_id=bid,
                title="Scroll Pos",
                source_format="pdf",
                chapters=[Chapter(chapter_id=i, title=f"Page {i + 1}", is_parsed=False) for i in range(10)],
            )
            storage.save_cached_book(book)
            storage.schedule_reading_position(bid, 1, 0, delay=10.0)
            storage.schedule_reading_position(bid, 5, 3, delay=10.0)
            storage.schedule_reading_position(bid, 7, 2, delay=10.0)
            self.assertEqual(storage.load_reading_position(bid), (0, 0))
            storage.flush_pending_saves()
            self.assertEqual(storage.load_reading_position(bid), (7, 2))
            storage.delete_cached_book(bid)

    def test_render_chapter_html_caches_and_invalidates_on_change(self) -> None:
        """render_chapter_html caches output and refreshes when rendered_html or parse_source changes."""
        import routes

        ch = Chapter(
            chapter_id=0,
            title="Page 1",
            is_parsed=True,
            rendered_html='<h1 class="reader-chapter-title">Page 1</h1><p>First</p>',
            parse_source="text",
        )
        out1 = routes.render_chapter_html(ch)
        out2 = routes.render_chapter_html(ch)
        self.assertIs(out1, out2)
        self.assertIn("Direct Text", out1)
        ch.parse_source = "vision:qwen"
        out3 = routes.render_chapter_html(ch)
        self.assertIn("Vision · qwen", out3)
        ch.rendered_html = '<h1 class="reader-chapter-title">Page 1</h1><p>Updated</p>'
        out4 = routes.render_chapter_html(ch)
        self.assertIn("Updated", out4)

    def test_neutts_native_word_timings_mapping(self) -> None:
        """_map_written_words_to_timings aligns NeuTTS WrittenWord spans directly onto sentence tokens."""
        from types import SimpleNamespace

        import tts as reader_tts
        from models import Sentence

        sent = Sentence(sentence_id=0, text="Costs $5 today.", w0=10, word_count=3)
        words = [
            SimpleNamespace(text="Costs", start=0.0, end=0.35, char_start=0, char_end=5, spoken=True),
            SimpleNamespace(text="$5", start=0.35, end=0.95, char_start=6, char_end=8, spoken=True),
            SimpleNamespace(text="today.", start=0.95, end=1.40, char_start=9, char_end=15, spoken=True),
        ]
        timings = reader_tts._map_written_words_to_timings(sent, words, 1.40)
        self.assertEqual([t.word_id for t in timings], [10, 11, 12])
        self.assertAlmostEqual(timings[0].start_sec, 0.0)
        self.assertAlmostEqual(timings[1].start_sec, 0.35)
        self.assertAlmostEqual(timings[1].end_sec, 0.95)
        self.assertAlmostEqual(timings[2].end_sec, 1.40)

    def test_neutts_custom_voice_lists_audio_and_auto_transcribes(self) -> None:
        """TTSEngine lists .wav clips without .txt and auto-transcribes missing transcripts on first use."""
        import tempfile
        from unittest.mock import patch

        import tts as reader_tts

        with tempfile.TemporaryDirectory() as tmp:
            vdir = Path(tmp)
            (vdir / "orphan.wav").write_bytes(b"RIFF")
            (vdir / "narrator.wav").write_bytes(b"RIFF")
            (vdir / "narrator.txt").write_text("Sample transcript.", encoding="utf-8")
            (vdir / "saved.mtv").write_bytes(b"MTV")
            engine = reader_tts.TTSEngine(voices_dir=vdir)
            voices = engine.get_voices()
            self.assertIn("narrator", voices)
            self.assertIn("saved", voices)
            self.assertIn("orphan", voices)

            added: list[tuple[str, str, str]] = []

            class _FakeModel:
                def add_voice(self, name: str, audio: str, transcript: str, save_as: str | None = None) -> None:
                    added.append((name, audio, transcript))

            with patch.object(
                reader_tts,
                "_prepare_and_transcribe_voice_clip",
                return_value=(reader_tts.np.zeros(24000, dtype=reader_tts.np.float32), 24000, "Hello from orphan."),
            ) as mock_tr:
                resolved = engine._resolve_speaker(_FakeModel(), "orphan")
            self.assertEqual(resolved, "orphan")
            mock_tr.assert_called_once()
            self.assertEqual(added[0][0], "orphan")
            self.assertEqual(added[0][2], "Hello from orphan.")

    def test_cross_page_sentence_stitching(self) -> None:
        """Incomplete page-end sentences stitch with lowercase next-page continuations into one utterance."""
        from types import SimpleNamespace

        import tts as reader_tts
        from models import Sentence

        self.assertTrue(
            reader_tts.can_stitch_cross_page(
                "the application loop that executes tools and returns",
                "results to the model.",
            )
        )
        self.assertFalse(reader_tts.can_stitch_cross_page("Ends cleanly.", "next lowercase."))
        self.assertFalse(reader_tts.can_stitch_cross_page("No period here", "New Heading"))

        s1 = Sentence(sentence_id=4, text="executes tools and returns", w0=40, word_count=4)
        s2 = Sentence(sentence_id=0, text="results to the model.", w0=0, word_count=4)
        engine = reader_tts.TTSEngine()
        calls: list[str] = []

        class _FakeModel:
            sample_rate = 24000

            def infer_with_words(self, text: str, speaker: str = "arthur", as_written: bool = True):
                calls.append(text)
                n = len(text.split())
                words = []
                pos = 0
                for idx, tok in enumerate(text.split()):
                    st = text.index(tok, pos)
                    en = st + len(tok)
                    pos = en
                    words.append(
                        SimpleNamespace(text=tok, start=idx * 0.2, end=(idx + 1) * 0.2, char_start=st, char_end=en, spoken=True)
                    )
                return reader_tts.np.zeros(int(24000 * n * 0.2), dtype=reader_tts.np.float32), words

        engine._model = _FakeModel()
        synth, split_idx = engine.synthesize_stitched("bk", 116, s1, 117, s2, voice="arthur")
        self.assertEqual(calls, ["executes tools and returns results to the model."])
        self.assertEqual(split_idx, 4)
        self.assertEqual([t.word_id for t in synth.timings], [40, 41, 42, 43, 0, 1, 2, 3])

    def test_enqueue_page_upgrades_priority_on_requeue(self) -> None:
        """Re-enqueueing a pending page after its priority improves pushes an updated heap entry."""
        class _DummyQueue(ParseQueueMixin):
            def __init__(self) -> None:
                self.state = config.ReaderState(chapter_idx=0)
                self.pending_pages = set()
                self.page_waiters = {}
                self.priority_structured_pages = set()
                self._queue_heap = []
                self._queue_heap_anchor = 0

        q = _DummyQueue()
        q._enqueue_page(20)
        q._enqueue_page(5)
        # Promote page 20 into priority structured pages and re-enqueue while already in pending_pages.
        q.priority_structured_pages.add(20)
        q._enqueue_page(20)
        self.assertEqual(q._pop_next_pending(), 20)
        self.assertEqual(q._pop_next_pending(), 5)
        self.assertIsNone(q._pop_next_pending())

    def test_five_audit_bug_fixes(self) -> None:
        """Regression tests for locking/deletion consistency, unlabelled margin badge, position overwrite, and settings write race."""
        # 1 & 5. Stale save_cached_chapter with old generation must NOT recreate a deleted book directory
        bid = "f" * 64
        with temp_cache_dir("books"):
            book = Book(
                book_id=bid,
                title="Delete Race",
                source_format="pdf",
                chapters=[Chapter(chapter_id=0, title="Page 1", is_parsed=True, rendered_html="<p>Hi</p>")],
            )
            storage.save_cached_book(book)
            old_gen = storage.get_book_generation(bid)
            # 3. Direct save_reading_position clears any older queued position so flush_pending_saves cannot overwrite it
            storage.schedule_reading_position(bid, 0, 1, delay=10.0)
            storage.save_reading_position(bid, 0, 9)
            storage.flush_pending_saves()
            self.assertEqual(storage.load_reading_position(bid), (0, 9))

            storage.delete_cached_book(bid)
            self.assertFalse(storage.book_cache_dir(bid).exists())
            res = storage.save_cached_chapter(book, 0, expected_generation=old_gen)
            self.assertIsNone(res)
            self.assertFalse(storage.book_cache_dir(bid).exists())

        # 4. Out-of-order _write_settings_snapshot must NOT overwrite a newer already-written settings sequence
        with tempfile.TemporaryDirectory() as tmp:
            s_path = Path(tmp) / "settings.json"
            with mock.patch.object(config, "SETTINGS_PATH", s_path):
                old_seq = config._settings_written_seq
                config._write_settings_snapshot(old_seq + 2, {"theme": "dark"})
                config._write_settings_snapshot(old_seq + 1, {"theme": "light"})
                self.assertEqual(config.load_settings()["theme"], "dark")

        # 2. Isolated unlabelled left-margin pill badge beside italic prose must not raise NameError (badge_txt)
        doc = pymupdf.open()
        p = doc.new_page(width=595, height=842)
        p.insert_text((110, 120), "Regular body prose spanning across the page width cleanly.", fontsize=10.5, fontname="helv")
        p.draw_rect(pymupdf.Rect(58, 152, 98, 164), color=(0, 0, 0), fill=(0, 0, 0))
        p.insert_text((110, 162), "Isolated note aligned beside an unlabelled margin badge.", fontsize=10.0, fontname="heit")
        pdf_bytes = doc.tobytes()
        doc.close()
        with temp_cache_dir():
            bk = parser.open_pdf_lazy(pdf_bytes, "unlabelled_badge.pdf")
            plan = pdf_layout.prepare_pdf_page_plan(bk, 0, "Page 1", "", "Original", use_text_layer=True)
            self.assertEqual(plan.mode, "direct-regions")
            md = pdf_layout.assemble_regions_markdown(plan.regions)
            self.assertIn("> **Note**", md)
            storage.delete_cached_book(bk.book_id)

    def test_flush_pending_saves_scoped_to_single_book(self) -> None:
        """flush_pending_saves(book_id=...) flushes only the target book without touching other queued books."""
        bid_a = "1" * 64
        bid_b = "2" * 64
        with temp_cache_dir("books"):
            for bid in (bid_a, bid_b):
                storage.save_cached_book(
                    Book(
                        book_id=bid,
                        title=f"Book {bid[0]}",
                        source_format="pdf",
                        chapters=[Chapter(chapter_id=0, title="Page 1", is_parsed=False)],
                    )
                )
            storage.schedule_reading_position(bid_a, 0, 4, delay=60.0)
            storage.schedule_reading_position(bid_b, 0, 7, delay=60.0)
            storage.flush_pending_saves(book_id=bid_a)
            self.assertEqual(storage.load_reading_position(bid_a), (0, 4))
            # Book B remains queued and unwritten on disk until flushed
            self.assertEqual(storage.load_reading_position(bid_b), (0, 0))
            storage.flush_pending_saves()
            self.assertEqual(storage.load_reading_position(bid_b), (0, 7))
            storage.delete_cached_book(bid_a)
            storage.delete_cached_book(bid_b)

    def test_vector_diagram_inside_shaded_callout_is_extracted(self) -> None:
        """A vector diagram with boxes/arrows sitting inside a shaded callout box is extracted (both Tier 2 and Tier 3)."""
        doc = pymupdf.open()
        p = doc.new_page(width=504, height=666)
        # Shaded callout card background (fill-only, covering bullets + diagram + bottom prose)
        p.draw_rect(pymupdf.Rect(50, 60, 454, 460), fill=(0.82, 0.87, 0.90), color=None)
        p.insert_text((64, 88), "The global data section is divided into initialized and uninitialized data.", fontsize=9.5, fontname="helv")
        p.insert_text((64, 104), "A separate section is provided for argc and argv parameters passed to main.", fontsize=9.5, fontname="helv")
        # Stacked memory-layout vector diagram inside the shaded box
        for bi in range(5):
            y0 = 150 + bi * 26
            p.draw_rect(pymupdf.Rect(100, y0, 175, y0 + 26), color=(0.15, 0.15, 0.15), width=0.9)
        p.draw_line((260, 175), (178, 165), color=(0.15, 0.15, 0.15), width=1.0)
        p.draw_line((260, 210), (178, 200), color=(0.15, 0.15, 0.15), width=1.0)
        p.insert_text((112, 167), "argc, argv", fontsize=8.0, fontname="helv")
        p.insert_text((120, 193), "stack", fontsize=8.0, fontname="helv")
        p.insert_text((120, 245), "heap", fontsize=8.0, fontname="helv")
        p.insert_text((268, 175), "int main(int argc, char *argv[])", fontsize=8.0, fontname="cour")
        p.insert_text((268, 210), "values = malloc(sizeof(int)*5);", fontsize=8.0, fontname="cour")
        p.insert_text((64, 340), "The GNU size command can be used to determine the size of each section.", fontsize=9.5, fontname="helv")
        p.insert_text((64, 358), "Assuming the executable name is memory, the following output is shown.", fontsize=9.5, fontname="helv")
        pdf_bytes = doc.tobytes()
        doc.close()

        with temp_cache_dir():
            book = parser.open_pdf_lazy(pdf_bytes, "osc_mem_diagram.pdf")
            plan = pdf_layout.prepare_pdf_page_plan(book, 0, "Page 1", "", "Original", use_text_layer=True)
            self.assertEqual(plan.mode, "vision-page")
            # Tier 2 extracts the vector diagram cleanly without being swallowed by the callout card background
            self.assertGreaterEqual(len(plan.img_items), 1)

            # Tier 3 crop_vlm_figure_boxes keeps a rich vector diagram box even when text is inside
            md_vlm, items_vlm = pdf_layout.crop_vlm_figure_boxes(
                book,
                0,
                "Some intro\n\n[[FIGURE_BOX: 210, 150, 460, 880]]\n\nThe GNU size command...",
                pymupdf.Rect(0, 0, 504, 666),
            )
            self.assertIn("[[FIGURE_1]]", md_vlm)
            self.assertEqual(len(items_vlm), 1)
            storage.delete_cached_book(book.book_id)

        # Standalone '>' left behind when [[FIGURE_1]] splits a blockquote must NOT render as literal '&gt;'
        ch_bq_fig = parser._build_chapter_from_markdown(
            0,
            "Page 1",
            "> First bullet\n>\n> [[FIGURE_1]]\n>\n> The GNU `size` command.",
            ["fig-1"],
        )
        self.assertNotIn("<p>&gt;</p>", ch_bq_fig.rendered_html)
        self.assertNotIn("<p>></p>", ch_bq_fig.rendered_html)
        self.assertIn("<figure", ch_bq_fig.rendered_html)

    def test_figure_captioned_box_diagram_not_classified_as_table(self) -> None:
        """A grid/struct diagram captioned 'Figure 4.21 ...' must extract as a figure, never as a table."""
        doc = pymupdf.open()
        p = doc.new_page(width=504, height=666)
        # Outer divider + 3 side-by-side stacked struct columns (resembles OSC Figure 4.21)
        p.draw_line((60, 70), (60, 234), color=(0.2, 0.2, 0.2), width=0.8)
        p.draw_line((310, 70), (310, 234), color=(0.2, 0.2, 0.2), width=0.8)
        p.draw_line((440, 70), (440, 234), color=(0.2, 0.2, 0.2), width=0.8)
        for cx, label, items in (
            (72, "ETHREAD", ["thread start address", "pointer to parent", "other fields"]),
            (192, "KTHREAD", ["scheduling info", "kernel stack", "other fields"]),
            (325, "TEB", ["thread identifier", "user stack", "thread-local storage"]),
        ):
            p.insert_text((cx + 12, 108), label, fontsize=8.5, fontname="hebo")
            for ri, txt in enumerate(items):
                y0 = 118 + ri * 34
                p.draw_rect(pymupdf.Rect(cx, y0, cx + 100, y0 + 34), color=(0.15, 0.15, 0.15), fill=(0.85, 0.85, 0.85), width=0.8)
                p.insert_text((cx + 6, y0 + 20), txt, fontsize=7.5, fontname="helv")
        p.draw_line((172, 175), (192, 145), color=(0.1, 0.1, 0.1), width=1.0)
        p.draw_line((292, 175), (325, 145), color=(0.1, 0.1, 0.1), width=1.0)
        p.insert_text((130, 256), "Figure 4.21  Data structures of a Windows thread.", fontsize=8.5, fontname="hebo")
        p.insert_text((60, 290), "The KTHREAD includes scheduling and synchronization information for the thread.", fontsize=9.5, fontname="helv")
        pdf_bytes = doc.tobytes()
        doc.close()

        with temp_cache_dir():
            book = parser.open_pdf_lazy(pdf_bytes, "osc_fig421.pdf")
            plan = pdf_layout.prepare_pdf_page_plan(book, 0, "Page 1", "", "Original", use_text_layer=True)
            self.assertEqual(plan.mode, "direct-regions")
            self.assertGreaterEqual(len(plan.img_items), 1)
            self.assertFalse(any(r.kind == "table" for r in plan.regions))
            self.assertTrue(any(r.kind == "figure" for r in plan.regions))
            storage.delete_cached_book(book.book_id)

    def test_pdf_cover_page_renders_full_image_directly(self) -> None:
        """A full-bleed PDF cover page (page 0) renders directly as a full figure instead of routing to Vision."""
        doc = pymupdf.open()
        p = doc.new_page(width=504, height=666)
        # Manning-style cover: large brown panel + cream panel + title + subtitle + authors
        p.draw_rect(pymupdf.Rect(0, 0, 260, 666), fill=(0.45, 0.42, 0.36), color=None)
        p.draw_rect(pymupdf.Rect(260, 0, 504, 666), fill=(0.90, 0.86, 0.84), color=None)
        p.insert_text((36, 180), "Azure", fontsize=44, fontname="hebo", color=(0.2, 0.2, 0.2))
        p.insert_text((36, 230), "Infrastructure as Code", fontsize=28, fontname="hebo", color=(0.2, 0.2, 0.2))
        p.insert_text((36, 280), "With ARM templates and Bicep", fontsize=11, fontname="helv", color=(0.8, 0.8, 0.8))
        p.insert_text((36, 360), "Henry Been, Eduard Keilholz, Erwin Staal", fontsize=10, fontname="helv", color=(0.8, 0.8, 0.8))
        pdf_bytes = doc.tobytes()
        doc.close()

        with temp_cache_dir():
            book = parser.open_pdf_lazy(pdf_bytes, "azure_iac.pdf")
            plan = pdf_layout.prepare_pdf_page_plan(book, 0, "Page 1", "", "Original", use_text_layer=True)
            self.assertEqual(plan.mode, "direct-regions")
            self.assertEqual(len(plan.img_items), 1)
            self.assertIn("-cover0-", plan.img_items[0])
            self.assertEqual(len(plan.regions), 1)
            self.assertEqual(plan.regions[0].kind, "figure")
            storage.delete_cached_book(book.book_id)

    def test_manning_toc_dropcap_chapter_num_and_inline_square_bullets(self) -> None:
        """Manning TOC drop-cap chapter numbers merge into titles and inline ■ sub-entries split cleanly."""
        doc = pymupdf.open()
        p = doc.new_page(width=504, height=666)
        p.insert_text((220, 60), "CONTENTS", fontsize=11, fontname="hebo")
        p.insert_text((88, 120), "Writing ARM templates", fontsize=11, fontname="heit")
        p.insert_text((240, 120), "35", fontsize=11, fontname="helv")
        # Orphaned drop-cap chapter number slightly left and below baseline
        p.insert_text((62, 134), "3", fontsize=18, fontname="heit")
        p.insert_text((100, 152), "3.1  Resources", fontsize=9.5, fontname="helv")
        p.insert_text((200, 152), "36", fontsize=9.5, fontname="helv")
        p.insert_text((100, 174), "4.4  The clean-up phase", fontsize=9.5, fontname="helv")
        p.insert_text((240, 174), "82", fontsize=9.5, fontname="helv")
        # Wrapped inline ■ sub-entries (including line break right after a page number)
        p.insert_text((112, 190), "Incremental deployment mode 83 ■ Complete deployment mode", fontsize=8.0, fontname="heit")
        p.insert_text((112, 202), "83 ■ Combining deployment modes 84", fontsize=8.0, fontname="heit")
        p.insert_text((100, 224), "5.6  Using loops to create multiple resources", fontsize=9.5, fontname="helv")
        p.insert_text((290, 224), "112", fontsize=9.5, fontname="helv")
        p.insert_text((112, 238), "Using copy on variables 114 ■ Using copy on properties 115", fontsize=8.0, fontname="heit")
        p.insert_text((112, 250), "Using copy on output 116 ■ Waiting for a loop to finish, using", fontsize=8.0, fontname="heit")
        p.insert_text((112, 262), "dependsOn 117", fontsize=8.0, fontname="heit")
        # Extra dummy pages so resolver has valid page bounds
        for _ in range(120):
            doc.new_page(width=504, height=666)

        _hd, items = structured_pages.extract_toc_from_pdf_page(doc, doc[0], "manning-toc-test")
        doc.close()
        titles = [it.title for it in items]
        self.assertIn("3 Writing ARM templates", titles)
        self.assertNotIn("3", titles)
        self.assertIn("Incremental deployment mode", titles)
        self.assertIn("Complete deployment mode", titles)
        self.assertIn("Combining deployment modes", titles)
        self.assertIn("Using copy on variables", titles)
        self.assertIn("Using copy on properties", titles)
        self.assertIn("Using copy on output", titles)
        self.assertIn("Waiting for a loop to finish, using dependsOn", titles)
        self.assertFalse(any("■" in t for t in titles))

    def test_wide_single_label_diagram_box_stays_clustered(self) -> None:
        """A wide fill-only diagram bar with 1 label (like 'Azure Resource Manager') stays part of its diagram cluster."""
        doc = pymupdf.open()
        p = doc.new_page(width=504, height=666)
        # Top row boxes
        for ci in range(5):
            x0 = 60 + ci * 78
            p.draw_rect(pymupdf.Rect(x0, 180, x0 + 68, 220), fill=(0.7, 0.7, 0.72), color=(0.3, 0.3, 0.3), width=0.6)
        # Wide middle fill-only bar (> 0.42 * pw and >= 40pt tall) with only 1 label
        p.draw_rect(pymupdf.Rect(60, 232, 444, 276), fill=(0.7, 0.7, 0.72), color=None)
        p.insert_text((200, 258), "Azure Resource Manager", fontsize=9.0, fontname="helv")
        # Bottom row boxes
        for ci in range(3):
            x0 = 60 + ci * 132
            p.draw_rect(pymupdf.Rect(x0, 290, x0 + 118, 330), fill=(0.7, 0.7, 0.72), color=(0.3, 0.3, 0.3), width=0.6)
        p.insert_text((60, 380), "The structure of the Azure resource manager and the available Azure native tools", fontsize=9.0, fontname="hebo")
        pdf_bytes = doc.tobytes()
        doc.close()

        with temp_cache_dir():
            book = parser.open_pdf_lazy(pdf_bytes, "azure_arm_page2.pdf")
            plan = pdf_layout.prepare_pdf_page_plan(book, 0, "Page 2", "", "Original", use_text_layer=True)
            self.assertEqual(len(plan.img_items), 1)
            storage.delete_cached_book(book.book_id)

    def test_side_captioned_diagram_keeps_bottom_labels_and_clean_caption(self) -> None:
        """A right-side 'Figure 3.1 ...' caption beside bottom icon labels must not crop icons or merge labels into caption."""
        doc = pymupdf.open()
        p = doc.new_page(width=504, height=666)
        p.insert_text((70, 50), "36", fontsize=8.0, fontname="hebo")
        p.insert_text((200, 50), "CHAPTER 3 Writing ARM templates", fontsize=8.0, fontname="heit")
        # Diagram boxes (top + middle + bottom row)
        for ci in range(3):
            x0 = 90 + ci * 82
            p.draw_rect(pymupdf.Rect(x0, 95, x0 + 36, 125), fill=(0.5, 0.7, 0.65), color=(0.2, 0.3, 0.3), width=0.6)
        p.draw_rect(pymupdf.Rect(90, 150, 122, 182), fill=(0.3, 0.5, 0.8), color=(0.2, 0.3, 0.4), width=0.6)
        labels = ["Key Vault", "SQL Server", "SQL database"]
        for ci, lbl in enumerate(labels):
            x0 = 90 + ci * 82
            p.draw_rect(pymupdf.Rect(x0, 200, x0 + 36, 232), fill=(0.8, 0.7, 0.2), color=(0.3, 0.3, 0.2), width=0.6)
            p.insert_text((x0 - 4, 244), lbl, fontsize=7.5, fontname="helv")
        # Side caption aligned with bottom icon labels (right half of page)
        p.insert_text((312, 238), "Figure 3.1  A simple application", fontsize=7.5, fontname="hebo")
        p.insert_text((312, 249), "architecture", fontsize=7.5, fontname="hebo")
        # Body prose below
        p.insert_text(
            (72, 286),
            "While reading this chapter, you will create a template with these components one by one.",
            fontsize=9.5,
            fontname="helv",
        )
        pdf_bytes = doc.tobytes()
        doc.close()

        with temp_cache_dir():
            book = parser.open_pdf_lazy(pdf_bytes, "side_caption_fig31.pdf")
            plan = pdf_layout.prepare_pdf_page_plan(book, 0, "Page 60", "", "Original", use_text_layer=True)
            self.assertEqual(len(plan.img_items), 1)
            self.assertEqual(plan.mode, "direct-regions")
            md = pdf_layout.assemble_regions_markdown(plan.regions)
            self.assertNotIn("Key Vault", md)
            self.assertNotIn("SQL Server", md)
            self.assertNotIn("SQL database", md)
            self.assertIn("**Figure 3.1  A simple application** **architecture**", md)
            storage.delete_cached_book(book.book_id)

    def test_vision_unfenced_json_continuation_gets_fenced(self) -> None:
        """Vision-emitted unfenced JSON/ARM continuation fragments at page top are wrapped in ```json fences."""
        raw_md = (
            '"properties": { "value": "↪\n'
            "[listKeys(resourceId('Microsoft.Storage/storageAccounts', "
            "parameters('storageAccountName')), '2019-04-01').key1]\" } } ]\n\n"
            "This snippet adds a secret with the name `secretName`."
        )
        out = pdf_layout.reconcile_vision_callouts(raw_md, is_original=True)
        self.assertIn("```json\n", out)
        self.assertNotIn("↪", out)
        self.assertIn("This snippet adds a secret", out)

    def test_multiline_bold_diagram_annotations_stay_in_figure(self) -> None:
        """Multi-line bold diagram annotation columns below boxes/arrows must stay inside the figure band."""
        doc = pymupdf.open()
        p = doc.new_page(width=504, height=666)
        p.insert_text((72, 60), "4.1  An overview of the deployment process", fontsize=11.0, fontname="hebo")
        p.insert_text((72, 76), "All ARM deployments go through the same process for deployment. Figure 4.1 visualizes that process.", fontsize=9.5, fontname="helv")
        # Four diagram boxes in a row
        labels = ["Submit", "Validate", "Execute", "Clean up"]
        for ci, lbl in enumerate(labels):
            x0 = 90 + ci * 88
            p.draw_rect(pymupdf.Rect(x0, 110, x0 + 68, 150), fill=(0.7, 0.7, 0.72), color=(0.3, 0.3, 0.3), width=0.7)
            p.insert_text((x0 + 14, 134), lbl, fontsize=8.5, fontname="hebo")
        # Short multi-line bold annotation columns below the boxes (row 2+ > 6pt below drawings)
        cols = [
            ["A user submits a", "deployment using", "a tool, specifying a", "template, parameter", "file, and deployment", "scope."],
            ["ARM validates the", "deployment scope", "and necessary", "authorizations", "on that scope."],
            ["Depending on the", "deployment mode,", "ARM executes the", "necessary resource", "operations."],
            ["Depending on the", "deployment mode,", "ARM removes", "resources not listed", "in the template."],
        ]
        for ci, lines in enumerate(cols):
            x0 = 90 + ci * 88
            for li, line in enumerate(lines):
                p.insert_text((x0, 162 + li * 9), line, fontsize=7.0, fontname="hebo")
        p.insert_text((72, 232), "Figure 4.1  Template deployment process", fontsize=8.0, fontname="hebo")
        p.insert_text((72, 256), "First, the deployment has to be submitted to ARM. You can submit a deployment in many ways.", fontsize=9.5, fontname="helv")
        pdf_bytes = doc.tobytes()
        doc.close()

        with temp_cache_dir():
            book = parser.open_pdf_lazy(pdf_bytes, "fig41_annotations.pdf")
            plan = pdf_layout.prepare_pdf_page_plan(book, 0, "Page 1", "", "Original", use_text_layer=True)
            self.assertEqual(len(plan.img_items), 1)
            self.assertGreaterEqual(plan.img_rects[0].y1, 205.0)
            if plan.mode == "direct-regions":
                md = pdf_layout.assemble_regions_markdown(plan.regions)
                self.assertNotIn("deployment using", md)
                self.assertNotIn("authorizations", md)
                self.assertNotIn("resources not listed", md)
                self.assertIn("Figure 4.1", md)
            storage.delete_cached_book(book.book_id)

    def test_drop_cap_merges_into_opening_paragraph(self) -> None:
        """An oversized single-letter drop cap beside a lowercase opening line merges into 'Welcome...' instead of '# W'."""
        doc = pymupdf.open()
        p = doc.new_page(width=504, height=666)
        p.insert_text((360, 80), "Part 1", fontsize=22.0, fontname="heit")
        p.insert_text((320, 118), "Core PyTorch", fontsize=22.0, fontname="heit")
        p.insert_text((72, 210), "W", fontsize=34.0, fontname="tiro")
        p.insert_text((96, 206), "elcome to the first part of this book. This is where we start.", fontsize=10.0, fontname="tiro")
        p.insert_text((72, 220), "steps with PyTorch, gaining the fundamental skills needed.", fontsize=10.0, fontname="tiro")
        pdf_bytes = doc.tobytes()
        doc.close()

        with temp_cache_dir():
            book = parser.open_pdf_lazy(pdf_bytes, "pytorch_part1.pdf")
            plan = pdf_layout.prepare_pdf_page_plan(book, 0, "Part 1", "", "Original", use_text_layer=True)
            md = pdf_layout.assemble_regions_markdown(plan.regions)
            self.assertNotIn("# W\n", md)
            self.assertIn("Welcome to the first part of this book.", md)
            storage.delete_cached_book(book.book_id)

    def test_icon_candidates_skip_subrects_inside_large_diagram(self) -> None:
        """Small vector cells inside a larger diagram rect must not be returned as convention icon candidates."""
        doc = pymupdf.open()
        p = doc.new_page(width=504, height=666)
        # Large diagram outer frame spanning > 120pt wide and > 24pt tall
        p.draw_rect(pymupdf.Rect(60, 120, 320, 220), fill=(0.95, 0.95, 0.95), color=(0.2, 0.2, 0.2), width=0.8)
        # Small cells inside the diagram on the left half
        for ci in range(3):
            x0 = 70 + ci * 28
            p.draw_rect(pymupdf.Rect(x0, 140, x0 + 24, 164), fill=None, color=(0.2, 0.2, 0.2), width=0.6)
        # Standalone left-margin icon well outside the diagram
        p.draw_rect(pymupdf.Rect(30, 320, 56, 346), fill=(0.2, 0.4, 0.8), color=(0.1, 0.2, 0.4), width=0.6)
        cands = pdf_profile.extract_small_icon_candidates(p, max_x1_frac=0.48)
        doc.close()
        self.assertEqual(len(cands), 1)
        self.assertGreater(cands[0][0].y0, 300.0)

    def test_icon_candidates_skip_frameless_grid_cluster(self) -> None:
        """Small vector cells forming a frameless grid > 120pt wide must not become convention icon candidates."""
        doc = pymupdf.open()
        p = doc.new_page(width=504, height=666)
        # Frameless 6x2 grid of small cells spanning 6 * 24 = 144pt wide (> 120pt)
        for ri in range(2):
            for ci in range(6):
                x0 = 70 + ci * 24
                y0 = 120 + ri * 24
                p.draw_rect(pymupdf.Rect(x0, y0, x0 + 24, y0 + 24), fill=None, color=(0.2, 0.2, 0.2), width=0.6)
        # Standalone left-margin icon well outside the grid
        p.draw_rect(pymupdf.Rect(30, 320, 56, 346), fill=(0.2, 0.4, 0.8), color=(0.1, 0.2, 0.4), width=0.6)
        cands = pdf_profile.extract_small_icon_candidates(p, max_x1_frac=0.48)
        doc.close()
        self.assertEqual(len(cands), 1)
        self.assertGreater(cands[0][0].y0, 300.0)


if __name__ == "__main__":
    unittest.main()
