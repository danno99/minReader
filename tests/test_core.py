"""Unit tests for minReader core models, parser, caching, and TTS text rules."""

from __future__ import annotations

import asyncio
import logging
import pathlib
import tempfile
import unittest
from unittest.mock import AsyncMock, patch

import pymupdf
from ebooklib import epub

import config
import exporter
import hardcover
import llm
import models
import parser as reader_parser
import pdf_code
import pdf_layout
import pdf_profile
import storage
import structured_pages
from models import Book, Chapter, MediaItem, Sentence
from reader_ui.annotations import highlight_snippet
from reader_ui.library import compute_book_display, filter_and_sort_books
from tts import _SPACED_DASH_RE, _prepare_spoken_text


class TestCore(unittest.TestCase):
    def setUp(self) -> None:
        super().setUp()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = pathlib.Path(tmp.name)
        books_dir = root / "books"
        for target, attr, value in (
            (models, "CACHE_BOOKS_DIR", books_dir),
            (storage, "CACHE_BOOKS_DIR", books_dir),
            (hardcover, "CACHE_BOOKS_DIR", books_dir),
            (config, "SETTINGS_PATH", root / "settings.json"),
        ):
            patcher = patch.object(target, attr, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        pdf_profile._profile_cache.clear()
        self.addCleanup(pdf_profile._profile_cache.clear)

    def test_book_serialization_roundtrip_excludes_pdf_bytes(self) -> None:
        media = MediaItem(
            media_id="abc-img0",
            mime_type="image/png",
            data=b"\x89PNG\r\n\x1a\nfake",
        )
        sent = Sentence(sentence_id=0, text="Hello world", w0=0, word_count=2)
        ch = Chapter(
            chapter_id=0,
            title="Page 1",
            sentences=[sent],
            is_parsed=True,
            group_title="Chapter 1",
            rendered_html='<p><span class="w" id="w0-0">Hello</span> <span class="w" id="w0-1">world</span></p>',
        )
        book = Book(
            book_id="deadbeef",
            title="Sample",
            source_format="pdf",
            chapters=[ch],
            media={"abc-img0": media},
            pdf_bytes=b"%PDF-1.7 raw bytes",
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            media_dir = pathlib.Path(tmpdir) / "media"
            serialized = book.to_dict(media_dir)
            self.assertNotIn("pdf_bytes", serialized)
            self.assertNotIn("data_b64", serialized["media"]["abc-img0"])
            self.assertEqual(serialized["media"]["abc-img0"]["file_name"], "abc-img0.png")
            self.assertEqual(serialized["chapters"][0]["sentences"], ["Hello world"])

            restored = Book.from_dict(serialized, media_dir)
            self.assertEqual(restored.book_id, "deadbeef")
            self.assertIsNone(restored.pdf_bytes)
            self.assertEqual(restored.chapters[0].group_title, "Chapter 1")
            self.assertEqual(restored.chapters[0].word_count, 2)
            self.assertEqual(restored.chapters[0].find_sentence_for_word(1), 0)
            self.assertEqual(restored.media["abc-img0"].data, b"\x89PNG\r\n\x1a\nfake")

    def test_pdf_toc_chapter_grouping(self) -> None:
        doc = pymupdf.open()
        for i in range(12):
            page = doc.new_page()
            page.insert_text((72, 72), f"Page {i + 1}")
        doc.set_toc([
            [1, "Chapter 1", 1],
            [1, "Chapter 2", 5],
            [1, "Chapter 3", 10],
        ])
        pdf_bytes = doc.tobytes()
        doc.close()

        book = reader_parser.open_pdf_lazy(pdf_bytes, "toc_book.pdf")
        self.assertEqual(len(book.chapters), 12)
        groups = [c.group_title for c in book.chapters]
        self.assertEqual(groups[:4], ["Chapter 1"] * 4)
        self.assertEqual(groups[4:9], ["Chapter 2"] * 5)
        self.assertEqual(groups[9:], ["Chapter 3"] * 3)
        self.assertTrue(all(not c.is_parsed for c in book.chapters))

    def test_pdf_section_grouping_without_toc(self) -> None:
        doc = pymupdf.open()
        for i in range(23):
            page = doc.new_page()
            page.insert_text((72, 72), f"Page {i + 1}")
        pdf_bytes = doc.tobytes()
        doc.close()

        book = reader_parser.open_pdf_lazy(pdf_bytes, "no_toc.pdf")
        unique_groups = list(dict.fromkeys(c.group_title for c in book.chapters))
        self.assertEqual(
            unique_groups,
            ["Section 1 (pp. 1–10)", "Section 2 (pp. 11–20)", "Section 3 (pp. 21–23)"],
        )

    def test_epub_sha256_cache_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = pathlib.Path(tmpdir)
            cache_dir = tmp_path / "cache"
            ep_path = tmp_path / "sample.epub"

            eb = epub.EpubBook()
            eb.set_identifier("test-id")
            eb.set_title("Cached EPUB")
            eb.set_language("en")
            c1 = epub.EpubHtml(title="Opening", file_name="c1.xhtml", lang="en")
            c1.content = "<html><body><h1>Opening</h1><p>First sentence. Second sentence!</p></body></html>"
            eb.add_item(c1)
            eb.toc = (epub.Link("c1.xhtml", "Opening", "c1"),)
            eb.add_item(epub.EpubNcx())
            eb.add_item(epub.EpubNav())
            eb.spine = ["nav", c1]
            epub.write_epub(str(ep_path), eb)
            ep_bytes = ep_path.read_bytes()

            with patch.object(storage, "CACHE_BOOKS_DIR", cache_dir):
                book1, cached1 = reader_parser.parse_book_bytes(ep_bytes, "sample.epub")
                self.assertFalse(cached1)
                self.assertTrue((cache_dir / book1.book_id / "original.json").exists())

                book2, cached2 = reader_parser.parse_book_bytes(ep_bytes, "sample.epub")
                self.assertTrue(cached2)
                self.assertEqual(book2.title, "Cached EPUB")
                self.assertEqual(len(book2.chapters), len(book1.chapters))

    def test_spaced_dash_normalization_preserves_hyphenated_words(self) -> None:
        raw = "read-along text - A new clause -- and self-attention"
        normalized = _SPACED_DASH_RE.sub(" — ", raw)
        self.assertEqual(normalized, "read-along text — A new clause — and self-attention")

    def test_spoken_text_strips_empty_parens_and_reads_dotted_identifiers(self) -> None:
        raw = "Wrap sorted() around dictionary.keys() in Python 3.11."
        self.assertEqual(
            _prepare_spoken_text(raw),
            "Wrap sorted around dictionary dot keys in Python 3.11.",
        )

    def test_markdown_compact_spans_and_skips_code_blocks(self) -> None:
        md = (
            "Costs $100 and $200, while $x_1 + x_2$ is math.\n\n"
            "$$E = mc^2$$\n\n"
            "`hello_world.py`\n\n"
            "```python\nprint('skip me')\n```\n\n"
            "> **Note:** Keep this clean.\n\n"
            "> **Summary**\n>\n> Titled sidebar box.\n\n"
            "[[FIGURE]]\n\n"
            "*Figure 1. Architecture overview.*\n\n"
            "*On Windows*\n\n"
            "### TRY IT YOURSELF\n\n"
            "- **4-1. Pizzas:** Think of three kinds of pizza.\n\n"
            "Next line."
        )
        ch = reader_parser._build_chapter_from_markdown(0, "Page 1", md, [("image", "fig-1")])
        texts = [s.text for s in ch.sentences]
        self.assertIn("Costs $100 and $200, while is math.", texts)
        self.assertIn("On Windows", texts)
        self.assertIn("TRY IT YOURSELF", texts)
        self.assertIn("Next line.", texts)
        self.assertFalse(any("skip me" in t for t in texts))
        self.assertFalse(any("mc^2" in t for t in texts))
        self.assertIn('<span class="w" id="w0-0">Costs</span>', ch.rendered_html)
        self.assertIn('data-lang="python"', ch.rendered_html)
        self.assertIn('class="code-block-wrap"', ch.rendered_html)
        self.assertIn('<div class="code-block-title">hello_world.py</div>', ch.rendered_html)
        self.assertIn('class="callout-note"', ch.rendered_html)
        self.assertIn('class="callout-exercise"', ch.rendered_html)
        self.assertEqual(ch.rendered_html.count('class="callout-note"'), 2)
        self.assertIn("<figcaption>", ch.rendered_html)
        self.assertIn("<h4><em>", ch.rendered_html)
        self.assertIn('class="reader-math"', ch.rendered_html)
        self.assertIn('class="reader-inline-math"', ch.rendered_html)
        self.assertNotIn("data-chapter", ch.rendered_html)

    def test_external_media_and_language_scoped_cache(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            books_dir = pathlib.Path(tmpdir) / "books"

            media = MediaItem(
                media_id="book1-p1-img0",
                mime_type="image/png",
                data=b"\x89PNG\r\n\x1a\nexternal-bytes",
            )
            ch = Chapter(
                chapter_id=0,
                title="Page 1",
                is_parsed=True,
                group_title="Chapter 1",
                rendered_html=f'<figure class="reader-figure"><img src="/api/media/{media.media_id}" /></figure>',
            )
            book = Book(
                book_id="sha256test",
                title="Bilingual PDF",
                source_format="pdf",
                chapters=[ch],
                media={media.media_id: media},
            )

            with patch.object(storage, "CACHE_BOOKS_DIR", books_dir):
                orig_path = storage.save_cached_book(book, target_language="Original")
                en_path = storage.save_cached_book(book, target_language="English")

                self.assertEqual(orig_path, books_dir / "sha256test" / "original.json")
                self.assertEqual(en_path, books_dir / "sha256test" / "english.json")
                self.assertTrue((books_dir / "sha256test" / "media" / "book1-p1-img0.png").exists())
                # Book JSON should reference the external file, not embed base64 bytes.
                self.assertNotIn("data_b64", orig_path.read_text(encoding="utf-8"))

                loaded = storage.load_cached_book("sha256test", target_language="English")
                self.assertIsNotNone(loaded)
                self.assertEqual(loaded.media[media.media_id].data, b"\x89PNG\r\n\x1a\nexternal-bytes")

    def test_library_meta_source_pdf_cleanup_and_delete(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            books_dir = pathlib.Path(tmpdir) / "books"
            doc = pymupdf.open()
            for i in range(2):
                page = doc.new_page()
                page.insert_text((72, 72), f"Page {i + 1}")
            pdf_bytes = doc.tobytes()
            doc.close()

            with patch.object(storage, "CACHE_BOOKS_DIR", books_dir):
                book, from_cache = reader_parser.parse_book_bytes(pdf_bytes, "test.pdf")
                self.assertFalse(from_cache)
                src_pdf = storage.book_source_pdf_path(book.book_id)
                self.assertTrue(src_pdf.exists())
                self.assertTrue((books_dir / book.book_id / "meta.json").exists())

                # Reopening partial PDF from cache keeps pdf_bytes out of RAM and reads source.pdf on demand.
                reopened = storage.load_cached_book(book.book_id)
                self.assertIsNotNone(reopened)
                self.assertIsNone(reopened.pdf_bytes)
                self.assertTrue(storage.has_pdf_source(reopened))

                # Library listing reports parsed progress cleanly.
                listed = storage.list_cached_books()
                self.assertEqual(len(listed), 1)
                self.assertEqual(listed[0]["parsed_chapters"], 0)
                self.assertEqual(listed[0]["total_chapters"], 2)

                # Even once 100% parsed, source.pdf is kept for original PDF side-by-side preview.
                for ch in book.chapters:
                    ch.is_parsed = True
                storage.save_cached_book(book)
                self.assertTrue(src_pdf.exists())
                self.assertIsNotNone(storage.render_pdf_page_image(book.book_id, 0, dpi=72))
                self.assertEqual(storage.list_cached_books()[0]["parsed_chapters"], 2)

                # Deleting cancels pending debounced saves and removes the folder.
                storage.schedule_meta_update(book, delay=10.0)
                storage.delete_cached_book(book.book_id)
                self.assertFalse((books_dir / book.book_id).exists())
                self.assertEqual(storage.list_cached_books(), [])

    def test_nested_list_word_wrapping(self) -> None:
        md = (
            "## Key Takeaways\n\n"
            "- Outer item one\n"
            "  - Nested child item\n"
            "- Outer item two\n"
        )
        ch = reader_parser._build_chapter_from_markdown(0, "Page 13", md, [])
        texts = [s.text for s in ch.sentences]
        self.assertEqual(
            texts,
            [
                "Key Takeaways",
                "Outer item one",
                "Nested child item",
                "Outer item two",
            ],
        )
        self.assertIn('<span class="w" id="w0-2">Outer</span>', ch.rendered_html)
        self.assertIn('<span class="w" id="w0-5">Nested</span>', ch.rendered_html)

    def test_structured_toc_extraction_and_clickable_jumps(self) -> None:
        doc = pymupdf.open()
        # 4 front-matter pages (i..iv) + 12 body pages (1..12)
        for i in range(16):
            p = doc.new_page(width=612, height=792)
            if i >= 4:
                p.insert_text((72, 72), f"Body page {i - 3}")
        doc.set_page_labels([
            {"startpage": 0, "style": "r", "firstpagenum": 1},
            {"startpage": 4, "style": "D", "firstpagenum": 1},
        ])
        toc_page = doc[1]
        toc_page.insert_text((72, 72), "Table of Contents", fontsize=16, fontname="hebo")
        toc_page.insert_text((72, 118), "Chapter 1: Getting Started", fontsize=12, fontname="hebo")
        toc_page.insert_text((510, 118), "1", fontsize=12, fontname="hebo")
        toc_page.insert_text((72, 140), "Setting Up Your Environment . . . . . .", fontsize=10, fontname="hebo")
        toc_page.insert_text((510, 140), "2", fontsize=10, fontname="hebo")
        toc_page.insert_text((96, 158), "Installing Python on Linux", fontsize=10, fontname="helv")
        toc_page.insert_text((510, 158), "4", fontsize=10, fontname="helv")
        toc_page.insert_text((96, 176), "Working with Very Long Wrapped", fontsize=10, fontname="helv")
        toc_page.insert_text((96, 189), "Section Titles Across Lines", fontsize=10, fontname="helv")
        toc_page.insert_text((510, 189), "6", fontsize=10, fontname="helv")
        toc_page.insert_text((96, 208), "Exercise 1-1: Hello World", fontsize=10, fontname="heit")
        toc_page.insert_text((510, 208), "9", fontsize=10, fontname="heit")
        toc_page.insert_text((300, 765), "ii", fontsize=9, fontname="helv")  # running footer
        toc_page.insert_link({"kind": pymupdf.LINK_GOTO, "from": pymupdf.Rect(70, 108, 530, 124), "page": 4})

        # Continuation TOC page (index 2, printed 'iii') with an italic running header at y=8.5% ("Table of Contents  iii")
        toc_cont = doc[2]
        toc_cont.insert_text((72, 66), "Table of Contents", fontsize=10, fontname="heit")
        toc_cont.insert_text((510, 66), "iii", fontsize=10, fontname="helv")
        toc_cont.insert_text((72, 118), "Chapter 2: Next Steps", fontsize=12, fontname="hebo")
        toc_cont.insert_text((510, 118), "10", fontsize=12, fontname="hebo")
        toc_cont.insert_text((72, 140), "Variables and Types", fontsize=10, fontname="hebo")
        toc_cont.insert_text((510, 140), "11", fontsize=10, fontname="hebo")
        toc_cont.insert_text((96, 158), "Working with Strings", fontsize=10, fontname="helv")
        toc_cont.insert_text((510, 158), "12", fontsize=10, fontname="helv")

        self.assertEqual(structured_pages.classify_pdf_page(toc_page, "Table of Contents"), "toc")
        self.assertEqual(structured_pages.classify_pdf_page(toc_cont, "Table of Contents"), "toc")
        pdf_bytes = doc.tobytes()
        doc.close()

        with tempfile.TemporaryDirectory() as tmpdir:
            books_dir = pathlib.Path(tmpdir) / "books"
            with patch.object(storage, "CACHE_BOOKS_DIR", books_dir):
                book, _ = reader_parser.parse_book_bytes(pdf_bytes, "toc_test.pdf")
                book.chapters[1].group_title = "Table of Contents"
                book.chapters[2].group_title = "Table of Contents"
                with patch.object(reader_parser, "llm_parse_page_async", new_callable=AsyncMock) as mock_prose, patch.object(
                    reader_parser, "llm_parse_structured_page_async", new_callable=AsyncMock
                ) as mock_struct:
                    ch = asyncio.run(reader_parser.parse_pdf_page_async(book, 1))
                    ch_cont = asyncio.run(reader_parser.parse_pdf_page_async(book, 2))
                    mock_prose.assert_not_called()
                    mock_struct.assert_not_called()

                self.assertTrue(ch.is_parsed)
                # Continuation page must strip its italic "Table of Contents  iii" running header
                self.assertNotIn("Table of Contents", ch_cont.rendered_html.split("</h1>", 1)[1])
                self.assertIn("Chapter 2: Next Steps", ch_cont.rendered_html)
                self.assertIn('class="reader-toc-page"', ch.rendered_html)
                self.assertIn('class="toc-page-title">Table of Contents</h2>', ch.rendered_html)
                # Chapter heading at level 0 (no leader); bold body-size section at level 1 (is-bold + leader, NOT heading)
                self.assertIn('toc-row-item toc-lvl-0 is-heading is-clickable" data-jump-page="4"', ch.rendered_html)
                self.assertIn('toc-row-item toc-lvl-1 is-bold is-clickable" data-jump-page="5"', ch.rendered_html)
                self.assertIn('toc-row-item toc-lvl-2 is-clickable" data-jump-page="7"', ch.rendered_html)
                self.assertEqual(ch.rendered_html.count("is-heading"), 1)
                # Shows only the resolved PDF page number (printed page 1 -> PDF page 5)
                self.assertIn('<span class="toc-page">5</span>', ch.rendered_html)
                self.assertNotIn("toc-printed", ch.rendered_html)
                # Wrapped 2-line title merged into one clickable entry (printed page 6 -> pdf_idx 9)
                self.assertIn("Working with Very Long Wrapped Section Titles Across Lines", ch.rendered_html)
                self.assertIn('data-jump-page="9"', ch.rendered_html)
                # Italic row preserved & footer omitted
                self.assertIn("is-italic", ch.rendered_html)
                self.assertNotIn(">ii<", ch.rendered_html)
                storage.delete_cached_book(book.book_id)

    def test_toc_correlates_reset_appendix_pages_with_outline_and_page_labels(self) -> None:
        """Printed TOC appendices whose page numbers reset to 1 must correlate with the PDF outline and /PageLabels."""
        doc = pymupdf.open()
        # 50 pages: front (0..3), main book 1..20 (4..23), Appendix A A-1..A-10 (24..33), Appendix B B-1..B-10 (34..43), Credits (44), Index (45..49)
        for _ in range(50):
            doc.new_page(width=540, height=720)
        doc.set_page_labels([
            {"startpage": 0, "prefix": "", "style": "r", "firstpagenum": 1},
            {"startpage": 4, "prefix": "", "style": "D", "firstpagenum": 1},
            {"startpage": 24, "prefix": "A-", "style": "D", "firstpagenum": 1},
            {"startpage": 34, "prefix": "B-", "style": "D", "firstpagenum": 1},
            {"startpage": 44, "prefix": "", "style": "D", "firstpagenum": 963},
        ])
        doc.set_toc([
            [1, "PART ONE OVERVIEW", 5],
            [2, "Chapter 1 Introduction", 5],
            [1, "PART TEN APPENDICES", 25],
            [2, "Appendix A Influential Operating Systems", 25],
            [3, "A.1 Feature Migration", 25],
            [3, "A.11 CP/M and MS/DOS", 30],
            [3, "A.12 Macintosh Operating System and Windows", 31],
            [3, "Further Reading", 33],
            [2, "Appendix B Windows", 35],
            [3, "B.1 History", 35],
            [1, "Credits", 45],
            [1, "Index", 47],
        ])

        p = doc[2]
        p.insert_text((85, 65), "PART TEN APPENDICES", fontsize=14.0, fontname="hebo")
        p.insert_text((85, 92), "Chapter A  Influential Operating Systems", fontsize=12.0, fontname="hebo")
        # Two columns under Chapter A with 9pt em-quad gap before printed page numbers
        for y, code, title, pg in (
            (110, "A.1", "Feature Migration", "1"),
            (122, "A.2", "Early Systems", "2"),
            (134, "A.3", "Atlas", "4"),
            (146, "A.4", "CTSS", "5"),
        ):
            p.insert_text((85, y), code, fontsize=9.0, fontname="helv")
            p.insert_text((104, y), title, fontsize=9.0, fontname="helv")
            p.insert_text((195, y), pg, fontsize=9.0, fontname="helv")
        p.insert_text((265, 110), "A.11", fontsize=9.0, fontname="helv")
        p.insert_text((290, 110), "CP/M and MS/DOS", fontsize=9.0, fontname="helv")
        p.insert_text((380, 110), "7", fontsize=9.0, fontname="helv")
        p.insert_text((265, 122), "A.12", fontsize=9.0, fontname="helv")
        p.insert_text((290, 122), "Macintosh Operating System and", fontsize=9.0, fontname="helv")
        p.insert_text((290, 134), "Windows", fontsize=9.0, fontname="helv")
        p.insert_text((336, 134), "8", fontsize=9.0, fontname="helv")
        p.insert_text((290, 146), "Further Reading", fontsize=9.0, fontname="helv")
        p.insert_text((366, 146), "10", fontsize=9.0, fontname="helv")
        # Chapter B + Further Reading (not in outline -> must resolve via B-10 /PageLabel, never Appendix A!)
        p.insert_text((85, 180), "Chapter B  Windows 7", fontsize=12.0, fontname="hebo")
        for y, code, title, pg in (
            (198, "B.1", "History", "1"),
            (210, "B.2", "Design Principles", "3"),
        ):
            p.insert_text((85, y), code, fontsize=9.0, fontname="helv")
            p.insert_text((104, y), title, fontsize=9.0, fontname="helv")
            p.insert_text((195, y), pg, fontsize=9.0, fontname="helv")
        p.insert_text((265, 198), "B.3", fontsize=9.0, fontname="helv")
        p.insert_text((290, 198), "Summary", fontsize=9.0, fontname="helv")
        p.insert_text((344, 198), "8", fontsize=9.0, fontname="helv")
        p.insert_text((290, 210), "Further Reading", fontsize=9.0, fontname="helv")
        p.insert_text((366, 210), "10", fontsize=9.0, fontname="helv")
        # Credits + Index at bottom (must come AFTER B's right column and resolve to 45 and 47!)
        p.insert_text((85, 250), "Credits", fontsize=12.0, fontname="hebo")
        p.insert_text((138, 250), "963", fontsize=12.0, fontname="hebo")
        p.insert_text((85, 272), "Index", fontsize=12.0, fontname="hebo")
        p.insert_text((138, 272), "965", fontsize=12.0, fontname="hebo")

        bid = "osc_appendix_toc_test"
        structured_pages.evict_page_resolver(bid)
        _hd, items = structured_pages.extract_toc_from_pdf_page(doc, doc[2], bid)
        doc.close()

        by_title = [(it.title, (it.pdf_page_idx + 1) if it.pdf_page_idx is not None else None) for it in items]
        self.assertIn(("PART TEN APPENDICES", 25), by_title)
        self.assertIn(("Chapter A Influential Operating Systems", 25), by_title)
        self.assertIn(("A.1 Feature Migration", 25), by_title)
        self.assertIn(("A.2 Early Systems", 26), by_title)
        self.assertIn(("A.11 CP/M and MS/DOS", 30), by_title)
        self.assertIn(("A.12 Macintosh Operating System and Windows", 31), by_title)
        self.assertIn(("Chapter B Windows 7", 35), by_title)
        self.assertIn(("B.1 History", 35), by_title)
        self.assertIn(("Credits", 45), by_title)
        self.assertIn(("Index", 47), by_title)
        # B's Further Reading (printed 10) must resolve via B-10 -> PDF page 44, NOT Appendix A's page 33!
        fr_pages = [pg for t, pg in by_title if t == "Further Reading"]
        self.assertEqual(fr_pages, [33, 44])
        # Strict monotonicity across the entire TOC page (Credits & Index stay after B's right column!)
        resolved_pages = [pg for _t, pg in by_title if pg is not None]
        self.assertEqual(resolved_pages, sorted(resolved_pages))

    def test_structured_index_extraction_two_column_and_jumps(self) -> None:
        doc = pymupdf.open()
        # 2 front pages + 14 body pages with footer page numbers (printed p = pdf_idx - 1) + 1 index page
        for i in range(17):
            p = doc.new_page(width=612, height=792)
            if 2 <= i <= 15:
                p.insert_text((72, 120), f"This is normal body text discussing topic {i}.")
                p.insert_text((300, 760), str(i - 1), fontsize=9, fontname="helv")

        idx_page = doc[16]
        idx_page.insert_text((72, 76), "Index", fontsize=18, fontname="hebo")
        # Left column (x ~ 60..270)
        left_lines = [
            (60, 125, "A", True, 11),
            (60, 145, "agents, 1, 3-5", False, 9.5),
            (74, 160, "tool calling, 6", False, 9.5),
            (60, 175, "async I/O,", False, 9.5),
            (74, 188, "8, 10", False, 9.5),
            (60, 204, "automation, See also agents", False, 9.5),
            (60, 224, "B", True, 11),
            (60, 242, "bookmarks, 4", False, 9.5),
            (60, 258, "buffers, 7", False, 9.5),
        ]
        # Right column (x ~ 330..540)
        right_lines = [
            (330, 125, "C", True, 11),
            (330, 145, "caching, 2, 9", False, 9.5),
            (344, 160, "eviction, 11", False, 9.5),
            (330, 176, "containers, 12", False, 9.5),
            (330, 192, "context window, 5, 13", False, 9.5),
            (330, 208, "copy buttons, 14", False, 9.5),
            (330, 224, "coroutines, 8", False, 9.5),
        ]
        for x, y, txt, bold, sz in left_lines + right_lines:
            idx_page.insert_text((x, y), txt, fontsize=sz, fontname="hebo" if bold else "helv")

        self.assertEqual(structured_pages.classify_pdf_page(idx_page, "Index"), "index")
        pdf_bytes = doc.tobytes()
        doc.close()

        with tempfile.TemporaryDirectory() as tmpdir:
            books_dir = pathlib.Path(tmpdir) / "books"
            with patch.object(storage, "CACHE_BOOKS_DIR", books_dir):
                book, _ = reader_parser.parse_book_bytes(pdf_bytes, "idx_test.pdf")
                book.chapters[16].group_title = "Index"
                with patch.object(reader_parser, "llm_parse_page_async", new_callable=AsyncMock) as mock_prose, patch.object(
                    reader_parser, "llm_parse_structured_page_async", new_callable=AsyncMock
                ) as mock_struct:
                    ch = asyncio.run(reader_parser.parse_pdf_page_async(book, 16))
                    mock_prose.assert_not_called()
                    mock_struct.assert_not_called()

                self.assertIn('class="reader-index"', ch.rendered_html)
                self.assertIn('<h2 class="index-page-title">Index</h2>', ch.rendered_html)
                self.assertIn('<div class="idx-letter">A</div>', ch.rendered_html)
                self.assertIn('<div class="idx-letter">B</div>', ch.rendered_html)
                self.assertIn('<div class="idx-letter">C</div>', ch.rendered_html)
                # Column order: B appears before C
                self.assertLess(ch.rendered_html.index(">B<"), ch.rendered_html.index(">C<"))
                # Hanging indent sub-entry preserved & continuation line merged
                self.assertIn('class="idx-entry idx-lvl-1"><span class="idx-term">tool calling</span>', ch.rendered_html)
                self.assertIn('<span class="idx-term">async I/O</span>', ch.rendered_html)
                # Cross-reference italicized
                self.assertIn("<em>See also</em> agents", ch.rendered_html)
                # Printed page 1 -> PDF page 3 (pdf_idx 2), range 3-5 -> PDF pages 5–7 (pdf_idx 4)
                self.assertIn('class="idx-page-link" data-jump-page="2" title="Jump to PDF page 3">3</a>', ch.rendered_html)
                self.assertIn('class="idx-page-link" data-jump-page="4" title="Jump to PDF page 5">5–7</a>', ch.rendered_html)
                storage.delete_cached_book(book.book_id)

        # Packt-style 2-column index: right-aligned page numbers in left column (x~265..290) + space-separated refs
        doc2 = pymupdf.open()
        for i in range(10):
            p = doc2.new_page(width=612, height=792)
            p.insert_text((72, 120), f"Body {i}")
            p.insert_text((300, 760), str(i + 1), fontsize=9, fontname="helv")
        p_idx = doc2.new_page(width=612, height=792)
        p_idx.insert_text((50, 76), "Index", fontsize=18, fontname="hebo")
        packt_left = [
            (50, 125, "A", True, 11),
            (50, 145, "guardrails, using", False, 9.5),
            (270, 145, "3 - 5", False, 9.5),
            (50, 160, "language model, using", False, 9.5),
            (278, 160, "6", False, 9.5),
            (50, 175, "logs", False, 9.5),
            (278, 175, "7", False, 9.5),
            (50, 190, "loop, limiting", False, 9.5),
            (274, 190, "8, 9", False, 9.5),
            (50, 205, "Python 3", False, 9.5),
            (62, 220, "installing", False, 9.5),
            (278, 220, "2", False, 9.5),
        ]
        packt_right = [
            (320, 125, "B", True, 11),
            (320, 145, "approval record", False, 9.5),
            (332, 160, "preparing", False, 9.5),
            (535, 160, "4, 5", False, 9.5),
            (320, 175, "authentication", False, 9.5),
            (545, 175, "7", False, 9.5),
            (320, 190, "summary output, parsing", False, 9.5),
            (535, 190, "6 - 8", False, 9.5),
            (320, 205, "C", True, 11),
            (320, 220, "chatbot", False, 9.5),
            (545, 220, "3", False, 9.5),
        ]
        for x, y, txt, bold, sz in packt_left + packt_right:
            p_idx.insert_text((x, y), txt, fontsize=sz, fontname="hebo" if bold else "helv")
        _h, packt_entries = structured_pages.extract_index_from_pdf_page(doc2, p_idx, "packt-idx")
        doc2.close()
        by_term = {e.text: e for e in packt_entries if e.kind == "entry"}
        self.assertIn("guardrails, using", by_term)
        self.assertEqual([r[0] for r in by_term["guardrails, using"].refs], ["3–5"])
        self.assertIn("preparing", by_term)
        self.assertEqual(by_term["preparing"].level, 1)
        self.assertEqual([r[0] for r in by_term["preparing"].refs], ["4", "5"])
        self.assertIn("summary output, parsing", by_term)
        self.assertEqual([r[0] for r in by_term["summary output, parsing"].refs], ["6–8"])
        # "Python 3" must NOT have "3" stripped as a page ref
        self.assertIn("Python 3", by_term)
        self.assertEqual(by_term["Python 3"].refs, [])

        # Bold-entry asymmetric 2-column index: numeric terms, trailing ". See also", wrapped L1/L2 & unclosed paren, adaptive 9pt indents
        doc_osc = pymupdf.open()
        for i in range(25):
            pb = doc_osc.new_page(width=504, height=720)
            pb.insert_text((72, 120), f"Body {i}")
            pb.insert_text((250, 690), str(i + 1), fontsize=9, fontname="helv")
        p_osc = doc_osc.new_page(width=504, height=720)
        p_osc.insert_text((85, 72), "Index", fontsize=16, fontname="hebo")
        osc_left = [
            (96.0, 110, "4-byte pages, 3, 4", True, 9.0),
            (96.0, 122, "32-byte memory, 3, 4", True, 9.0),
            (96.0, 134, "50-percent rule, 5", True, 9.0),
            (96.0, 146, "64-bit computing, 6", True, 9.0),
            (96.0, 162, "A", True, 10.0),
            (96.0, 176, "API (application program interface),", True, 9.0),
            (122.9, 187, "7-9. See also specific types", False, 9.0),
            (96.0, 199, "IA-32, 10", True, 9.0),
            (96.0, 211, "NVM devices, see nonvolatile memory", True, 9.0),
            (122.9, 222, "devices", True, 9.0),
            (96.0, 234, "operating system(s):", True, 9.0),
            (104.9, 246, "operations, 11-12", False, 9.0),
            (113.9, 258, "dual-mode, 12", False, 9.0),
            (113.9, 270, "multilevel feedback-queue scheduling", False, 9.0),
            (122.9, 281, "of, 13-14", False, 9.0),
            (113.9, 293, "and timer, 14", False, 9.0),
        ]
        osc_right = [
            (285.0, 110, "page replacement, 15-16. See also frame", True, 9.0),
            (311.9, 121, "allocation", True, 9.0),
            (285.0, 133, "RAID level 1 + 0, 17", True, 9.0),
            (285.0, 145, "scheduling, 18", True, 9.0),
            (285.0, 157, "semaphores, 19", True, 9.0),
            (285.0, 169, "sockets, 20", True, 9.0),
            (285.0, 181, "threads, 21", True, 9.0),
            (285.0, 193, "VMCSs (virtual machine control", True, 9.0),
            (311.9, 204, "structures), 22", True, 9.0),
        ]
        for x, y, txt, bold, sz in osc_left + osc_right:
            p_osc.insert_text((x, y), txt, fontsize=sz, fontname="hebo" if bold else "helv")
        _h_osc, osc_entries = structured_pages.extract_index_from_pdf_page(doc_osc, p_osc, "osc-idx-adv")
        ch_osc = structured_pages.render_index_chapter(25, "Page 26", "Index", _h_osc, osc_entries)
        doc_osc.close()
        osc_by_term = {e.text: e for e in osc_entries if e.kind == "entry"}
        # All 4 numeric terms remain separate with clickable refs
        for t_num in ("4-byte pages", "32-byte memory", "50-percent rule", "64-bit computing", "IA-32", "RAID level 1 + 0"):
            self.assertIn(t_num, osc_by_term)
            self.assertTrue(osc_by_term[t_num].refs)
        # Trailing ". See also ..." preserves clickable page refs AND renders italicized tail
        api_e = osc_by_term["API (application program interface)"]
        self.assertEqual([r[0] for r in api_e.refs], ["7–9"])
        self.assertIn("See also specific types", api_e.see_tail)
        self.assertIn('class="idx-see">. <em>See also</em> specific types</span>', ch_osc.rendered_html)
        # Wrapped See/See-also, unclosed paren, and singleton L2 continuation all merge cleanly
        self.assertIn("NVM devices, see nonvolatile memory devices", osc_by_term)
        pr_e = osc_by_term["page replacement"]
        self.assertEqual([r[0] for r in pr_e.refs], ["15–16"])
        self.assertIn("See also frame allocation", pr_e.see_tail)
        self.assertIn("VMCSs (virtual machine control structures)", osc_by_term)
        self.assertEqual(osc_by_term["dual-mode"].level, 2)
        self.assertIn("multilevel feedback-queue scheduling of", osc_by_term)
        self.assertEqual(osc_by_term["multilevel feedback-queue scheduling of"].level, 2)

        # 3-column index page must split left -> middle -> right without merging columns
        doc_3c = pymupdf.open()
        for i in range(15):
            pb = doc_3c.new_page(width=612, height=792)
            pb.insert_text((72, 120), f"Body {i}")
            pb.insert_text((300, 760), str(i + 1), fontsize=9, fontname="helv")
        p_3c = doc_3c.new_page(width=612, height=792)
        p_3c.insert_text((48, 60), "Index", fontsize=16, fontname="hebo")
        for ci, x_col in enumerate((48, 224, 400)):
            for ri in range(8):
                p_3c.insert_text((x_col, 110 + ri * 14), f"col{ci}_term{ri}, {ri + 1}", fontsize=8.5, fontname="helv")
        self.assertEqual(structured_pages.classify_pdf_page(p_3c, "Index"), "index")
        _h3, e3 = structured_pages.extract_index_from_pdf_page(doc_3c, p_3c, "three-col-idx")
        doc_3c.close()
        terms3 = [e.text for e in e3 if e.kind == "entry"]
        self.assertEqual(len(terms3), 24)
        self.assertLess(terms3.index("col0_term7"), terms3.index("col1_term0"))
        self.assertLess(terms3.index("col1_term7"), terms3.index("col2_term0"))

        # O'Reilly-style TOC & Index running headers/footers with pipe separators and margin rules
        # (e.g. "x | Table of Contents" at y=86%, "412 | Index" at y=8%, "Index | 413" at y=86%) must be pruned
        # while preserving genuine TOC entries like "Index .... 375".
        doc3 = pymupdf.open()
        ptoc = doc3.new_page(width=612, height=792)
        ptoc.insert_text((72, 62), "Table of Contents  |  ix", fontsize=8.0, fontname="helv")
        ptoc.draw_line((72, 70), (540, 70), color=(0.75, 0.75, 0.75))
        ptoc.insert_text((90, 120), "Creating Custom Transformers for the Importer", fontsize=9.5, fontname="helv")
        ptoc.insert_text((515, 120), "364", fontsize=9.5, fontname="helv")
        ptoc.insert_text((90, 136), "Doing the Actual Migration", fontsize=9.5, fontname="helv")
        ptoc.insert_text((515, 136), "369", fontsize=9.5, fontname="helv")
        ptoc.insert_text((72, 152), "Conclusion", fontsize=9.5, fontname="helv")
        ptoc.insert_text((515, 152), "373", fontsize=9.5, fontname="helv")
        ptoc.insert_text((72, 180), "Index. . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 375", fontsize=9.5, fontname="hebo")
        ptoc.draw_line((72, 668), (540, 668), color=(0.75, 0.75, 0.75))
        ptoc.insert_text((72, 684), "x  |  Table of Contents", fontsize=8.0, fontname="hebo")
        _ht, oreilly_toc_items = structured_pages.extract_toc_from_pdf_page(doc3, ptoc, "oreilly-toc")
        toc_titles = [it.title for it in oreilly_toc_items]
        self.assertIn("Index", toc_titles)
        self.assertIn("Conclusion", toc_titles)
        self.assertFalse(any("Table of Contents" in t for t in toc_titles))

        pidx3 = doc3.new_page(width=612, height=792)
        pidx3.insert_text((72, 62), "412  |  Index", fontsize=8.0, fontname="helv")
        pidx3.draw_line((72, 70), (540, 70), color=(0.75, 0.75, 0.75))
        for ri in range(9):
            y_r = 120 + ri * 18
            pidx3.insert_text((72, y_r), f"alpha{ri}, {10 + ri}", fontsize=9.5, fontname="helv")
            pidx3.insert_text((320, y_r), f"beta{ri}, {40 + ri}", fontsize=9.5, fontname="helv")
        pidx3.draw_line((72, 668), (540, 668), color=(0.75, 0.75, 0.75))
        pidx3.insert_text((440, 684), "Index  |  413", fontsize=8.0, fontname="hebo")
        _hi, oreilly_idx_entries = structured_pages.extract_index_from_pdf_page(doc3, pidx3, "oreilly-idx")
        doc3.close()
        idx_terms = [e.text for e in oreilly_idx_entries]
        self.assertIn("alpha0", idx_terms)
        self.assertIn("beta5", idx_terms)
        self.assertFalse(any("Index" in t or "412" in t or "413" in t for t in idx_terms))

    def test_prose_page_and_scanned_fallback_parsers(self) -> None:
        doc = pymupdf.open()
        doc.new_page(width=612, height=792)
        doc.new_page(width=612, height=792)
        doc.new_page(width=612, height=792)
        prose_page = doc[0]
        for idx in range(10):
            prose_page.insert_text(
                (72, 100 + idx * 18),
                f"In section {idx + 1}, this long prose sentence explains how Python dictionaries map keys cleanly across 128 items.",
                fontsize=10.5,
            )
        blank_verso_page = doc[1]
        scanned_page = doc[2]
        # Embed a small raster scan image so doc[2] simulates a real scanned PDF page (0 text spans, 1 image)
        pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 64, 64), False)
        pix.clear_with(255)
        scanned_page.insert_image(pymupdf.Rect(0, 0, 612, 792), pixmap=pix)

        self.assertEqual(structured_pages.classify_pdf_page(prose_page, "Chapter 1"), "prose")
        # Completely blank verso page under "Table of Contents" must NOT trigger scanned TOC LLM prompt
        self.assertEqual(structured_pages.classify_pdf_page(blank_verso_page, "Table of Contents"), "prose")
        self.assertEqual(structured_pages.classify_pdf_page(blank_verso_page, "Index"), "prose")
        # Real scanned pages (no text layer, has scan image) use outline hint to pick structured LLM fallback
        self.assertEqual(structured_pages.classify_pdf_page(scanned_page, "Table of Contents"), "toc")
        self.assertEqual(structured_pages.classify_pdf_page(scanned_page, "Index"), "index")
        pdf_bytes = doc.tobytes()
        doc.close()

        # End-to-end check: blank verso page under "Table of Contents" makes 0 LLM calls
        with tempfile.TemporaryDirectory() as tmpdir:
            books_dir = pathlib.Path(tmpdir) / "books"
            with patch.object(storage, "CACHE_BOOKS_DIR", books_dir):
                book, _ = reader_parser.parse_book_bytes(pdf_bytes, "blank_verso.pdf")
                book.chapters[1].group_title = "Table of Contents"
                with patch.object(reader_parser, "llm_parse_page_async", new_callable=AsyncMock) as mock_prose, patch.object(
                    reader_parser, "llm_parse_structured_page_async", new_callable=AsyncMock
                ) as mock_struct:
                    ch_blank = asyncio.run(reader_parser.parse_pdf_page_async(book, 1))
                    mock_prose.assert_not_called()
                    mock_struct.assert_not_called()
                self.assertTrue(ch_blank.is_parsed)
                self.assertEqual(ch_blank.sentences, [])
                storage.delete_cached_book(book.book_id)

    def test_tracked_toc_heading_strict_roman_and_index_alignment(self) -> None:
        # Strict Roman validation rejects non-numerals like "IL" and empty strings
        self.assertIsNone(structured_pages._parse_page_token(""))
        self.assertIsNone(structured_pages._parse_page_token("IL"))
        self.assertIsNone(structured_pages._parse_page_token("MIX"))
        self.assertEqual(structured_pages._parse_page_token("xix"), 19)
        self.assertEqual(structured_pages._parse_page_token("xliv"), 44)

        doc = pymupdf.open()
        for i in range(40):
            p = doc.new_page(width=612, height=792)
            if i >= 5:
                p.insert_text((72, 100), f"Body page {i}")
        toc_page = doc[1]
        # Simulate wide letter-spaced display heading "CON T E N T S IN DE TA IL"
        x = 72.0
        for chunk in ("CON", "T", "E", "N", "T", "S", "  ", "IN", "  ", "DE", "TA", "IL"):
            if chunk.strip():
                toc_page.insert_text((x, 78), chunk, fontsize=18, fontname="hebo")
                x += len(chunk) * 11.5 + 3.5
            else:
                x += 10.0
        toc_page.insert_text((72, 124), "Appendix E: Troubleshooting Deployments", fontsize=11, fontname="hebo")
        toc_page.insert_text((510, 124), "30", fontsize=11, fontname="hebo")
        toc_page.insert_text((72, 146), "Index", fontsize=10.5, fontname="helv")
        toc_page.insert_text((510, 146), "35", fontsize=10.5, fontname="helv")
        toc_page.insert_text((72, 168), "INTRODUCTION", fontsize=11, fontname="hebo")
        toc_page.insert_text((510, 168), "10", fontsize=11, fontname="hebo")
        toc_page.insert_text((72, 188), "Who Is This Book For?", fontsize=10, fontname="helv")
        toc_page.insert_text((510, 188), "11", fontsize=10, fontname="helv")

        heading, items = structured_pages.extract_toc_from_pdf_page(doc, toc_page, "tracked-test")
        doc.close()
        self.assertEqual(heading, "Contents in Detail")
        titles = [it.title for it in items]
        self.assertFalse(any("DE TA" in t or t.endswith("IL") for t in titles))
        idx_item = next(it for it in items if it.title == "Index")
        self.assertEqual(idx_item.level, 0)
        self.assertTrue(idx_item.is_heading)
        sub_item = next(it for it in items if it.title == "Who Is This Book For?")
        self.assertEqual(sub_item.level, 1)
        self.assertFalse(sub_item.is_heading)

        resolver = structured_pages.PageResolver(num_pages=100, arabic_offset=9)
        t_head, t_items = structured_pages.parse_toc_llm_output(
            "H|Contents\n0|Chapter 1: Intro|1\n1|Setup|3\n", resolver
        )
        self.assertEqual(t_head, "Contents")

        # Unmapped PDF tab / dot-leader glyphs (PUA / \ufffd) in Packt TOC rows must be stripped cleanly
        row_tab = structured_pages._VisualRow(
            x0=72, y0=120, x1=540, y1=132,
            text="Preface \ue001 xxiii",
            size=10.5, is_bold=True, is_italic=False,
            spans=[(72, 130, "Preface \ue001", 10.5, True, False), (510, 540, "xxiii", 10.5, True, False)],
        )
        self.assertEqual(structured_pages._split_toc_row_parts(row_tab), ("Preface", "xxiii"))
        row_dots = structured_pages._VisualRow(
            x0=72, y0=140, x1=540, y1=152,
            text="Building intelligent machines \ue001" + ("\ufffd" * 25) + " 1",
            size=10.0, is_bold=False, is_italic=False,
            spans=[
                (72, 260, "Building intelligent machines \ue001" + ("\ufffd" * 25), 10.0, False, False),
                (530, 540, "1", 10.0, False, False),
            ],
        )
        self.assertEqual(structured_pages._split_toc_row_parts(row_dots), ("Building intelligent machines", "1"))

        # Banded 2-column TOC (Silberschatz OS style) must classify as "toc" (NOT "index") and preserve chapter order
        doc_2c = pymupdf.open()
        for i in range(60):
            pg = doc_2c.new_page(width=612, height=792)
            if i >= 10:
                pg.insert_text((72, 100), f"Body {i}")
                pg.insert_text((300, 760), str(i - 9), fontsize=9, fontname="helv")
        p_toc2 = doc_2c[2]
        # Asymmetric left margin like Silberschatz odd page + wide Chapter 2 banner crossing the true gutter
        p_toc2.insert_text((110, 90), "Contents", fontsize=18, fontname="heit")
        p_toc2.insert_text((110, 130), "PART ONE  OVERVIEW", fontsize=12, fontname="hebo")
        p_toc2.insert_text((110, 152), "Chapter 1  Introduction", fontsize=11, fontname="hebo")
        ch1_left = [
            (110, 170, "1.1", "What Operating Systems Do  4"),
            (110, 184, "1.2", "Computer-System Organization  7"),
            (110, 198, "1.3", "Computer-System Architecture  15"),
            (110, 212, "1.4", "Operating-System Operations  21"),
        ]
        ch1_right = [
            (315, 170, "1.8", "Distributed Systems  35"),
            (315, 184, "1.9", "Kernel Data Structures  36"),
            (315, 198, "1.10", "Computing Environments  40"),
            (315, 212, "1.11", "Free and Open-Source"),
        ]
        for x, y, num, rest in ch1_left + ch1_right:
            p_toc2.insert_text((x, y), num, fontsize=9, fontname="helv")
            p_toc2.insert_text((x + 24, y), rest, fontsize=9, fontname="helv")
        p_toc2.insert_text((339, 224), "Operating Systems  46", fontsize=9, fontname="helv")
        p_toc2.insert_text((110, 255), "Chapter 2  Operating-System Structures", fontsize=11, fontname="hebo")
        ch2_left = [
            (110, 273, "2.1", "Operating-System Services  55"),
            (110, 287, "2.2", "System Calls  62"),
        ]
        ch2_right = [
            (315, 273, "2.7", "Operating-System Design  79"),
            (315, 287, "2.8", "Operating-System Structure  81"),
        ]
        for x, y, num, rest in ch2_left + ch2_right:
            p_toc2.insert_text((x, y), num, fontsize=9, fontname="helv")
            p_toc2.insert_text((x + 24, y), rest, fontsize=9, fontname="helv")

        self.assertEqual(structured_pages.classify_pdf_page(p_toc2, "Contents"), "toc")
        h2c, items2c = structured_pages.extract_toc_from_pdf_page(doc_2c, p_toc2, "toc-2col")
        doc_2c.close()
        self.assertEqual(h2c, "Contents")
        titles2c = [it.title for it in items2c]
        self.assertIn("Chapter 1 Introduction", titles2c)
        self.assertIn("1.8 Distributed Systems", titles2c)
        self.assertIn("1.11 Free and Open-Source Operating Systems", titles2c)
        self.assertIn("Chapter 2 Operating-System Structures", titles2c)
        self.assertIn("2.7 Operating-System Design", titles2c)
        # Band-wise chapter order: 1.8 appears AFTER 1.4 and BEFORE Chapter 2!
        self.assertLess(titles2c.index("1.4 Operating-System Operations"), titles2c.index("1.8 Distributed Systems"))
        self.assertLess(titles2c.index("1.8 Distributed Systems"), titles2c.index("Chapter 2 Operating-System Structures"))
        self.assertLess(titles2c.index("2.2 System Calls"), titles2c.index("2.7 Operating-System Design"))
        # "Chapter 21 Windows 10" must NOT parse "10" as a page number
        row_win10 = structured_pages._VisualRow(
            x0=110, y0=300, x1=260, y1=312,
            text="Chapter 21 Windows 10",
            size=11.0, is_bold=True, is_italic=False,
            spans=[(110, 260, "Chapter 21 Windows 10", 11.0, True, False)],
        )
        self.assertEqual(structured_pages._split_toc_row_parts(row_win10), ("Chapter 21 Windows 10", ""))
        self.assertEqual(len(t_items), 2)
        self.assertEqual(t_items[0].pdf_page_idx, 10)
        self.assertEqual(t_items[1].level, 1)
        self.assertEqual(t_items[1].pdf_page_idx, 12)

        i_head, i_entries = structured_pages.parse_index_llm_output(
            "H|Index\nH|A\n0|API keys|4, 12–14\n1|rotation|13\n", resolver
        )
        self.assertEqual(i_head, "Index")
        self.assertEqual(i_entries[0].kind, "header")
        self.assertEqual(i_entries[1].refs, [("14", 13), ("22–24", 21)])
        self.assertEqual(i_entries[2].level, 1)
        self.assertEqual(i_entries[2].refs, [("23", 22)])

    def test_sidebar_toc_cleans_messy_outlines_and_unwraps_single_root(self) -> None:
        # 1. Messy outline: duplicate subtitle on p.2, promo banner, 1-child accordion, split bare chapter numbers, backward jump
        doc = pymupdf.open()
        for i in range(25):
            p = doc.new_page()
            p.insert_text((72, 72), f"Body page {i + 1}")
        doc.set_toc([
            [1, "Building AI Agents", 2],
            [1, "Design LLM-powered workflows subtitle", 2],
            [1, "Download code files", 4],
            [2, "Only child on same page", 4],
            [1, "Stay Sharp - Join 44,000+ Subscribers of CloudPro", 5],
            [1, "1", 7],
            [1, "Understanding AI Agents", 7],
            [1, "Broken backward bookmark", 2],
            [1, "2", 14],
            [1, "LLM Fundamentals", 14],
            [2, "Tokens", 15],
            [2, "Temperature", 18],
            [1, "Index", 24],
        ])
        pdf_bytes = doc.tobytes()
        doc.close()

        book = reader_parser.open_pdf_lazy(pdf_bytes, "packt_messy.pdf")
        self.assertEqual(
            book.toc,
            [
                (1, "Building AI Agents", 1),
                (1, "Download code files", 3),
                (1, "1. Understanding AI Agents", 6),
                (1, "2. LLM Fundamentals", 13),
                (2, "Tokens", 14),
                (2, "Temperature", 17),
                (1, "Index", 23),
            ],
        )
        # Chapter group_title dividers stay synced with the merged clean chapter title (never bare "1")
        self.assertEqual(book.chapters[6].group_title, "1. Understanding AI Agents")
        self.assertEqual(book.chapters[13].group_title, "2. LLM Fundamentals")

        # 2. Single-root wrapper outline (entire book nested under one Book Title node)
        doc2 = pymupdf.open()
        for i in range(15):
            p = doc2.new_page()
            p.insert_text((72, 72), f"Page {i + 1}")
        doc2.set_toc([
            [1, "My Book Title", 1],
            [2, "Chapter 1: Intro", 2],
            [3, "Setup", 3],
            [3, "First Run", 5],
            [2, "Chapter 2: Advanced", 8],
            [2, "Chapter 3: Wrap-up", 13],
        ])
        pdf_bytes2 = doc2.tobytes()
        doc2.close()

        book2 = reader_parser.open_pdf_lazy(pdf_bytes2, "single_root.pdf")
        self.assertEqual(
            book2.toc,
            [
                (1, "Chapter 1: Intro", 1),
                (2, "Setup", 2),
                (2, "First Run", 4),
                (1, "Chapter 2: Advanced", 7),
                (1, "Chapter 3: Wrap-up", 12),
            ],
        )

    def test_sidebar_toc_extracted_from_printed_toc_when_outline_missing(self) -> None:
        doc = pymupdf.open()
        for i in range(22):
            p = doc.new_page(width=612, height=792)
            if i >= 4:
                p.insert_text((72, 100), f"Body prose for page {i - 3}.")
        doc.set_page_labels([
            {"startpage": 0, "style": "r", "firstpagenum": 1},
            {"startpage": 4, "style": "D", "firstpagenum": 1},
        ])
        toc_page = doc[1]
        toc_page.insert_text((72, 72), "Table of Contents", fontsize=16, fontname="hebo")
        toc_page.insert_text((72, 118), "Chapter 1: Foundations", fontsize=12, fontname="hebo")
        toc_page.insert_text((510, 118), "1", fontsize=12, fontname="hebo")
        toc_page.insert_text((72, 138), "Installing Tools . . . . . .", fontsize=10, fontname="helv")
        toc_page.insert_text((510, 138), "2", fontsize=10, fontname="helv")
        toc_page.insert_text((72, 156), "First Pipeline . . . . . .", fontsize=10, fontname="helv")
        toc_page.insert_text((510, 156), "5", fontsize=10, fontname="helv")
        toc_page.insert_text((72, 184), "Chapter 2: Production", fontsize=12, fontname="hebo")
        toc_page.insert_text((510, 184), "9", fontsize=12, fontname="hebo")
        toc_page.insert_text((72, 204), "Monitoring . . . . . .", fontsize=10, fontname="helv")
        toc_page.insert_text((510, 204), "11", fontsize=10, fontname="helv")
        toc_page.insert_text((72, 222), "Deployment . . . . . .", fontsize=10, fontname="helv")
        toc_page.insert_text((510, 222), "14", fontsize=10, fontname="helv")
        toc_page.insert_text((72, 250), "Index", fontsize=12, fontname="hebo")
        toc_page.insert_text((510, 250), "17", fontsize=12, fontname="hebo")
        # Deliberately set NO embedded PDF outline!
        pdf_bytes = doc.tobytes()
        doc.close()

        book = reader_parser.open_pdf_lazy(pdf_bytes, "no_outline_with_printed_toc.pdf")
        self.assertEqual(
            book.toc,
            [
                (1, "Table of Contents", 1),
                (1, "Chapter 1: Foundations", 4),
                (2, "Installing Tools", 5),
                (2, "First Pipeline", 8),
                (1, "Chapter 2: Production", 12),
                (2, "Monitoring", 14),
                (2, "Deployment", 17),
                (1, "Index", 20),
            ],
        )
        # Real chapter names replace generic "Section 1 (pp. 1-10)" buckets!
        self.assertEqual(book.chapters[4].group_title, "Chapter 1: Foundations")
        self.assertEqual(book.chapters[12].group_title, "Chapter 2: Production")
        self.assertEqual(book.chapters[20].group_title, "Index")

    def test_pdf_toc_caps_depth_and_dedupes_same_page_children(self) -> None:
        doc = pymupdf.open()
        for i in range(10):
            page = doc.new_page()
            page.insert_text((72, 72), f"Page {i + 1}")
        doc.set_toc([
            [1, "Chapter 1", 1],
            [2, "Intro", 1],
            [2, "Same Page Subheading", 1],
            [3, "Tiny Exercise 1-1", 2],
            [2, "Next Section", 4],
            [1, "Chapter 2", 7],
        ])
        pdf_bytes = doc.tobytes()
        doc.close()

        book = reader_parser.open_pdf_lazy(pdf_bytes, "nested.pdf")
        self.assertEqual(
            book.toc,
            [
                (1, "Chapter 1", 0),
                (2, "Intro", 0),
                (2, "Next Section", 3),
                (1, "Chapter 2", 6),
            ],
        )

    def test_strip_thinking_handles_closed_orphan_and_truncated_blocks(self) -> None:
        self.assertEqual(
            llm.strip_thinking("<think>Thinking Process:\n1. Step</think>\n\n**Output** is the reply."),
            "**Output** is the reply.",
        )
        self.assertEqual(
            llm.strip_thinking("Thinking Process:\n1. Analyze\n</think>\nFinal definition."),
            "Final definition.",
        )
        self.assertEqual(
            llm.strip_thinking("<|channel>thought\nScratchpad<channel|>\nDirect answer."),
            "Direct answer.",
        )
        self.assertEqual(
            llm.strip_thinking("Plain answer without tags."),
            "Plain answer without tags.",
        )

    def test_pdf_cover_resume_position_and_annotations_export(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            books_dir = pathlib.Path(tmpdir) / "books"
            doc = pymupdf.open()
            for i in range(3):
                page = doc.new_page()
                page.insert_text((72, 72), f"Chapter 1 Page {i + 1}")
            pdf_bytes = doc.tobytes()
            doc.close()

            with patch.object(storage, "CACHE_BOOKS_DIR", books_dir):
                book, from_cache = reader_parser.parse_book_bytes(pdf_bytes, "guide.pdf")
                self.assertFalse(from_cache)
                self.assertTrue(storage.book_cover_path(book.book_id).exists())
                listed = storage.list_cached_books()
                self.assertTrue(listed[0].get("local_cover"))

                storage.save_reading_position(book.book_id, 2, 4)
                self.assertEqual(storage.load_reading_position(book.book_id), (2, 4))
                storage.save_cached_book(book)
                self.assertEqual(storage.load_reading_position(book.book_id), (2, 4))

                notes = {
                    "bookmarks": [{"chapter_idx": 1, "label": "Chapter 1 · Page 2", "note": "Good summary diagram"}],
                    "highlights": [
                        {
                            "id": "h1",
                            "chapter_idx": 2,
                            "start_wid": 0,
                            "end_wid": 3,
                            "label": "Chapter 1 · Page 3",
                            "text": "Important takeaway line.",
                            "color": "amber",
                            "note": "Revisit this formula before chapter 4.",
                        }
                    ],
                }
                storage.apply_annotation_deltas(
                    book.book_id,
                    upsert_bookmarks={1: notes["bookmarks"][0]},
                    upsert_highlights={"h1": notes["highlights"][0]},
                )
                loaded = storage.load_annotations(book.book_id)
                self.assertEqual(len(loaded["bookmarks"]), 1)
                self.assertEqual(len(loaded["highlights"]), 1)
                self.assertEqual(loaded["highlights"][0]["note"], "Revisit this formula before chapter 4.")
                md = exporter.export_annotations_markdown("Guide", loaded)
                self.assertIn("# Guide", md)
                self.assertIn("- Chapter 1 · Page 2 — Good summary diagram", md)
                self.assertIn("> Important takeaway line.", md)
                self.assertIn("Revisit this formula before chapter 4.", md)

    def test_export_book_markdown_and_epub_roundtrip(self) -> None:
        pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 40, 40), False)
        pix.clear_with(180)
        png_bytes = pix.tobytes("png")
        media = MediaItem(media_id="exp-fig1", mime_type="image/png", data=png_bytes)

        md_p1 = (
            "## Overview\n\n"
            "This paragraph has **bold**, *italic*, and `inline_code` plus $x^2 + 1$.\n\n"
            "`demo.py`\n\n"
            "```python\ndef greet(name):\n    return f'Hi {name}'\n```\n\n"
            "> **Note:** Keep exports clean.\n\n"
            "- First bullet\n"
            "- Second bullet\n\n"
            "| Key | Value |\n"
            "| --- | --- |\n"
            "| mode | fast |\n\n"
            "[[FIGURE]]\n\n"
            "*Figure 1. Export diagram.*"
        )
        ch0 = reader_parser._build_chapter_from_markdown(0, "Page 1", md_p1, [("image", "exp-fig1")])
        ch0.group_title = "Chapter 1: Intro"
        ch1 = reader_parser._build_chapter_from_markdown(1, "Page 2", "Second page continuation.", [])
        ch1.group_title = "Chapter 1: Intro"
        ch2 = Chapter(chapter_id=2, title="Page 3", is_parsed=False, group_title="Chapter 2: Unparsed")

        book = Book(
            book_id="export123456",
            title="Exportable Guide",
            source_format="pdf",
            chapters=[ch0, ch1, ch2],
            media={"exp-fig1": media},
        )

        md_out = exporter.export_book_markdown(book)
        self.assertIn("# Exportable Guide", md_out)
        self.assertIn("## Chapter 1: Intro", md_out)
        self.assertIn("**bold**", md_out)
        self.assertIn("*italic*", md_out)
        self.assertIn("`inline_code`", md_out)
        self.assertIn("`demo.py`", md_out)
        self.assertIn("```python\ndef greet(name):\n    return f'Hi {name}'\n```", md_out)
        self.assertIn("> **Note:** Keep exports clean.", md_out)
        self.assertIn("- First bullet", md_out)
        self.assertIn("| Key | Value |", md_out)
        self.assertIn("*Figure 1. Export diagram.*", md_out)
        self.assertIn("Second page continuation.", md_out)
        self.assertNotIn("Chapter 2: Unparsed", md_out)
        self.assertNotIn('class="w"', md_out)

        epub_bytes = exporter.export_book_epub(book)
        self.assertTrue(epub_bytes.startswith(b"PK\x03\x04"))
        with tempfile.TemporaryDirectory() as tmpdir:
            with patch.object(storage, "CACHE_BOOKS_DIR", pathlib.Path(tmpdir) / "books"):
                reparsed, _from_cache = reader_parser.parse_book_bytes(epub_bytes, "exported.epub")
        self.assertEqual(reparsed.title, "Exportable Guide")
        self.assertEqual(len(reparsed.chapters), 1)
        self.assertEqual(reparsed.chapters[0].title, "Chapter 1: Intro")
        self.assertTrue(any("Second page continuation." in s.text for s in reparsed.chapters[0].sentences))
        self.assertEqual(len(reparsed.media), 1)

    def test_summarize_chapter_async(self) -> None:
        with patch.object(llm, "post_chat_completion_async", new_callable=AsyncMock) as mock_chat:
            ans_html, raw_md, hist = asyncio.run(llm.summarize_chapter_async("Empty Chapter", "   "))
            mock_chat.assert_not_called()
            self.assertEqual(raw_md, "")
            self.assertEqual(hist, [])
            self.assertIn("No parsed text", ans_html)

        canned = (
            "Summary:\n"
            "- **Agents** use `tool_call` and $x_1 + x_2$.\n"
            "- **Memory** persists across turns.\n\n"
            "| Claim | Source |\n"
            "|-------|--------|\n"
            "| Stateless | Fig 2.2 |\n"
        )
        with patch.object(llm, "post_chat_completion_async", new_callable=AsyncMock, return_value=canned) as mock_chat:
            ans_html, raw_md, hist = asyncio.run(
                llm.summarize_chapter_async("Chapter 1: Agents", "Agents plan actions and maintain state.")
            )
            mock_chat.assert_awaited_once()
            self.assertEqual(raw_md, canned)
            self.assertIn("<ul>", ans_html)
            self.assertIn("<li>", ans_html)
            self.assertIn("<strong>Agents</strong>", ans_html)
            self.assertIn("$x_1 + x_2$", ans_html)
            self.assertIn("<table>", ans_html)
            self.assertIn("<td>Stateless</td>", ans_html)
            self.assertEqual([m["role"] for m in hist], ["system", "user", "assistant"])
            self.assertIn("Chapter 1: Agents", hist[1]["content"])

    def test_library_filter_sort_and_ui_helpers(self) -> None:
        books = [
            {"book_id": "a", "title": "Zebra Guide", "source_format": "pdf", "total_chapters": 100, "parsed_chapters": 50, "last_chapter_idx": 49, "updated_at": 100.0},
            {"book_id": "b", "title": "Alpha Manual", "source_format": "epub", "total_chapters": 10, "parsed_chapters": 10, "hc_status_id": 3, "updated_at": 50.0},
            {"book_id": "c", "title": "Beta Primer", "authors": "Ada Lovelace", "source_format": "pdf", "total_chapters": 20, "parsed_chapters": 0, "last_chapter_idx": 0, "updated_at": 200.0},
        ]
        self.assertEqual(compute_book_display(books[0])[5], "reading")
        self.assertEqual(compute_book_display(books[1])[5], "finished")
        self.assertEqual(compute_book_display(books[2])[5], "unread")

        by_title = [m["book_id"] for m, _ in filter_and_sort_books(books, sort_by="title")]
        self.assertEqual(by_title, ["b", "c", "a"])
        by_progress = [m["book_id"] for m, _ in filter_and_sort_books(books, sort_by="progress")]
        self.assertEqual(by_progress, ["b", "a", "c"])
        only_reading = [m["book_id"] for m, _ in filter_and_sort_books(books, status_filter="reading")]
        self.assertEqual(only_reading, ["a"])
        by_author = [m["book_id"] for m, _ in filter_and_sort_books(books, query="lovelace")]
        self.assertEqual(by_author, ["c"])

        self.assertIn("<mark>Python</mark>", highlight_snippet("Learning Python today!", "python"))
        self.assertEqual(config.safe_filename_slug("Café: Python 3!", ascii_only=True), "Caf_Python_3")
        self.assertEqual(config.safe_filename_slug("!!!", fallback="book"), "book")

        prev_level = logging.getLogger().level
        try:
            self.assertEqual(config.configure_logging("WARNING"), logging.WARNING)
            self.assertEqual(logging.getLogger("httpx").level, logging.WARNING)
            self.assertEqual(config.configure_logging("DEBUG"), logging.DEBUG)
            self.assertEqual(logging.getLogger("httpx").level, logging.WARNING)
        finally:
            logging.getLogger().setLevel(prev_level)

    def test_content_margin_auto_crop(self) -> None:
        doc = pymupdf.open()
        # Page 0: normal digital page with generous 80pt margins + full-page background fill
        p0 = doc.new_page(width=612, height=792)
        p0.draw_rect(pymupdf.Rect(0, 0, 612, 792), fill=(0.98, 0.98, 0.98), color=None)
        for i in range(6):
            p0.insert_text((84, 120 + i * 24), f"Body paragraph line {i + 1} with normal book margins.", fontsize=11)
        spans0 = structured_pages.collect_page_spans(p0)
        drawings0 = [d["rect"] for d in p0.get_drawings() if d.get("rect") is not None]
        clip0 = pdf_layout.compute_content_clip_rect(p0, spans0, extra_rects=drawings0)
        self.assertLess(clip0.get_area(), p0.rect.get_area() * 0.55)
        self.assertLessEqual(clip0.x0, 84)
        self.assertLessEqual(clip0.y0, 120)

        # Page 1: scanned page (0 text spans) -> must NOT crop
        p1 = doc.new_page(width=612, height=792)
        clip1 = pdf_layout.compute_content_clip_rect(p1, [])
        self.assertEqual(clip1, p1.rect)
        doc.close()

    def test_smart_hybrid_eligibility_and_parsing(self) -> None:
        doc = pymupdf.open()

        # Page 0: Clean digital prose + heading + hyphenated wrap + bullet list + indented Python code + running footer
        p0 = doc.new_page(width=612, height=792)
        p0.insert_text((72, 95), "Writing Clean Functions", fontsize=15, fontname="hebo")
        p0.insert_text(
            (72, 128),
            "Functions let you organize reusable logic cleanly across a well-",
            fontsize=10.5,
            fontname="helv",
        )
        p0.insert_text(
            (72, 143),
            "known modular architec-",
            fontsize=10.5,
            fontname="helv",
        )
        p0.insert_text(
            (72, 158),
            "ture for every module in your Python project.",
            fontsize=10.5,
            fontname="helv",
        )
        p0.insert_text((72, 186), "Always choose", fontsize=10.5, fontname="helv")
        p0.insert_text((146, 186), "clear names", fontsize=10.5, fontname="hebo")
        p0.insert_text((208, 186), "for parameters and return values.", fontsize=10.5, fontname="helv")
        p0.insert_text((78, 214), "- Keep each function focused on", fontsize=10.5, fontname="helv")
        p0.insert_text((88, 229), "one clear responsibility.", fontsize=10.5, fontname="helv")
        p0.insert_text((84, 260), "def greet(name):", fontsize=9.5, fontname="cour")
        p0.insert_text((107, 275), 'return f"Hello, {name}!"', fontsize=9.5, fontname="cour")
        p0.insert_text((295, 760), "42", fontsize=9.5, fontname="helv")

        # Page 1: Shaded callout box containing prose (e.g. TRY IT YOURSELF) -> must fall back to Vision
        p1 = doc.new_page(width=612, height=792)
        p1.insert_text(
            (72, 100),
            "This opening paragraph sits above a shaded exercise box on the page.",
            fontsize=10.5,
            fontname="helv",
        )
        p1.draw_rect(pymupdf.Rect(68, 140, 540, 260), fill=(0.91, 0.91, 0.91), color=(0.5, 0.5, 0.5))
        p1.insert_text((82, 168), "TRY IT YOURSELF", fontsize=11, fontname="hebo")
        p1.insert_text(
            (82, 192),
            "Write a short function called display_message that prints what you are learning.",
            fontsize=10.5,
            fontname="helv",
        )

        # Page 2: Math/Symbol font -> must fall back to Vision
        p2 = doc.new_page(width=612, height=792)
        p2.insert_text(
            (72, 110),
            "The gradient descent update minimizes the objective across every batch of samples.",
            fontsize=10.5,
            fontname="helv",
        )
        p2.insert_text((72, 140), "S w_i x_i", fontsize=11, fontname="symb")
        self.assertTrue(pdf_layout._MATH_CHAR_RE.search("For x ≤ 1 we compute ∑ x_i"))

        # Page 3: 2-column body text -> must fall back to Vision
        p3 = doc.new_page(width=612, height=792)
        for row in range(6):
            y = 120 + row * 20
            p3.insert_text((60, y), f"Left column sentence number {row + 1} with enough text.", fontsize=10, fontname="helv")
            p3.insert_text((330, y), f"Right column sentence number {row + 1} with enough text.", fontsize=10, fontname="helv")

        # Page 4: Embedded raster image -> _prepare_pdf_page must route to Vision ("prose")
        p4 = doc.new_page(width=612, height=792)
        p4.insert_text(
            (72, 100),
            "Figure 1 shows the architecture overview for the request pipeline.",
            fontsize=10.5,
            fontname="helv",
        )
        pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 120, 80), False)
        pix.clear_with(180)
        p4.insert_image(pymupdf.Rect(72, 140, 272, 260), pixmap=pix)

        # Page 5: Left vertical accent-bar callout (Packt/O'Reilly style) -> must fall back to Vision
        p5 = doc.new_page(width=612, height=792)
        p5.insert_text(
            (72, 100),
            "Introductory prose explaining network telemetry before an important tip.",
            fontsize=10.5,
            fontname="helv",
        )
        p5.draw_rect(pymupdf.Rect(72, 140, 76, 200), fill=(0.9, 0.5, 0.1), color=None)
        p5.insert_text(
            (88, 160),
            "Always validate read-only BGP state before making any automated configuration changes.",
            fontsize=10.5,
            fontname="helv",
        )

        # Page 6: Full-page bare terminal output (no language tag, === dividers, underscores)
        p6 = doc.new_page(width=612, height=792)
        p6.insert_text((72, 100), "labs/lab1-ollama/simple_ollama_test.py", fontsize=9.5, fontname="cour")
        p6.insert_text((72, 114), "========================================", fontsize=9.5, fontname="cour")
        p6.insert_text((72, 128), "Summary", fontsize=9.5, fontname="cour")
        p6.insert_text((72, 142), "========================================", fontsize=9.5, fontname="cour")
        p6.insert_text((72, 156), "Next: python3 labs/lab1-ollama/simple_ollama_test.py", fontsize=9.5, fontname="cour")

        def _direct_md(pg: pymupdf.Page) -> str | None:
            prof = pdf_profile.BookProfile(book_id="test_direct", page_count=1)
            td = pdf_profile.get_clean_text_dict(pg)
            regs = pdf_layout._extract_page_regions(pg, 0, prof, pg.get_drawings(), td, [], [], [], [])
            return pdf_layout.assemble_regions_markdown(regs) if regs is not None else None

        hybrid0 = _direct_md(doc[0])
        self.assertIsNotNone(hybrid0)
        assert hybrid0 is not None
        self.assertIn("## Writing Clean Functions", hybrid0)
        self.assertIn("well-known modular architecture", hybrid0)
        self.assertIn("**clear names**", hybrid0)
        self.assertIn("- Keep each function focused on one clear responsibility.", hybrid0)
        self.assertIn("```python\ndef greet(name):\n    return f\"Hello, {name}!\"\n```", hybrid0)
        self.assertNotIn("\n42", hybrid0)

        self.assertIsNone(_direct_md(doc[1]))
        self.assertIsNone(_direct_md(doc[2]))
        self.assertIsNone(_direct_md(doc[3]))
        self.assertIsNone(_direct_md(doc[5]))

        hybrid6 = _direct_md(doc[6])
        self.assertIsNotNone(hybrid6)
        assert hybrid6 is not None
        ch6_rendered = reader_parser._build_chapter_from_markdown(6, "Page 7", hybrid6, [])
        self.assertIn("<pre>", ch6_rendered.rendered_html)
        self.assertNotIn("<h1>Summary</h1>", ch6_rendered.rendered_html)
        self.assertNotIn("<em>ollama</em>", ch6_rendered.rendered_html)
        # Underscores in prose filenames stay literal (code-friendly), and explicit ```markdown outer fences still unwrap
        ch_prose_us = reader_parser._build_chapter_from_markdown(
            7, "Page 8", "```markdown\nRun simple_ollama_test.py now.\n```", []
        )
        self.assertIn("simple_ollama_test.py", ch_prose_us.rendered_html)
        self.assertNotIn("<em>ollama</em>", ch_prose_us.rendered_html)

        # Wide-tracked display heading (PDF Tc character spacing) must not split into "P R E F A C E ..."
        doc_tc = pymupdf.open()
        ptc = doc_tc.new_page(width=612, height=792)
        ptc.insert_text((72, 100), "PREFACE TO THE THIRD EDITION", fontsize=14, fontname="hebo")
        xref_tc = ptc.get_contents()[0]
        doc_tc.update_stream(xref_tc, doc_tc.xref_stream(xref_tc).replace(b"BT\n", b"BT\n2.5 Tc\n", 1))
        ptc.insert_text(
            (72, 140),
            "Students who are assigned more advanced textbooks use this book as a companion text.",
            fontsize=10.5,
            fontname="helv",
        )
        hybrid_tc = _direct_md(doc_tc[0])
        doc_tc.close()
        self.assertIsNotNone(hybrid_tc)
        assert hybrid_tc is not None
        self.assertIn("## PREFACE TO THE THIRD EDITION", hybrid_tc)
        self.assertIn("companion text.", hybrid_tc)

        # Block-indented paragraph with bold lead-in + NBSP/tab & wrapped italic URL
        doc_ind = pymupdf.open()
        pind = doc_ind.new_page(width=612, height=792)
        pind.insert_text((72, 100), "Online Resources", fontsize=14, fontname="hebo")
        pind.insert_text((72, 125), "Supplementary resources at ", fontsize=10.5, fontname="helv")
        pind.insert_text((208, 125), "https://", fontsize=10.5, fontname="heit")
        pind.insert_text((72, 140), "ehmatthes.github.io/pcc_3e", fontsize=10.5, fontname="heit")
        pind.insert_text((210, 140), ". Resources include the following:", fontsize=10.5, fontname="helv")
        pind.insert_text((90, 166), "Setup instructions\xa0", fontsize=10.5, fontname="hebo")
        pind.insert_text((195, 166), "The setup instructions online are identical to", fontsize=10.5, fontname="helv")
        pind.insert_text((90, 181), "what is in the book, with active links you can click.", fontsize=10.5, fontname="helv")
        pind.insert_text((90, 196), "Updates\xa0", fontsize=10.5, fontname="hebo")
        pind.insert_text((140, 196), "Python, like all languages, is constantly evolving.", fontsize=10.5, fontname="helv")
        hybrid_ind = _direct_md(doc_ind[0])
        doc_ind.close()
        self.assertIsNotNone(hybrid_ind)
        assert hybrid_ind is not None
        self.assertIn("*https://ehmatthes.github.io/pcc_3e*", hybrid_ind)
        self.assertIn("**Setup instructions** The setup instructions online are identical to what is in the book", hybrid_ind)
        self.assertIn("you can click.\n\n**Updates** Python, like all languages, is constantly evolving.", hybrid_ind)
        self.assertNotIn("**Setup instructions **", hybrid_ind)

        # Compact top margin: first body line inside top 8.5% must NEVER be dropped as a running header
        doc_top = pymupdf.open()
        ptop = doc_top.new_page(width=504, height=666)
        ptop.insert_text((72, 24), "40  PART I: BASICS", fontsize=8.5, fontname="helv")
        ptop.insert_text((82, 50), "Chapter 10", fontsize=10, fontname="hebo")
        ptop.insert_text((138, 50), " shows you how to work with files and handle errors so your", fontsize=10, fontname="helv")
        ptop.insert_text((72, 63), "programs will not crash unexpectedly when reading user input.", fontsize=10, fontname="helv")
        ptop.insert_text((246, 646), "40", fontsize=9, fontname="helv")
        hybrid_top = _direct_md(doc_top[0])
        doc_top.close()
        self.assertIsNotNone(hybrid_top)
        assert hybrid_top is not None
        self.assertIn("**Chapter 10** shows you how to work with files", hybrid_top)
        self.assertNotIn("PART I: BASICS", hybrid_top)
        self.assertNotIn("\n40", hybrid_top)

        # Slightly larger bold lead-in name on a prose line must NOT turn the line into a ### heading
        doc_bio = pymupdf.open()
        pbio = doc_bio.new_page(width=612, height=792)
        pbio.insert_text((72, 100), "Other contributors", fontsize=13, fontname="hebo")
        pbio.insert_text((72, 122), "Benjamin Kaufman", fontsize=10.8, fontname="hebo")
        pbio.insert_text((170, 122), " is a Ph.D. candidate at the University of Wisconsin-Madison in Biomedical Data", fontsize=9.5, fontname="helv")
        pbio.insert_text((72, 135), "Science. His research focuses on machine learning methods for drug discovery.", fontsize=9.5, fontname="helv")
        hybrid_bio = _direct_md(doc_bio[0])
        doc_bio.close()
        self.assertIsNotNone(hybrid_bio)
        assert hybrid_bio is not None
        self.assertIn("## Other contributors", hybrid_bio)
        self.assertIn("**Benjamin Kaufman** is a Ph.D. candidate", hybrid_bio)
        self.assertNotIn("### Benjamin Kaufman", hybrid_bio)

        # Stretched 2x2 pale-blue PNG tint callout (invisible to get_drawings) -> must fall back to Vision
        doc_bg = pymupdf.open()
        pbg1 = doc_bg.new_page(width=612, height=792)
        pbg1.insert_text((72, 100), "Normal paragraph above a subtle pale blue callout box.", fontsize=10.5, fontname="helv")
        tint = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 2, 2), False)
        tint.set_rect(tint.irect, (235, 243, 252))
        pbg1.insert_image(pymupdf.Rect(68, 140, 540, 230), pixmap=tint, overlay=False, keep_proportion=False)
        pbg1.insert_text((80, 165), "OPERATING-SYSTEM DESIGN", fontsize=11, fontname="hebo")
        pbg1.insert_text((80, 185), "This box uses a stretched 2x2 tint image instead of a vector rect.", fontsize=10.5, fontname="helv")
        pbg1.insert_text((80, 200), "Second line inside the tinted box.", fontsize=10.5, fontname="helv")

        # Clean prose on full-page warm cream paper + gray monospace code block -> stays direct-regions!
        pbg2 = doc_bg.new_page(width=612, height=792)
        pbg2.draw_rect(pymupdf.Rect(0, 0, 612, 792), fill=(0.98, 0.96, 0.92), color=None)
        for row_i in range(4):
            pbg2.insert_text((72, 100 + row_i * 15), "Normal prose printed on warm cream paper across the page.", fontsize=10.5, fontname="helv")
        pbg2.draw_rect(pymupdf.Rect(68, 180, 540, 240), fill=(0.90, 0.90, 0.90), color=None)
        pbg2.insert_text((80, 200), "def compute(x):", fontsize=9.5, fontname="cour")
        pbg2.insert_text((96, 215), "return x * 2", fontsize=9.5, fontname="cour")

        self.assertIsNone(_direct_md(doc_bg[0]))
        hybrid_cream = _direct_md(doc_bg[1])
        doc_bg.close()
        self.assertIsNotNone(hybrid_cream)
        assert hybrid_cream is not None
        self.assertIn("```python\ndef compute(x):\n", hybrid_cream)

        # Unextracted vector-outlined left-margin numbers (e.g. Practice Exercises 1.1..1.3) -> must fall back to Vision;
        # tiny 3x3 vector bullet dots alone must stay direct-regions!
        doc_ink = pymupdf.open()
        pink1 = doc_ink.new_page(width=612, height=792)
        for row_i in range(3):
            y_ln = 120 + row_i * 26
            pink1.draw_rect(pymupdf.Rect(76, y_ln - 8, 79, y_ln), fill=(0.1, 0.1, 0.1), color=None)
            pink1.draw_rect(pymupdf.Rect(83, y_ln - 2, 85, y_ln), fill=(0.1, 0.1, 0.1), color=None)
            pink1.draw_rect(pymupdf.Rect(89, y_ln - 8, 92, y_ln), fill=(0.1, 0.1, 0.1), color=None)
            pink1.insert_text((106, y_ln), "What are the three main purposes of an operating system?", fontsize=10, fontname="helv")
        pink2 = doc_ink.new_page(width=612, height=792)
        for row_i in range(3):
            y_ln = 120 + row_i * 26
            pink2.draw_circle((84, y_ln - 3), 2.0, fill=(0.1, 0.5, 0.8), color=None)
            pink2.insert_text((96, y_ln), "Regular bullet item with a tiny drawn vector dot on the left.", fontsize=10, fontname="helv")
        self.assertIsNone(_direct_md(doc_ink[0]))
        self.assertIsNotNone(_direct_md(doc_ink[1]))
        doc_ink.close()

        # Hanging-indent numbered exercises (1.1, 1.2, 1.3): each item starts a new paragraph and hanging
        # lowercase continuation lines must NOT falsely trigger first_line_indent splits!
        doc_ex = pymupdf.open()
        pex = doc_ex.new_page(width=612, height=792)
        pex.insert_text((72, 100), "Practice Exercises", fontsize=14, fontname="hebo")
        pex.insert_text((105, 130), "1.1", fontsize=10, fontname="hebo")
        pex.insert_text((132, 130), "What are the three main purposes of an operating system?", fontsize=10, fontname="helv")
        pex.insert_text((105, 148), "1.2", fontsize=10, fontname="hebo")
        pex.insert_text((132, 148), "We have stressed the need for an operating system to make efficient use", fontsize=10, fontname="helv")
        pex.insert_text((132, 162), "of the computing hardware. Why is such a system not really wasteful?", fontsize=10, fontname="helv")
        pex.insert_text((105, 180), "1.3", fontsize=10, fontname="hebo")
        pex.insert_text((132, 180), "What is the main difficulty in writing a real-time OS?", fontsize=10, fontname="helv")
        hybrid_ex = _direct_md(doc_ex[0])
        doc_ex.close()
        self.assertIsNotNone(hybrid_ex)
        assert hybrid_ex is not None
        self.assertIn("system?\n\n**1.2** We have stressed", hybrid_ex)
        self.assertIn("make efficient use of the computing hardware.", hybrid_ex)
        self.assertIn("wasteful?\n\n**1.3** What is the main difficulty", hybrid_ex)

        # Generous top margin (~11% down) running header above smaller Bibliography text must still be stripped
        doc_bib = pymupdf.open()
        pbib = doc_bib.new_page(width=540, height=720)
        pbib.insert_text((68, 78), "54", fontsize=9.5, fontname="hebo")
        pbib.insert_text((96, 78), "Chapter 1  Introduction", fontsize=9.5, fontname="hebo")
        pbib.insert_text((96, 102), "device for which it is caching, why not make it that large?", fontsize=9.0, fontname="helv")
        for b_i in range(6):
            pbib.insert_text((96, 140 + b_i * 12), f"[Author (202{b_i})] Operating Systems Reference Volume {b_i + 1}.", fontsize=8.0, fontname="helv")
        hybrid_bib = _direct_md(doc_bib[0])
        doc_bib.close()
        self.assertIsNotNone(hybrid_bib)
        assert hybrid_bib is not None
        self.assertNotIn("54 Chapter 1", hybrid_bib)
        self.assertIn("device for which it is caching", hybrid_bib)

        # Mid-sentence wrapped number ("Windows\n95. Windows NT...") must NOT become an ordered list item!
        doc_w95 = pymupdf.open()
        pw95 = doc_w95.new_page(width=612, height=792)
        pw95.insert_text((72, 100), "This version's performance was low compared with that of Windows", fontsize=10, fontname="helv")
        pw95.insert_text((72, 114), "95. Windows NT 4.0 partially corrected the performance problem.", fontsize=10, fontname="helv")
        hybrid_w95 = _direct_md(doc_w95[0])
        doc_w95.close()
        self.assertIsNotNone(hybrid_w95)
        assert hybrid_w95 is not None
        self.assertIn("compared with that of Windows 95. Windows NT 4.0", hybrid_w95)
        self.assertNotIn("\n95. ", hybrid_w95)

        # LaTeX vector-drawn underscores on text baselines (0-height draw_line!) -> fall back to Vision;
        # regular C code with #define / /* comment */ wraps cleanly as ```c (never <h1>define ...</h1>)
        doc_c = pymupdf.open()
        pc1 = doc_c.new_page(width=612, height=792)
        pc1.insert_text((72, 100), "#define NUM THREADS 10", fontsize=9.5, fontname="cour")
        pc1.draw_line((136, 100), (141, 100), color=(0, 0, 0))
        pc1.insert_text((72, 118), "pthread t workers[NUM THREADS];", fontsize=9.5, fontname="cour")
        pc1.draw_line((114, 118), (119, 118), color=(0, 0, 0))
        pc2 = doc_c.new_page(width=612, height=792)
        pc2.insert_text((72, 100), "#define NUM_THREADS 10", fontsize=9.5, fontname="helv")
        pc2.insert_text((72, 115), "/* an array of threads to be joined upon */", fontsize=9.5, fontname="helv")
        pc2.insert_text((72, 130), "pthread_join", fontsize=9.5, fontname="hebo")
        pc2.insert_text((135, 130), "(workers[i], NULL);", fontsize=9.5, fontname="cour")
        pc2.insert_text((72, 160), "In this C example, threads run concurrently across cores.", fontsize=10, fontname="helv")
        self.assertIsNone(_direct_md(doc_c[0]))
        hybrid_c = _direct_md(doc_c[1])
        doc_c.close()
        self.assertIsNotNone(hybrid_c)
        assert hybrid_c is not None
        self.assertIn("```c\n#define NUM_THREADS 10", hybrid_c)
        self.assertIn("pthread_join(workers[i], NULL);\n```", hybrid_c)
        self.assertNotIn("<h1>define", reader_parser._build_chapter_from_markdown(0, "P", hybrid_c, []).rendered_html)

        # Narrow 5-box vertical vector diagram (e.g. OS memory stack ~75x140pt) must be extracted as a vector figure
        # and rendered directly in direct-regions mode with exact reading-order placement (zero Vision call!).
        doc_vec = pymupdf.open()
        pvec = doc_vec.new_page(width=612, height=792)
        pvec.insert_text((72, 100), "Multitasking is a logical extension of multiprogramming across processes.", fontsize=10.5, fontname="helv")
        for idx_box, label in enumerate(("operating system", "process 1", "process 2", "process 3", "process 4")):
            y_top = 180 + idx_box * 28
            fill_col = (0.85, 0.85, 0.85) if idx_box == 0 else (0.78, 0.90, 0.98)
            pvec.draw_rect(pymupdf.Rect(270, y_top, 346, y_top + 28), fill=fill_col, color=(0.2, 0.2, 0.2))
            pvec.insert_text((278, y_top + 18), label, fontsize=8.5, fontname="helv")
        pvec.insert_text((250, 188), "max", fontsize=8, fontname="helv")
        pvec.insert_text((260, 318), "0", fontsize=8, fontname="helv")
        pvec.insert_text((200, 340), "Figure 1.12 Memory layout for a multiprogramming system.", fontsize=9, fontname="helv")
        vec_bytes = doc_vec.tobytes()
        doc_vec.close()
        with tempfile.TemporaryDirectory() as tmpdir_vec:
            with patch.object(storage, "CACHE_BOOKS_DIR", pathlib.Path(tmpdir_vec) / "books"):
                vec_book, _ = reader_parser.parse_book_bytes(vec_bytes, "vec_stack.pdf")
                plan_v = pdf_layout.prepare_pdf_page_plan(vec_book, 0, "Page 1", "", "Original", use_text_layer=True)
                self.assertEqual(plan_v.mode, "direct-regions")
                self.assertEqual(len(plan_v.img_items), 1)
                md_v = pdf_layout.assemble_regions_markdown(plan_v.regions)
                self.assertIn("[[FIGURE_1]]", md_v)
                self.assertLess(md_v.index("Multitasking"), md_v.index("[[FIGURE_1]]"))
                self.assertLess(md_v.index("[[FIGURE_1]]"), md_v.index("Figure 1.12"))
                storage.delete_cached_book(vec_book.book_id)

        # Split vector diagram (left CPU/device + right memory box separated by 45pt labeled arrows) -> 1 unified image
        doc_split = pymupdf.open()
        psplit = doc_split.new_page(width=612, height=792)
        psplit.draw_rect(pymupdf.Rect(140, 100, 230, 190), fill=(0.86, 0.86, 0.86), color=(0.2, 0.2, 0.2))
        psplit.draw_rect(pymupdf.Rect(212, 100, 230, 190), fill=(0.82, 0.82, 0.82), color=(0.2, 0.2, 0.2))
        psplit.draw_line((180, 190), (180, 240), color=(0.2, 0.2, 0.2))
        psplit.draw_rect(pymupdf.Rect(155, 240, 210, 285), fill=(0.80, 0.91, 0.98), color=(0.2, 0.2, 0.2))
        psplit.draw_rect(pymupdf.Rect(280, 100, 355, 240), fill=(0.86, 0.86, 0.86), color=(0.2, 0.2, 0.2))
        psplit.insert_text((236, 125), "instruction", fontsize=7.5, fontname="helv")
        psplit.insert_text((238, 148), "data", fontsize=7.5, fontname="helv")
        psplit.insert_text((160, 305), "Figure 1.7 How a modern computer system works.", fontsize=9, fontname="helv")
        split_bytes = doc_split.tobytes()
        doc_split.close()
        with tempfile.TemporaryDirectory() as tmpdir_sp:
            with patch.object(storage, "CACHE_BOOKS_DIR", pathlib.Path(tmpdir_sp) / "books"):
                sp_book, _ = reader_parser.parse_book_bytes(split_bytes, "vec_split.pdf")
                plan_sp = pdf_layout.prepare_pdf_page_plan(sp_book, 0, "Page 1", "", "Original", use_text_layer=True)
                self.assertEqual(len(plan_sp.img_items), 1)
                storage.delete_cached_book(sp_book.book_id)

        # Composite vector diagram with embedded raster gradient strips (Figure 1.6 pyramid) -> 1 composite vec image
        doc_comp = pymupdf.open()
        pcomp = doc_comp.new_page(width=612, height=792)
        grad = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 64, 32), False)
        grad.clear_with(160)
        for row_idx, (bx0, bx1, lbl) in enumerate((
            (250, 360, "registers"),
            (225, 385, "cache"),
            (200, 410, "main memory"),
            (175, 435, "magnetic tapes"),
        )):
            by0 = 200 + row_idx * 26
            r_bar = pymupdf.Rect(bx0, by0, bx1, by0 + 20)
            pcomp.insert_image(r_bar, pixmap=grad, keep_proportion=False)
            pcomp.draw_rect(r_bar, color=(0.2, 0.3, 0.4))
            pcomp.insert_text((bx0 + 18, by0 + 14), lbl, fontsize=8.5, fontname="helv")
        pcomp.draw_line((150, 200), (150, 300), color=(0.2, 0.2, 0.2))
        pcomp.insert_text((130, 192), "storage capacity", fontsize=8, fontname="helv")
        pcomp.insert_text((220, 324), "Figure 1.6 Storage-device hierarchy.", fontsize=9, fontname="helv")
        comp_bytes = doc_comp.tobytes()
        doc_comp.close()
        with tempfile.TemporaryDirectory() as tmpdir_cp:
            with patch.object(storage, "CACHE_BOOKS_DIR", pathlib.Path(tmpdir_cp) / "books"):
                cp_book, _ = reader_parser.parse_book_bytes(comp_bytes, "vec_comp.pdf")
                plan_cp = pdf_layout.prepare_pdf_page_plan(cp_book, 0, "Page 1", "", "Original", use_text_layer=True)
                self.assertEqual(len(plan_cp.img_items), 1)
                self.assertIn("-vec", plan_cp.img_items[0][1])
                storage.delete_cached_book(cp_book.book_id)

        # Short horizontal linked-list vector diagram (~320x28pt, Figure 1.17) must be extracted as a vector figure
        doc_ll = pymupdf.open()
        pll = doc_ll.new_page(width=612, height=792)
        for node_i in range(4):
            nx = 120 + node_i * 85
            pll.draw_rect(pymupdf.Rect(nx, 100, nx + 50, 126), color=(0.2, 0.2, 0.2))
            pll.draw_line((nx + 34, 100), (nx + 34, 126), color=(0.2, 0.2, 0.2))
            if node_i < 3:
                pll.draw_line((nx + 50, 113), (nx + 85, 113), color=(0.2, 0.2, 0.2))
            pll.insert_text((nx + 6, 95), "data", fontsize=8, fontname="helv")
        pll.insert_text((230, 146), "Figure 1.17 Singly linked list.", fontsize=9, fontname="helv")
        ll_bytes = doc_ll.tobytes()
        doc_ll.close()
        with tempfile.TemporaryDirectory() as tmpdir_ll:
            with patch.object(storage, "CACHE_BOOKS_DIR", pathlib.Path(tmpdir_ll) / "books"):
                ll_book, _ = reader_parser.parse_book_bytes(ll_bytes, "vec_ll.pdf")
                plan_ll = pdf_layout.prepare_pdf_page_plan(ll_book, 0, "Page 1", "", "Original", use_text_layer=True)
                self.assertEqual(len(plan_ll.img_items), 1)
                self.assertIn("-vec", plan_ll.img_items[0][1])
                storage.delete_cached_book(ll_book.book_id)

        # Figure 1.21 style diagram: floating label "hash map" sitting >55pt to the right of vector array
        doc_hm = pymupdf.open()
        phm = doc_hm.new_page(width=612, height=792)
        phm.insert_text((72, 100), "A bitmap is a string of n binary digits used to represent resource status.", fontsize=10, fontname="helv")
        phm.insert_text((255, 145), "hash_function(key)", fontsize=9, fontname="helv")
        phm.draw_line((290, 152), (290, 175), color=(0.2, 0.2, 0.2))
        for cell in range(6):
            phm.draw_rect(pymupdf.Rect(160 + cell * 40, 175, 200 + cell * 40, 198), fill=(0.78, 0.90, 0.98), color=(0.2, 0.2, 0.2))
        phm.insert_text((415, 190), "hash map", fontsize=9, fontname="helv")
        phm.insert_text((240, 232), "Figure 1.21 Hash map.", fontsize=9, fontname="helv")
        hm_bytes = doc_hm.tobytes()
        doc_hm.close()
        with tempfile.TemporaryDirectory() as tmpdir_hm:
            with patch.object(storage, "CACHE_BOOKS_DIR", pathlib.Path(tmpdir_hm) / "books"):
                hm_book, _ = reader_parser.parse_book_bytes(hm_bytes, "vec_hm.pdf")
                plan_hm = pdf_layout.prepare_pdf_page_plan(hm_book, 0, "Page 1", "", "Original", use_text_layer=True)
                self.assertEqual(len(plan_hm.img_items), 1)
                png_pix = pymupdf.Pixmap(hm_book.media[plan_hm.img_items[0][1]].data)
                self.assertGreater(png_pix.width, 580)
                self.assertEqual(png_pix.pixel(0, 0), (255, 255, 255))
                self.assertEqual(png_pix.pixel(png_pix.width - 1, png_pix.height - 1), (255, 255, 255))
                storage.delete_cached_book(hm_book.book_id)

        # Text-dense vector diagram (Figure 2.5 system-call sequence box) with "Figure 2.5" caption below -> extracted!
        doc_fc = pymupdf.open()
        pfc = doc_fc.new_page(width=612, height=792)
        pfc.draw_rect(pymupdf.Rect(110, 90, 175, 112), fill=(0.86, 0.86, 0.86), color=(0.2, 0.2, 0.2))
        pfc.insert_text((118, 105), "source file", fontsize=8, fontname="helv")
        pfc.draw_line((175, 101), (210, 101), color=(0.2, 0.2, 0.2))
        pfc.draw_rect(pymupdf.Rect(210, 90, 390, 260), fill=(0.82, 0.92, 0.98), color=(0.2, 0.2, 0.2))
        fc_steps = (
            "Example System-Call Sequence",
            "Acquire input file name",
            "Write prompt to screen",
            "Accept input",
            "Acquire output file name",
            "Write prompt to screen",
            "Accept input",
            "Open the input file",
            "if file doesn't exist, abort",
            "Create output file",
            "Read from input file",
            "Write to output file",
            "Close output file",
            "Terminate normally",
        )
        for step_i, step_txt in enumerate(fc_steps):
            pfc.insert_text((220, 106 + step_i * 11), step_txt, fontsize=8, fontname="helv")
        pfc.draw_line((390, 101), (425, 101), color=(0.2, 0.2, 0.2))
        pfc.draw_rect(pymupdf.Rect(425, 90, 500, 112), fill=(0.86, 0.86, 0.86), color=(0.2, 0.2, 0.2))
        pfc.insert_text((430, 105), "destination file", fontsize=8, fontname="helv")
        pfc.insert_text((210, 282), "Figure 2.5 Example of how system calls are used.", fontsize=9, fontname="helv")
        pfc.insert_text((72, 320), "Finally, after the entire file is copied, the program closes both files cleanly.", fontsize=10, fontname="helv")
        fc_bytes = doc_fc.tobytes()
        doc_fc.close()
        with tempfile.TemporaryDirectory() as tmpdir_fc:
            with patch.object(storage, "CACHE_BOOKS_DIR", pathlib.Path(tmpdir_fc) / "books"):
                fc_book, _ = reader_parser.parse_book_bytes(fc_bytes, "vec_fc.pdf")
                plan_fc = pdf_layout.prepare_pdf_page_plan(fc_book, 0, "Page 1", "", "Original", use_text_layer=True)
                self.assertEqual(len(plan_fc.img_items), 1)
                self.assertIn("-vec", plan_fc.img_items[0][1])
                storage.delete_cached_book(fc_book.book_id)

        pdf_bytes = doc.tobytes()
        doc.close()

        with tempfile.TemporaryDirectory() as tmpdir:
            books_dir = pathlib.Path(tmpdir) / "books"
            with patch.object(storage, "CACHE_BOOKS_DIR", books_dir):
                book, _ = reader_parser.parse_book_bytes(pdf_bytes, "hybrid_test.pdf")

                # Page 4 (clean prose + 1 stacked embedded raster figure) now renders deterministically in direct-regions!
                plan4 = pdf_layout.prepare_pdf_page_plan(book, 4, "Page 5", "", "Original", use_text_layer=True)
                self.assertEqual(plan4.mode, "direct-regions")
                self.assertEqual(len(plan4.img_items), 1)
                self.assertIn("[[FIGURE_1]]", pdf_layout.assemble_regions_markdown(plan4.regions))

                # Page 1 (shaded TRY IT YOURSELF box) routes to full-page Vision with has_callout=True
                plan1 = pdf_layout.prepare_pdf_page_plan(book, 1, "Page 2", "", "Original", use_text_layer=True)
                self.assertEqual(plan1.mode, "vision-page")
                self.assertTrue(plan1.has_callout)
                self.assertIsNotNone(plan1.page_jpg)

                # Page 0 with Original + use_text_layer=True parses directly with ZERO LLM calls
                canned_md = "## Escribir Funciones Limpias\n\nLas funciones organizan lógica.\n\n```python\ndef greet(name):\n    return f\"Hello, {name}!\"\n```"
                with patch.object(
                    reader_parser, "llm_parse_text_page_async", new_callable=AsyncMock, return_value=canned_md
                ) as mock_text, patch.object(
                    reader_parser, "llm_parse_page_async", new_callable=AsyncMock, return_value=canned_md
                ) as mock_vision:
                    ch0 = asyncio.run(reader_parser.parse_pdf_page_async(book, 0, use_text_layer=True))
                    mock_text.assert_not_called()
                    mock_vision.assert_not_called()
                    self.assertTrue(ch0.is_parsed)
                    self.assertEqual(ch0.sentences[0].text, "Writing Clean Functions")
                    self.assertIn('data-lang="python"', ch0.rendered_html)

                    # Translated clean page uses fast text-only LLM (NOT Vision)
                    book.chapters[0].is_parsed = False
                    ch0_es = asyncio.run(
                        reader_parser.parse_pdf_page_async(book, 0, target_language="Spanish", use_text_layer=True)
                    )
                    mock_text.assert_awaited_once()
                    mock_vision.assert_not_called()
                    self.assertTrue(ch0_es.is_parsed)

                    # Force Vision (use_text_layer=False) bypasses direct extraction and calls Vision LLM
                    book.chapters[0].is_parsed = False
                    mock_text.reset_mock()
                    mock_vision.reset_mock()
                    ch0_vis = asyncio.run(reader_parser.parse_pdf_page_async(book, 0, use_text_layer=False))
                    mock_vision.assert_awaited_once()
                    mock_text.assert_not_called()
                    self.assertTrue(ch0_vis.is_parsed)

                storage.delete_cached_book(book.book_id)

    def test_incremental_page_delta_cache_and_session_book_registry(self) -> None:
        from pathlib import Path

        import routes

        with tempfile.TemporaryDirectory() as tmpdir:
            books_dir = Path(tmpdir) / "books"
            with patch.object(storage, "CACHE_BOOKS_DIR", books_dir):
                book = Book(
                    book_id="delta_book_sha256",
                    title="Huge Textbook",
                    source_format="pdf",
                    chapters=[
                        Chapter(chapter_id=i, title=f"Page {i + 1}", is_parsed=False)
                        for i in range(50)
                    ],
                )
                storage.save_cached_book(book, target_language="Original")

                # Parse page 12 and save ONLY that page delta (~O(1)) without rewriting original.json
                mid = f"{book.book_id[:12]}-p13-img0-abcd1234"
                book.add_page_media(12, MediaItem(media_id=mid, mime_type="image/png", data=b"\x89PNG\r\n\x1a\n1234"))
                book.chapters[12] = Chapter(
                    chapter_id=12,
                    title="Page 13",
                    sentences=[Sentence(sentence_id=0, text="Hello world.", w0=0, word_count=2)],
                    is_parsed=True,
                    rendered_html="<p>Hello world.</p>",
                )
                delta_path = storage.save_cached_chapter(book, 12, target_language="Original")
                self.assertTrue(delta_path.exists())
                storage.flush_pending_saves()

                loaded = storage.load_cached_book(book.book_id, target_language="Original")
                self.assertIsNotNone(loaded)
                assert loaded is not None
                self.assertTrue(loaded.chapters[12].is_parsed)
                self.assertFalse(loaded.chapters[0].is_parsed)
                self.assertEqual(loaded.chapters[12].rendered_html, "<p>Hello world.</p>")
                self.assertIn(mid, loaded.media)
                self.assertEqual(loaded.media[mid].data, b"\x89PNG\r\n\x1a\n1234")

                # Full snapshot save prunes superseded delta directory
                storage.save_cached_book(loaded, target_language="Original")
                self.assertFalse(storage.book_pages_dir(book.book_id, "Original").exists())

                # Session book registry + chapter HTML helper
                routes.set_session_book("tab-1", loaded)
                self.assertIn("Waiting to parse Page 1...", routes.render_chapter_html(loaded.chapters[0]))
                self.assertEqual(routes.render_chapter_html(loaded.chapters[12]), "<p>Hello world.</p>")
                routes.clear_session_book("tab-1")

    def test_redos_safety_nested_fences_and_validation_fixes(self) -> None:
        import time

        import config as reader_config
        import llm as reader_llm
        import structured_pages as sp

        # 1. ReDoS immunity on adversarial inputs (must finish in milliseconds)
        t0 = time.perf_counter()
        self.assertIsNone(sp._DOT_LEADER_RUN_RE.fullmatch(".  " * 40 + "42"))
        self.assertIsNone(sp._INDEX_REFS_COMMA_RE.search("foo, " + "i" * 40 + "z"))
        self.assertIsNone(sp._INDEX_REFS_SPACE_RE.search("foo " + "1" * 40 + "x"))
        self.assertLess(time.perf_counter() - t0, 0.2)

        # 2. Path safety rejects "." and ".."
        self.assertFalse(storage.is_safe_book_id("."))
        self.assertFalse(storage.is_safe_book_id(".."))
        self.assertTrue(storage.is_safe_book_id("abc123_def"))

        # 3. 4-backtick fences containing triple backticks render cleanly as <pre>
        nested_md = "````python\ns = '```hello```'\nprint(s)\n````"
        ch = reader_parser._build_chapter_from_markdown(0, "P1", nested_md, [])
        self.assertIn("<pre", ch.rendered_html)
        self.assertIn('data-lang="python"', ch.rendered_html)
        self.assertIn("```hello```", ch.rendered_html)

        # 3b. Malformed single-line / mismatched / inline-content / unclosed LLM code fences (e.g. ```--snip--`````)
        for bad_fence in (
            "```--snip--`````",
            "```--snip--```",
            "```--snip--\n```",
            "```\n--snip--",
        ):
            ch_snip = reader_parser._build_chapter_from_markdown(0, "P27", bad_fence, [])
            self.assertIn("<pre><code>--snip--", ch_snip.rendered_html)
            self.assertNotIn("```", ch_snip.rendered_html)

        # 4. Leading whitespace before bullet in _strip_span_prefix
        spans = [("  • ", 10.0, False, False, False, 0.0, 20.0), ("Item text", 10.0, False, False, False, 20.0, 80.0)]
        stripped = pdf_layout._strip_span_prefix(spans, 2)
        self.assertEqual("".join(s[0] for s in stripped), "Item text")

        # 5. HTTP 200 {"error": ...} raises RuntimeError instead of silently returning ""
        class _FakeResp:
            status_code = 200
            is_success = True
            is_error = False
            text = '{"error":{"message":"rate limited"}}'

            def json(self) -> dict:
                return {"error": {"message": "rate limited"}}

        class _FakeClient:
            async def post(self, *args, **kwargs):
                return _FakeResp()

        with patch.object(reader_llm, "_get_http_client", return_value=_FakeClient()):
            with self.assertRaises(RuntimeError):
                asyncio.run(reader_llm.post_chat_completion_async({"messages": []}, llm_config=reader_config.LLMConfig(url="http://localhost:8080")))

        # 6. Malformed settings.json numeric/null fields don't crash apply_saved_settings
        st = reader_config.ReaderState()
        bad_settings = {"font_size": None, "line_height": "bad", "sidebar_width": "x", "font_name": None}
        with patch.object(reader_config, "load_settings", return_value=bad_settings):
            reader_config.apply_saved_settings(st)
        self.assertEqual(st.font_size, reader_config.ReaderState().font_size)
        self.assertTrue(bool(st.font_name))

    def test_three_tier_figure_extraction_framework(self) -> None:
        """Verify Tier 1 (caption bands), Tier 2 (slot union), prose-mention guard, and Tier 3 (VLM FIGURE_BOX)."""
        import pymupdf

        def _draw_three_narrow_stacks(page: pymupdf.Page, y_offset: float = 0.0) -> None:
            # Mirrors OS Concepts Figure 9.9: 3 separate narrow vertical stacks (42pt, 22pt, 44pt) ~70pt apart
            for i in range(4):
                y0 = 110 + y_offset + i * 22
                page.draw_rect(pymupdf.Rect(130, y0, 172, y0 + 22), fill=(0.86, 0.86, 0.86), color=(0.2, 0.2, 0.2))
                page.insert_text((135, y0 + 15), f"page {i}", fontsize=7.5, fontname="helv")
            page.insert_text((132, 212 + y_offset), "logical", fontsize=7.5, fontname="helv")
            page.insert_text((132, 222 + y_offset), "memory", fontsize=7.5, fontname="helv")
            for i, val in enumerate(("1", "4", "3", "7")):
                y0 = 128 + y_offset + i * 16
                page.draw_rect(pymupdf.Rect(248, y0, 270, y0 + 16), fill=(0.78, 0.90, 0.98), color=(0.2, 0.2, 0.2))
                page.insert_text((238, y0 + 11), str(i), fontsize=7.5, fontname="helv")
                page.insert_text((256, y0 + 11), val, fontsize=7.5, fontname="helv")
            page.insert_text((240, 206 + y_offset), "page table", fontsize=7.5, fontname="helv")
            page.insert_text((320, 98 + y_offset), "frame number", fontsize=7.5, fontname="helv")
            for i in range(8):
                y0 = 104 + y_offset + i * 20
                page.draw_rect(pymupdf.Rect(342, y0, 386, y0 + 20), fill=(0.82, 0.92, 0.98), color=(0.2, 0.2, 0.2))
                page.insert_text((332, y0 + 13), str(i), fontsize=7.5, fontname="helv")
            page.insert_text((344, 278 + y_offset), "physical memory", fontsize=7.5, fontname="helv")

        doc = pymupdf.open()

        # Page 0: Tier 1 — Figure 9.9 exact layout (3 narrow stacks + caption below + prose below)
        p0 = doc.new_page(width=612, height=792)
        p0.insert_text((72, 42), "362   Chapter 9   Main Memory", fontsize=8.5, fontname="helv")
        _draw_three_narrow_stacks(p0, y_offset=0.0)
        p0.insert_text((170, 304), "Figure 9.9 Paging model of logical and physical memory.", fontsize=9.0, fontname="helv")
        p0.insert_text((72, 340), "where p is an index into the page table and d is the displacement within the page.", fontsize=10.5, fontname="helv")
        p0.insert_text((72, 360), "Using a page size of 4 bytes and a physical memory of 32 bytes, we show logical mapping.", fontsize=10.5, fontname="helv")

        # Page 1: Tier 1 — Caption ABOVE figure
        p1 = doc.new_page(width=612, height=792)
        p1.insert_text((72, 80), "Below we illustrate how logical pages map across non-contiguous physical frames in memory.", fontsize=10.5, fontname="helv")
        p1.insert_text((170, 120), "Figure 3.2 Memory mapping overview.", fontsize=9.0, fontname="helv")
        _draw_three_narrow_stacks(p1, y_offset=46.0)
        p1.insert_text((72, 360), "This mapping avoids external fragmentation while keeping allocation simple and fast.", fontsize=10.5, fontname="helv")

        # Page 2: Tier 2 — Uncaptioned 3 narrow stacks between prose paragraphs (slot union)
        p2 = doc.new_page(width=612, height=792)
        p2.insert_text((72, 76), "Every logical address generated by the CPU is divided into a page number and offset.", fontsize=10.5, fontname="helv")
        _draw_three_narrow_stacks(p2, y_offset=12.0)
        p2.insert_text((72, 326), "The page number is used as an index into a per-process page table held in main memory.", fontsize=10.5, fontname="helv")

        # Page 3: Prose reference starting with "Figure 9.9 shows..." (must NOT falsely trigger Tier 1 or Vision)
        p3 = doc.new_page(width=612, height=792)
        p3.insert_text((72, 100), "Paging allows the physical address space of a process to be completely noncontiguous.", fontsize=10.5, fontname="helv")
        p3.insert_text((72, 118), "Figure 9.9 shows how logical memory pages map through a page table into physical frames.", fontsize=10.5, fontname="helv")
        p3.insert_text((72, 136), "Notice that no external fragmentation occurs because any free frame can be allocated.", fontsize=10.5, fontname="helv")

        # Page 4: Tier 3 — Glyph/text-only diagram (0 drawings, 0 rasters) + caption gap -> Vision + VLM FIGURE_BOX crop
        p4 = doc.new_page(width=612, height=792)
        p4.insert_text((72, 80), "Consider the following conceptual topology diagram rendered without vector paths.", fontsize=10.5, fontname="helv")
        p4.insert_text((180, 150), "[CPU] ---> [MMU] ---> [RAM] ---> [PAGE OFFSET]", fontsize=10.0, fontname="cour")
        p4.insert_text((180, 170), "            |                                 ", fontsize=10.0, fontname="cour")
        p4.insert_text((180, 190), "       [Page Table]                           ", fontsize=10.0, fontname="cour")
        p4.insert_text((190, 236), "Figure 4.1 Hardware translation pipeline.", fontsize=9.0, fontname="helv")
        p4.insert_text((72, 272), "The translation hardware resolves each virtual page number before accessing physical memory.", fontsize=10.5, fontname="helv")

        # Page 5: Tier 2 — Uncaptioned short 2-cell horizontal address diagram (OS Concepts p.467: [ p | d ])
        p5 = doc.new_page(width=612, height=792)
        p5.insert_text((72, 100), "Every address generated by the CPU is divided into two parts: a page number (p) and a page offset (d):", fontsize=10.5, fontname="helv")
        p5.insert_text((235, 146), "page number", fontsize=8.5, fontname="helv")
        p5.insert_text((340, 146), "page offset", fontsize=8.5, fontname="helv")
        p5.draw_rect(pymupdf.Rect(210, 152, 310, 168), fill=(0.82, 0.92, 0.98), color=(0.2, 0.2, 0.2))
        p5.draw_rect(pymupdf.Rect(310, 152, 410, 168), fill=(0.82, 0.92, 0.98), color=(0.2, 0.2, 0.2))
        p5.draw_line((310, 144), (310, 168), color=(0.2, 0.2, 0.2))
        p5.insert_text((258, 163), "p", fontsize=8.5, fontname="helv")
        p5.insert_text((358, 163), "d", fontsize=8.5, fontname="helv")

        # Page 6: Styled Python code card (grey fill + left accent bar + border) and dark terminal command banner
        # must NEVER be extracted as vector pictures (regression for p.44 duplicate code screenshots at bottom).
        p6 = doc.new_page(width=612, height=792)
        p6.insert_text((72, 80), "The core idea looks like this:", fontsize=10.5, fontname="helv")
        p6.draw_rect(pymupdf.Rect(72, 92, 540, 290), fill=(0.95, 0.95, 0.96))
        p6.draw_rect(pymupdf.Rect(72, 92, 76, 290), fill=(0.55, 0.45, 0.78))
        p6.draw_rect(pymupdf.Rect(72, 92, 540, 290), color=(0.85, 0.85, 0.88))
        code_lines_p6 = (
            "import requests",
            'prompt = "Generate a BGP configuration"',
            'response = requests.post("http://localhost:11434/api/generate", json={',
            '    "model": "llama3.2:3b",',
            '    "stream": False,',
            '    "options": {"temperature": 1.5}',
            "})",
            'print(response["response"])',
        )
        for ci, cln in enumerate(code_lines_p6):
            p6.insert_text((86, 110 + ci * 20), cln, fontsize=8.5, fontname="cour")
        p6.insert_text((72, 315), "Run the example from the root of the repository:", fontsize=10.5, fontname="helv")
        p6.draw_rect(pymupdf.Rect(72, 326, 540, 344), fill=(0.18, 0.19, 0.24))
        p6.draw_rect(pymupdf.Rect(72, 326, 540, 344), color=(0.12, 0.13, 0.18))
        p6.draw_line((72, 344), (540, 344), color=(0.10, 0.11, 0.15))
        p6.insert_text((82, 338), "python3 examples/temperature.py", fontsize=8.5, fontname="cour", color=(0.95, 0.95, 0.95))
        p6.insert_text((72, 375), "Your output will not match another reader's output exactly, especially with a higher temperature.", fontsize=10.5, fontname="helv")
        p6.insert_text((72, 410), "After the model is installed, verify that Ollama can see it:", fontsize=10.5, fontname="helv")
        p6.draw_rect(pymupdf.Rect(72, 422, 540, 444), fill=(0.18, 0.19, 0.24), color=None)
        p6.draw_rect(pymupdf.Rect(72, 422, 76, 444), fill=(0.45, 0.42, 0.65), color=None)
        p6.insert_text((86, 436), "ollama list", fontsize=8.5, fontname="cour", color=(0.95, 0.95, 0.95))

        # Page 7: Styled "Tip" callout card (background fill + left accent bar + protruding top-left "Tip" pill badge
        # + prose with inline monospace tokens) AND a "Note" card with a left-margin vector icon.
        # Neither callout card may be extracted as an image by Tier 2 or duplicated by Tier 3 FIGURE_BOX.
        p7 = doc.new_page(width=612, height=792)
        p7.insert_text((72, 72), "Start small, learn the workflow, and then test larger models when you know what you are measuring.", fontsize=10.5, fontname="helv")
        p7.draw_rect(pymupdf.Rect(72, 108, 520, 198), fill=(0.91, 0.96, 0.91))
        p7.draw_rect(pymupdf.Rect(72, 108, 76, 198), fill=(0.25, 0.65, 0.30))
        p7.draw_rect(pymupdf.Rect(88, 96, 124, 118), fill=(0.25, 0.65, 0.30))
        p7.insert_text((96, 111), "Tip", fontsize=9.5, fontname="hebo", color=(1, 1, 1))
        p7.insert_text((90, 134), "If your hardware supports it, you can also try ", fontsize=10.0, fontname="helv")
        p7.insert_text((312, 134), "llama3.1:8b", fontsize=9.5, fontname="cour")
        p7.insert_text((378, 134), " for comparison. Keep", fontsize=10.0, fontname="helv")
        p7.insert_text((90, 152), "llama3.2:3b", fontsize=9.5, fontname="cour")
        p7.insert_text((156, 152), " as the book baseline so your outputs stay close to the repository", fontsize=10.0, fontname="helv")
        p7.insert_text((90, 170), "examples.", fontsize=10.0, fontname="helv")
        p7.insert_text((72, 232), "We will keep the setup mostly operating system neutral across macOS, Linux, and Windows.", fontsize=10.5, fontname="helv")
        # Second callout card with multi-path left-margin vector icon + prose
        p7.draw_rect(pymupdf.Rect(72, 260, 520, 336), fill=(0.94, 0.95, 0.98), color=(0.75, 0.80, 0.90))
        p7.draw_circle((94, 290), 10, color=(0.2, 0.4, 0.8))
        p7.draw_line((94, 285), (94, 292), color=(0.2, 0.4, 0.8))
        p7.draw_circle((94, 296), 1.5, fill=(0.2, 0.4, 0.8))
        p7.insert_text((116, 284), "Note: Always verify local endpoint URLs before running long batch jobs.", fontsize=10.0, fontname="helv")
        p7.insert_text((116, 302), "You can switch models at any time from the settings panel without losing cached pages.", fontsize=10.0, fontname="helv")

        pdf_bytes = doc.tobytes()
        doc.close()

        with tempfile.TemporaryDirectory() as tmpdir:
            with patch.object(storage, "CACHE_BOOKS_DIR", pathlib.Path(tmpdir) / "books"):
                book, _ = reader_parser.parse_book_bytes(pdf_bytes, "three_tier_figs.pdf")

                # Page 0: Tier 1 caption-below extracts 1 unified -vec figure spanning all 3 narrow stacks
                plan0 = pdf_layout.prepare_pdf_page_plan(book, 0, "Page 1", "", "Original", use_text_layer=True)
                self.assertEqual(plan0.mode, "direct-regions")
                self.assertEqual(len(plan0.img_items), 1)
                self.assertIn("-vec", plan0.img_items[0][1])
                pix0 = pymupdf.Pixmap(book.media[plan0.img_items[0][1]].data)
                self.assertGreater(pix0.width, 500)

                # Page 1: Tier 1 caption-above extracts 1 unified -vec figure
                plan1 = pdf_layout.prepare_pdf_page_plan(book, 1, "Page 2", "", "Original", use_text_layer=True)
                self.assertEqual(plan1.mode, "direct-regions")
                self.assertEqual(len(plan1.img_items), 1)
                self.assertIn("-vec", plan1.img_items[0][1])

                # Page 2: Tier 2 uncaptioned 3 narrow stacks merge via slot union into 1 unified -vec figure
                plan2 = pdf_layout.prepare_pdf_page_plan(book, 2, "Page 3", "", "Original", use_text_layer=True)
                self.assertEqual(plan2.mode, "direct-regions")
                self.assertEqual(len(plan2.img_items), 1)
                self.assertIn("-vec", plan2.img_items[0][1])
                pix2 = pymupdf.Pixmap(book.media[plan2.img_items[0][1]].data)
                self.assertGreater(pix2.width, 500)

                # Page 3: Prose mention "Figure 9.9 shows..." stays fast direct-regions with 0 images
                plan3 = pdf_layout.prepare_pdf_page_plan(book, 3, "Page 4", "", "Original", use_text_layer=True)
                self.assertEqual(plan3.mode, "direct-regions")
                self.assertIsNone(plan3.page_jpg)
                self.assertEqual(plan3.img_items, [])

                # Page 4: Uncaptured figure caption gap routes to Vision, and Tier 3 crops VLM FIGURE_BOX natively.
                vlm_md = (
                    "Consider the following conceptual topology diagram.\n\n"
                    "[[FIGURE_BOX: 280, 200, 620, 600]]\n\n"
                    "Figure 4.1 Hardware translation pipeline.\n\n"
                    "[[FIGURE_BOX: 950, 950, 960, 960]]\n\n"
                    "The translation hardware resolves each virtual page number."
                )
                with patch.object(
                    reader_parser, "llm_parse_page_async", new_callable=AsyncMock, return_value=vlm_md
                ) as mock_vlm:
                    ch4 = asyncio.run(reader_parser.parse_pdf_page_async(book, 4, use_text_layer=True))
                    mock_vlm.assert_awaited_once()
                    self.assertIn('<figure class="reader-figure">', ch4.rendered_html)
                    self.assertIn("-vlm0-", ch4.rendered_html)
                    self.assertNotIn("FIGURE_BOX", ch4.rendered_html)
                    vlm_ids = [mid for mid in book.media if "-p5-vlm0-" in mid]
                    self.assertEqual(len(vlm_ids), 1)
                    vlm_pix = pymupdf.Pixmap(book.media[vlm_ids[0]].data)
                    self.assertGreater(vlm_pix.width, 500)
                    self.assertEqual(vlm_pix.pixel(vlm_pix.width - 1, vlm_pix.height // 2), (255, 255, 255))

                # Page 5: Uncaptioned short 2-cell horizontal address diagram [ p | d ] extracted cleanly by Tier 2
                plan5 = pdf_layout.prepare_pdf_page_plan(book, 5, "Page 6", "", "Original", use_text_layer=True)
                self.assertEqual(plan5.mode, "direct-regions")
                self.assertEqual(len(plan5.img_items), 1)
                self.assertIn("-vec", plan5.img_items[0][1])
                pix5 = pymupdf.Pixmap(book.media[plan5.img_items[0][1]].data)
                self.assertGreater(pix5.width, 400)
                self.assertEqual(pix5.pixel(pix5.width - 1, pix5.height // 2), (255, 255, 255))

                # Page 6: Styled Python code card + dark terminal banners (including short 11-char "ollama list")
                # must produce 0 extracted pictures in Tier 2 and reject duplicate Tier 3 FIGURE_BOX crops.
                plan6 = pdf_layout.prepare_pdf_page_plan(book, 6, "Page 7", "", "Original", use_text_layer=True)
                self.assertEqual(plan6.mode, "direct-regions")
                self.assertEqual(plan6.img_items, [])
                md6 = pdf_layout.assemble_regions_markdown(plan6.regions)
                self.assertIn("ollama list", md6)
                dup_cmd_md = "After the model is installed, verify that Ollama can see it:\n\n```bash\nollama list\n```\n\n[[FIGURE_BOX: 850, 0, 1000, 1000]]"
                clean_cmd_md, clean_cmd_imgs = pdf_layout.crop_vlm_figure_boxes(
                    book, 6, dup_cmd_md, plan6.clip_rect or pymupdf.Rect(0, 0, 612, 792)
                )
                self.assertEqual(clean_cmd_imgs, [])
                self.assertNotIn("[[FIGURE_", clean_cmd_md)

                # Page 7: Styled "Tip" badge callout card and left-icon "Note" card must produce 0 extracted pictures,
                # route as vision-page with has_callout=True, and drop any duplicate Tier 3 FIGURE_BOX.
                plan7 = pdf_layout.prepare_pdf_page_plan(book, 7, "Page 8", "", "Original", use_text_layer=True)
                self.assertEqual(plan7.mode, "vision-page")
                self.assertTrue(plan7.has_callout)
                self.assertEqual(plan7.img_items, [])
                dup_tip_md = (
                    "Start small, learn the workflow, and then test larger models.\n\n"
                    "[[FIGURE_BOX: 100, 0, 480, 1000]]\n\n"
                    "> **Tip**\n"
                    ">\n"
                    "> If your hardware supports it, you can also try `llama3.1:8b` for comparison. "
                    "Keep `llama3.2:3b` as the book baseline so your outputs stay close to the repository examples.\n\n"
                    "We will keep the setup mostly operating system neutral."
                )
                with patch.object(
                    reader_parser, "llm_parse_page_async", new_callable=AsyncMock, return_value=dup_tip_md
                ):
                    ch7 = asyncio.run(reader_parser.parse_pdf_page_async(book, 7, use_text_layer=True))
                    self.assertNotIn("<figure", ch7.rendered_html)
                    self.assertIn("callout-tip", ch7.rendered_html)
                    self.assertEqual(ch7.rendered_html.count("llama3.1:8b"), 1)

                # Stacked/duplicated Separation /Black QR code xrefs + occluded copy must produce 1 crisp black-on-white QR
                # (never 4+ inverted white-on-black spam copies), and repeated Tier 3 FIGURE_BOX loops must deduplicate to 1.
                doc_qr = pymupdf.open()
                pqr = doc_qr.new_page(width=612, height=792)
                pqr.insert_text((72, 100), "For discussions around the book, join us on Discord or scan the QR code below:", fontsize=10.5, fontname="helv")
                qr_rect = pymupdf.Rect(250, 140, 340, 230)
                sep_cs = "[/Separation /Black /DeviceCMYK <</FunctionType 2 /Domain [0 1] /C0 [0 0 0 0] /C1 [0 0 0 1] /N 1>>]"
                for layer_i in range(4):
                    qpix = pymupdf.Pixmap(pymupdf.csGRAY, (0, 0, 48, 48), False)
                    qpix.clear_with(0)  # 0 ink = white paper in Separation /Black
                    for yy in range(8, 40):
                        for xx in range(8, 40):
                            if (xx in (8, 9, 38, 39) or yy in (8, 9, 38, 39)) or (16 <= xx <= 31 and 16 <= yy <= 31):
                                qpix.set_pixel(xx, yy, (255,))  # 100% black ink
                    qpix.set_pixel(0, 0, (layer_i,))  # force 4 distinct xrefs
                    pqr.insert_image(qr_rect, pixmap=qpix)
                # Also place an identical duplicate QR at another rect AND an occluded copy covered by white
                qpix_dup = pymupdf.Pixmap(pymupdf.csGRAY, (0, 0, 48, 48), False)
                qpix_dup.clear_with(0)
                for yy in range(8, 40):
                    for xx in range(8, 40):
                        if (xx in (8, 9, 38, 39) or yy in (8, 9, 38, 39)) or (16 <= xx <= 31 and 16 <= yy <= 31):
                            qpix_dup.set_pixel(xx, yy, (255,))
                pqr.insert_image(pymupdf.Rect(420, 140, 510, 230), pixmap=qpix_dup)
                pqr.draw_rect(pymupdf.Rect(418, 138, 512, 232), fill=(1, 1, 1))
                for info in pqr.get_images(full=True):
                    doc_qr.xref_set_key(info[0], "ColorSpace", sep_cs)
                qr_bytes = doc_qr.tobytes()
                doc_qr.close()
                qr_book, _ = reader_parser.parse_book_bytes(qr_bytes, "qr_spam.pdf")
                plan_qr = pdf_layout.prepare_pdf_page_plan(qr_book, 0, "Page 1", "", "Original", use_text_layer=True)
                self.assertEqual(len(plan_qr.img_items), 1)
                qr_out = pymupdf.Pixmap(qr_book.media[plan_qr.img_items[0][1]].data)
                self.assertEqual(qr_out.pixel(1, 1)[:3], (255, 255, 255))
                center_rgb = qr_out.pixel(qr_out.width // 2, qr_out.height // 2)[:3]
                self.assertLess(max(center_rgb), 80)

                doc_tight = pymupdf.open()
                ptq = doc_tight.new_page(width=612, height=792)
                tqr = pymupdf.Pixmap(pymupdf.csRGB, (0, 0, 48, 48), False)
                tqr.clear_with(255)
                for yy in range(48):
                    for xx in range(48):
                        if xx < 6 or xx >= 42 or yy < 6 or yy >= 42 or (18 <= xx < 30 and 18 <= yy < 30):
                            tqr.set_pixel(xx, yy, (0, 0, 0))
                ptq.insert_image(pymupdf.Rect(100, 100, 190, 190), pixmap=tqr)
                dark_photo = pymupdf.Pixmap(pymupdf.csRGB, (0, 0, 64, 48), False)
                dark_photo.clear_with(30)
                ptq.insert_image(pymupdf.Rect(280, 100, 420, 200), pixmap=dark_photo)
                tight_bytes = doc_tight.tobytes()
                doc_tight.close()
                tight_book, _ = reader_parser.parse_book_bytes(tight_bytes, "tight_qr.pdf")
                plan_tq = pdf_layout.prepare_pdf_page_plan(tight_book, 0, "Page 1", "", "Original", use_text_layer=True)
                self.assertEqual(len(plan_tq.img_items), 2)
                tight_qr_pix = pymupdf.Pixmap(tight_book.media[plan_tq.img_items[0][1]].data)
                self.assertEqual(tight_qr_pix.pixel(2, 2)[:3], (255, 255, 255))
                self.assertEqual(tight_qr_pix.pixel(tight_qr_pix.width - 2, tight_qr_pix.height - 2)[:3], (255, 255, 255))
                self.assertLess(max(tight_qr_pix.pixel(14, 14)[:3]), 60)
                dark_out_pix = pymupdf.Pixmap(tight_book.media[plan_tq.img_items[1][1]].data)
                self.assertLess(max(dark_out_pix.pixel(1, 1)[:3]), 60)
                storage.delete_cached_book(tight_book.book_id)

                # Repeated Tier 3 FIGURE_BOX tags targeting the same region must collapse to 1 figure
                loop_md = (
                    "Scan the diagram below:\n\n"
                    "[[FIGURE_BOX: 280, 200, 620, 600]]\n\n"
                    "[[FIGURE_BOX: 285, 205, 615, 595]]\n\n"
                    "[[FIGURE_BOX: 280, 200, 620, 600]]\n\n"
                    "Figure 4.1 Hardware translation pipeline."
                )
                with patch.object(
                    reader_parser, "llm_parse_page_async", new_callable=AsyncMock, return_value=loop_md
                ):
                    book.chapters[4].is_parsed = False
                    ch4_dedup = asyncio.run(reader_parser.parse_pdf_page_async(book, 4, use_text_layer=True))
                    self.assertEqual(ch4_dedup.rendered_html.count('<figure class="reader-figure">'), 1)

                # Page replicating OSC p.490: shallow 8pt horizontal bitfield bar (Figure 9.26) with spaced labels &
                # bit numbers at top + large hierarchical diagram (Figure 9.27) at bottom -> Tier 1 must extract BOTH
                # in top-to-bottom order, and indexed [[FIGURE_1]]/[[FIGURE_2]] placement must keep each under its caption.
                doc_dual = pymupdf.open()
                pdual = doc_dual.new_page(width=612, height=792)
                pdual.insert_text((72, 42), "384", fontsize=8.5, fontname="helv")
                pdual.insert_text((112, 42), "Chapter 9 Main Memory", fontsize=8.5, fontname="helv")
                # Shallow horizontal bitfield diagram (Figure 9.26): 350pt wide x 8pt tall bracket + 7 vertical ticks
                for lx, lbl in ((146, "level 0"), (206, "level 1"), (266, "level 2"), (326, "level 3")):
                    pdual.insert_text((lx, 76), lbl, fontsize=7.5, fontname="helv")
                for lx, lbl in ((96, "unused"), (148, "index"), (208, "index"), (268, "index"), (328, "index"), (398, "offset")):
                    pdual.insert_text((lx, 86), lbl, fontsize=7.5, fontname="helv")
                pdual.draw_line((90, 96), (440, 96), color=(0.15, 0.15, 0.15))
                for tx in (90, 140, 200, 260, 320, 380, 440):
                    pdual.draw_line((tx, 89), (tx, 96), color=(0.15, 0.15, 0.15))
                for nx, num in (
                    (90, "63"), (126, "48"), (142, "47"), (186, "39"), (202, "38"), (246, "30"),
                    (262, "29"), (306, "21"), (322, "20"), (366, "12"), (382, "11"), (432, "0"),
                ):
                    pdual.insert_text((nx, 108), num, fontsize=7.0, fontname="helv")
                pdual.insert_text((160, 128), "Figure 9.26 ARM 4-KB translation granule.", fontsize=8.5, fontname="hebo")
                pdual.insert_text((72, 164), "level 2 may refer either to another table or to a 1-GB region or a 2-MB region.", fontsize=10.0, fontname="helv")
                pdual.insert_text((72, 180), "The ARM architecture also supports two levels of TLBs in hardware.", fontsize=10.0, fontname="helv")
                # Large bottom diagram (Figure 9.27)
                for bx in (120, 210, 300, 390):
                    pdual.draw_rect(pymupdf.Rect(bx, 480, bx + 55, 560), color=(0.2, 0.2, 0.2))
                pdual.draw_line((175, 520), (210, 520), color=(0.2, 0.2, 0.2))
                pdual.draw_line((265, 520), (300, 520), color=(0.2, 0.2, 0.2))
                pdual.insert_text((160, 588), "Figure 9.27 ARM four-level hierarchical paging.", fontsize=8.5, fontname="hebo")
                dual_bytes = doc_dual.tobytes()
                doc_dual.close()
                dual_book, _ = reader_parser.parse_book_bytes(dual_bytes, "dual_figs.pdf")
                plan_dual = pdf_layout.prepare_pdf_page_plan(dual_book, 0, "Page 490", "", "Original", use_text_layer=True)
                self.assertEqual(plan_dual.mode, "direct-regions")
                self.assertEqual(len(plan_dual.img_items), 2)
                self.assertIn("top", plan_dual.img_hints[0])
                self.assertIn("bottom", plan_dual.img_hints[1])
                dual_md = pdf_layout.assemble_regions_markdown(plan_dual.regions)
                ch_dual = reader_parser._build_chapter_from_markdown(0, "Page 490", dual_md, plan_dual.img_items)
                pos_fig1 = ch_dual.rendered_html.find(plan_dual.img_items[0][1])
                pos_cap1 = ch_dual.rendered_html.find("9.26")
                pos_fig2 = ch_dual.rendered_html.find(plan_dual.img_items[1][1])
                pos_cap2 = ch_dual.rendered_html.find("9.27")
                self.assertTrue(0 <= pos_fig1 < pos_cap1 < pos_fig2 < pos_cap2)
                storage.delete_cached_book(dual_book.book_id)

                # Page replicating How Linux Works p.17: NOTE callout + "2.3.1 ls" heading + prose + "$ ls -l" terminal
                # output + invisible/white framing rects + VLM hallucinated [[FIGURE_BOX]] over the text/terminal block
                # must produce 0 extracted pictures and 0 <figure> tags.
                doc_ls = pymupdf.open()
                pls = doc_ls.new_page(width=612, height=792)
                pls.draw_line((72, 70), (540, 70), color=(0.3, 0.3, 0.3))
                pls.insert_text((280, 86), "NOTE", fontsize=9.5, fontname="hebo")
                pls.insert_text((72, 104), "Pressing CTRL-D on an empty line stops the current standard input entry from the terminal.", fontsize=10.0, fontname="helv")
                pls.draw_line((72, 120), (540, 120), color=(0.3, 0.3, 0.3))
                # Invisible/white framing backdrops around the section (must be ignored by Tier 2!)
                pls.draw_rect(pymupdf.Rect(68, 220, 544, 520), fill=(1.0, 1.0, 1.0))
                pls.draw_rect(pymupdf.Rect(70, 224, 540, 516), color=None, fill=None)
                pls.insert_text((72, 240), "2.3.1 ls", fontsize=11.0, fontname="hebo", color=(0.6, 0.1, 0.1))
                pls.insert_text((72, 260), "The ls command lists the contents of a directory. The default is the current directory.", fontsize=10.0, fontname="helv")
                pls.insert_text((72, 276), "Use ls -l for a detailed (long) listing and ls -F to display file type information.", fontsize=10.0, fontname="helv")
                for li, ls_line in enumerate((
                    "$ ls -l",
                    "total 3616",
                    "-rw-r--r--  1 juser  users    3804 Apr 30  2011 abusive.c",
                    "-rw-r--r--  1 juser  users    4165 May 26  2010 battery.zip",
                    "-rw-r--r--  1 juser  users  131219 Oct 26  2012 boav-1.40-13.tar.gz",
                    "drwxr-xr-x  2 juser  users    4096 Jul 17 20:00 cs335",
                )):
                    pls.insert_text((84, 304 + li * 16), ls_line, fontsize=9.0, fontname="cour")
                pls.insert_text((72, 424), "You'll learn more about the d in column 1 of this output in 2.17 File Modes and Permissions.", fontsize=10.0, fontname="helv")
                ls_bytes = doc_ls.tobytes()
                doc_ls.close()
                ls_book, _ = reader_parser.parse_book_bytes(ls_bytes, "how_linux_p17.pdf")
                plan_ls = pdf_layout.prepare_pdf_page_plan(ls_book, 0, "Page 17", "", "Original", use_text_layer=True)
                self.assertEqual(plan_ls.img_items, [])
                hallucinated_ls_md = (
                    "> **NOTE**\n>\n> Pressing CTRL-D on an empty line stops the current standard input entry.\n\n"
                    "### 2.3.1 ls\n\n"
                    "The `ls` command lists the contents of a directory. The default is the current directory.\n\n"
                    "```bash\n"
                    "$ ls -l\n"
                    "total 3616\n"
                    "-rw-r--r--  1 juser  users    3804 Apr 30  2011 abusive.c\n"
                    "-rw-r--r--  1 juser  users    4165 May 26  2010 battery.zip\n"
                    "-rw-r--r--  1 juser  users  131219 Oct 26  2012 beav-1.40-13.tar.gz\n"
                    "drwxr-xr-x  2 juser  users    4096 Jul 17 20:00 cs335\n"
                    "```\n\n"
                    "You'll learn more about the `d` in column 1 of this output in 2.17 File Modes and Permissions.\n\n"
                    "[[FIGURE_BOX: 450, 0, 990, 1000]]"
                )
                with patch.object(
                    reader_parser, "llm_parse_page_async", new_callable=AsyncMock, return_value=hallucinated_ls_md
                ):
                    ch_ls = asyncio.run(reader_parser.parse_pdf_page_async(ls_book, 0, use_text_layer=False))
                    self.assertNotIn("<figure", ch_ls.rendered_html)
                    self.assertIn(">2.3.1</span>", ch_ls.rendered_html)
                    self.assertIn("abusive.c", ch_ls.rendered_html)
                storage.delete_cached_book(ls_book.book_id)

                # O'Reilly-style "Conventions Used in This Book" left-margin animal icons (vector & raster)
                # must be learned per book, excluded from figure extraction, and rendered as clean callout blockquotes.
                doc_conv = pymupdf.open()
                # Shared orange raster scorpion-style icon (44x44)
                scorp_pix = pymupdf.Pixmap(pymupdf.csRGB, (0, 0, 44, 44), False)
                scorp_pix.clear_with(255)
                for yy in range(44):
                    for xx in range(44):
                        if xx in (0, 1, 42, 43) or yy in (0, 1, 42, 43) or (12 <= xx <= 32 and 10 <= yy <= 34 and (xx + yy) % 2 == 0):
                            scorp_pix.set_pixel(xx, yy, (232, 110, 60))

                def _draw_blue_bird(pg: pymupdf.Page, y_top: float) -> None:
                    pg.draw_rect(pymupdf.Rect(72, y_top, 118, y_top + 46), color=(0.26, 0.34, 0.56))
                    pg.draw_circle((92, y_top + 18), 8, fill=(0.26, 0.34, 0.56))
                    pg.draw_rect(pymupdf.Rect(86, y_top + 24, 108, y_top + 42), fill=(0.26, 0.34, 0.56))

                # Page 0: Conventions Used in This Book (typography only — icon key spills onto Page 1!)
                pc0 = doc_conv.new_page(width=612, height=792)
                pc0.insert_text((72, 72), "Conventions Used in This Book", fontsize=16.0, fontname="hebo")
                pc0.insert_text((72, 102), "The following typographical conventions are used in this book:", fontsize=10.5, fontname="helv")
                pc0.insert_text((72, 130), "Italic indicates new terms, URLs, filenames, and file extensions.", fontsize=10.5, fontname="helv")

                # Page 1: Split Conventions continuation (blue bird mapped to "Tip", orange raster scorpion to "Warning")
                pc1 = doc_conv.new_page(width=612, height=792)
                _draw_blue_bird(pc1, 140)
                pc1.insert_text((138, 160), "This element signifies a tip or suggestion.", fontsize=10.5, fontname="helv")
                scorp_xref = pc1.insert_image(pymupdf.Rect(72, 220, 118, 266), pixmap=scorp_pix)
                pc1.insert_text((138, 240), "This element indicates a warning or caution.", fontsize=10.5, fontname="helv")

                # Page 2: Chapter body with blue vector bird (near horizontal rule) + TWO Warnings reusing the same xref
                pc2 = doc_conv.new_page(width=612, height=792)
                pc2.insert_text((72, 80), "Standard body prose introducing database migrations across distributed clusters.", fontsize=10.5, fontname="helv")
                pc2.draw_line((72, 108), (540, 108), color=(0.75, 0.75, 0.75), width=0.75)
                _draw_blue_bird(pc2, 116)
                pc2.insert_text((138, 130), "Always test your migration pipeline against a staging snapshot before", fontsize=10.0, fontname="helv")
                pc2.insert_text((138, 145), "running against production traffic so rollback steps stay verified.", fontsize=10.0, fontname="helv")
                pc2.insert_text((72, 190), "Once the staging run passes, schedule the cutover window carefully.", fontsize=10.5, fontname="helv")
                pc2.insert_image(pymupdf.Rect(72, 220, 118, 266), xref=scorp_xref)
                pc2.insert_text((138, 234), "Dropping legacy index tables without draining active readers will", fontsize=10.0, fontname="helv")
                pc2.insert_text((138, 249), "immediately interrupt in-flight queries across every replica.", fontsize=10.0, fontname="helv")
                pc2.insert_text((72, 294), "Monitor replication lag closely for at least fifteen minutes afterward.", fontsize=10.5, fontname="helv")
                pc2.insert_image(pymupdf.Rect(72, 326, 118, 372), xref=scorp_xref)
                pc2.insert_text((138, 340), "Never truncate write-ahead log segments while standby nodes are still", fontsize=10.0, fontname="helv")
                pc2.insert_text((138, 355), "replaying transactions or replicas will require a full rebuild.", fontsize=10.0, fontname="helv")

                # Page 3: Real screenshot Figure 4-4 + caption immediately (~16pt) ABOVE a left-margin bird icon
                # with a custom bold title ("Editing the Workflow File's Path") — must extract ONLY Figure 4-4, never the bird!
                pc3 = doc_conv.new_page(width=612, height=792)
                pc3.insert_text((72, 80), "When you've finished editing, simply click the Commit changes button shown in Figure 4-4.", fontsize=10.5, fontname="helv")
                fig44_pix = pymupdf.Pixmap(pymupdf.csRGB, (0, 0, 260, 110), False)
                fig44_pix.clear_with(245)
                for yy in range(110):
                    for xx in range(260):
                        if yy < 18 or xx in (0, 259) or yy == 109:
                            fig44_pix.set_pixel(xx, yy, (70, 90, 120))
                pc3.insert_image(pymupdf.Rect(80, 110, 480, 270), pixmap=fig44_pix)
                pc3.insert_text((72, 288), "Figure 4-4. Location of naming area and button to start the commit process", fontsize=9.5, fontname="heit")
                _draw_blue_bird(pc3, 304)
                pc3.insert_text((138, 314), "Editing the Workflow File's Path", fontsize=10.0, fontname="hebo")
                pc3.insert_text((138, 330), "As previously noted, you could backspace in the path area and change the", fontsize=10.0, fontname="helv")
                pc3.insert_text((138, 345), "directory where the workflow is stored, but workflows must stay in .github/workflows.", fontsize=10.0, fontname="helv")

                conv_bytes = doc_conv.tobytes()
                doc_conv.close()
                conv_book, _ = reader_parser.parse_book_bytes(conv_bytes, "oreilly_conventions.pdf")
                # Page 1 (Conventions continuation) itself must not extract stray icons
                plan_c1 = pdf_layout.prepare_pdf_page_plan(conv_book, 1, "Page 2", "", "Original", use_text_layer=True)
                self.assertEqual(plan_c1.img_items, [])
                self.assertEqual(plan_c1.mode, "direct-regions")
                # Page 2 (Chapter body) must convert tip + BOTH repeated-xref warnings cleanly & report Vision hints
                plan_c2 = pdf_layout.prepare_pdf_page_plan(conv_book, 2, "Page 3", "", "Original", use_text_layer=True)
                self.assertEqual(plan_c2.img_items, [])
                self.assertEqual(plan_c2.mode, "direct-regions")
                h_c2 = pdf_layout.assemble_regions_markdown(plan_c2.regions)
                self.assertEqual(h_c2.count("> **Tip**"), 1)
                self.assertEqual(h_c2.count("> **Warning**"), 2)
                self.assertEqual(len(plan_c2.admonition_hints), 3)
                self.assertTrue(plan_c2.admonition_hints[0].startswith("Tip ("))
                self.assertTrue(plan_c2.admonition_hints[1].startswith("Warning ("))
                self.assertTrue(plan_c2.admonition_hints[2].startswith("Warning ("))
                ch_c2 = reader_parser._build_chapter_from_markdown(2, "Page 3", h_c2, plan_c2.img_items)
                self.assertNotIn("<figure", ch_c2.rendered_html)
                self.assertIn("callout-tip", ch_c2.rendered_html)
                self.assertEqual(ch_c2.rendered_html.count("callout-warning"), 2)
                # Page 3 (Figure 4-4 + caption immediately above bird icon): renders deterministically in direct-regions
                # with ONLY Figure 4-4 extracted (zero Vision call, zero stray bird, exact Tip callout title!).
                plan_c3 = pdf_layout.prepare_pdf_page_plan(conv_book, 3, "Page 4", "", "Original", use_text_layer=True)
                self.assertEqual(plan_c3.mode, "direct-regions")
                self.assertEqual(len(plan_c3.img_items), 1)
                self.assertEqual(len(plan_c3.admonition_hints), 1)
                self.assertIn('starts with "Editing the Workflow File\'s Path"', plan_c3.admonition_hints[0])
                h_c3 = pdf_layout.assemble_regions_markdown(plan_c3.regions)
                self.assertIn("[[FIGURE_1]]", h_c3)
                self.assertIn("> **Tip: Editing the Workflow File's Path**", h_c3)
                self.assertLess(h_c3.index("[[FIGURE_1]]"), h_c3.index("Figure 4-4. Location"))
                self.assertLess(h_c3.index("Figure 4-4. Location"), h_c3.index("> **Tip: Editing"))
                # User role override via BookProfile must persist to disk and take effect immediately on next plan
                prof_conv = pdf_profile.load_book_profile(conv_book.book_id)
                self.assertIsNotNone(prof_conv)
                assert prof_conv is not None
                tip_icon = next(ic for ic in prof_conv.icons if ic.role == "Tip")
                pdf_profile.override_icon_role(conv_book.book_id, tip_icon.icon_id, "Note")
                plan_c3_ov = pdf_layout.prepare_pdf_page_plan(conv_book, 3, "Page 4", "", "Original", use_text_layer=True)
                self.assertIn("> **Note: Editing the Workflow File's Path**", pdf_layout.assemble_regions_markdown(plan_c3_ov.regions))
                # 1-shot Vision Conventions verification updates unpinned icons, respects user overrides,
                # and sets conventions_vision_checked=True so Vision is never called twice.
                prof_v = pdf_profile.load_book_profile(conv_book.book_id)
                assert prof_v is not None
                for ic in prof_v.icons:
                    if ic.icon_id != tip_icon.icon_id:
                        ic.source = "recurring"
                prof_v.conventions_vision_checked = False
                pdf_profile.save_book_profile(prof_v)
                mock_conv_vlm = AsyncMock(return_value={1: "Tip", 2: "Warning"})
                with patch.object(pdf_profile, "llm_classify_conventions_page_async", mock_conv_vlm):
                    conv_cfg = config.LLMConfig(url="http://localhost:8080", model="test-vlm")
                    updated_prof = asyncio.run(
                        pdf_profile.maybe_verify_conventions_with_vision_async(
                            prof_v,
                            conv_bytes,
                            llm_config=conv_cfg,
                        )
                    )
                    self.assertTrue(updated_prof.conventions_vision_checked)
                    self.assertGreaterEqual(mock_conv_vlm.await_count, 1)
                    first_calls = mock_conv_vlm.await_count
                    # User-pinned tip_icon (overridden to "Note" above) must NOT be clobbered by Vision
                    pinned = next(ic for ic in updated_prof.icons if ic.icon_id == tip_icon.icon_id)
                    self.assertEqual(pinned.role, "Note")
                    self.assertEqual(pinned.source, "user")
                    # Calling a second time must be a zero-cost no-op (never hits Vision twice!)
                    asyncio.run(
                        pdf_profile.maybe_verify_conventions_with_vision_async(
                            updated_prof,
                            conv_bytes,
                            llm_config=conv_cfg,
                        )
                    )
                    self.assertEqual(mock_conv_vlm.await_count, first_calls)
                storage.delete_cached_book(conv_book.book_id)

                # Vision callout reconciliation:
                # 1. Plain + trailing duplicate blockquote (exact Page 90 O'Reilly bug) must promote blockquotes
                #    back into reading order and eliminate all duplicated text.
                dup_vision_md = (
                    "### Costs for Using Non-Linux Systems\n\n"
                    "If you are using the macOS or Windows Servers GitHub-provided environments and are on a "
                    "GitHub plan that you pay for, remember that they cost more to use per minute than the "
                    "corresponding Ubuntu systems. The multiplier is 2x for Windows and 10x for macOS.\n\n"
                    "While we've used the `ubuntu-latest` label in the jobs so far in the book, note that there are "
                    "similar *latest* options available for Windows and macOS.\n\n"
                    "### Support for Latest and Beta Images\n\n"
                    "In the context here, *latest* does not necessarily mean the most recent version from the "
                    "vendor. Rather, it is the most recent stable version supported by GitHub.\n\n"
                    "Also, beta images may not be supported by GitHub. They are as is.\n\n"
                    "> **Warning**\n>\n"
                    "> Costs for Using Non-Linux Systems\n>\n"
                    "> If you are using the macOS or Windows Servers GitHub-provided environments and are on a "
                    "GitHub plan that you pay for, remember that they cost more to use per minute than the "
                    "corresponding Ubuntu systems. The multiplier is 2x for Windows and 10x for macOS.\n\n"
                    "> **Note**\n>\n"
                    "> Support for Latest and Beta Images\n>\n"
                    "> In the context here, *latest* does not necessarily mean the most recent version from the "
                    "vendor. Rather, it is the most recent stable version supported by GitHub.\n>\n"
                    "> Also, beta images may not be supported by GitHub. They are as is."
                )
                reconciled_dup = pdf_layout.reconcile_vision_callouts(dup_vision_md)
                self.assertEqual(reconciled_dup.count("Costs for Using Non-Linux Systems"), 1)
                self.assertEqual(reconciled_dup.count("Support for Latest and Beta Images"), 1)
                self.assertLess(reconciled_dup.index("> **Warning**"), reconciled_dup.index("ubuntu-latest"))
                self.assertLess(reconciled_dup.index("ubuntu-latest"), reconciled_dup.index("> **Note**"))

                # 2. If Vision omits '>' completely for PDF-detected margin icons, wrap them in place with proper labels.
                plain_only_md = (
                    "### Costs for Using Non-Linux Systems\n\n"
                    "If you are using macOS or Windows runners on a paid plan, remember they cost more per minute "
                    "than Ubuntu runners.\n\n"
                    "While we've used `ubuntu-latest` so far, Windows and macOS have similar labels."
                )
                reconciled_wrap = pdf_layout.reconcile_vision_callouts(
                    plain_only_md,
                    [
                        (
                            "Warning",
                            "Costs for Using Non-Linux Systems",
                            "Costs for Using Non-Linux Systems If you are using macOS or Windows runners on a paid "
                            "plan, remember they cost more per minute than Ubuntu runners.",
                        )
                    ],
                )
                self.assertIn("> **Warning: Costs for Using Non-Linux Systems**", reconciled_wrap)
                self.assertEqual(reconciled_wrap.count("Costs for Using Non-Linux Systems"), 1)
                self.assertLess(reconciled_wrap.index("> **Warning:"), reconciled_wrap.index("ubuntu-latest"))

                # 3. If Vision mislabels a blue bird Note as "Warning:", enforce the PDF's ground-truth "Note" label!
                mislabeled_md = (
                    "> **Warning: Support for Latest and Beta Images**\n>\n"
                    "> In the context here, *latest* does not necessarily mean the most recent version from the vendor.\n>\n"
                    "> Also, beta images may not be supported by GitHub. They are as is."
                )
                reconciled_lbl = pdf_layout.reconcile_vision_callouts(
                    mislabeled_md,
                    [
                        (
                            "Note",
                            "Support for Latest and Beta Images",
                            "Support for Latest and Beta Images In the context here, latest does not necessarily "
                            "mean the most recent version from the vendor. Also, beta images may not be supported "
                            "by GitHub. They are as is.",
                        )
                    ],
                )
                self.assertIn("> **Note: Support for Latest and Beta Images**", reconciled_lbl)
                self.assertNotIn("Warning:", reconciled_lbl)

                # 4. Full Page 90 O'Reilly end-to-end: dark-header booktabs Table 5-1 + orange scorpion Warning + prose +
                # blue bird Note + "68 | Chapter 5: Runners" footer -> MUST route as hybrid-tables (sending ONLY the
                # cropped Table 5-1 JPEG to Vision, keeping Warning/Prose/Note 100% deterministic with exact labels!).
                doc_col = pymupdf.open()
                p_c0 = doc_col.new_page(width=504, height=666)
                p_c0.insert_text((60, 70), "Conventions Used in This Book", fontsize=15.0, fontname="hebo")
                p_c0.draw_rect(pymupdf.Rect(72, 130, 114, 172), color=(0.91, 0.43, 0.24), width=1.0)
                p_c0.draw_line((82, 140), (104, 162), color=(0.91, 0.43, 0.24), width=1.5)
                p_c0.insert_text((130, 148), "This element indicates a warning or caution.", fontsize=10.0, fontname="helv")

                # Add 8 body pages with recurring footer at y=570 so BookProfile statistically learns bottom_cutoff_frac!
                for _bp in range(8):
                    pb_m = doc_col.new_page(width=504, height=666)
                    pb_m.insert_text((60, 80), "Body prose explaining GitHub Actions workflow jobs and runners.", fontsize=10.0, fontname="helv")
                    pb_m.insert_text((72, 110), "name: CI", fontsize=9.0, fontname="cour")
                    pb_m.insert_text((72, 124), "runs-on: ubuntu-latest", fontsize=9.0, fontname="cour")
                    pb_m.draw_line((60, 556), (444, 556), color=(0.6, 0.6, 0.6), width=0.6)
                    pb_m.insert_text((60, 570), f"{60 + _bp}  |  Chapter 5: Runners", fontsize=8.5, fontname="helv")

                # Page 9 (index 9): Exact Page 90 layout (Table 5-1 + scorpion Warning + prose + blue bird Note + footer)
                p_c1 = doc_col.new_page(width=504, height=666)
                p_c1.insert_text((60, 48), "Table 5-1. Mapping of runner labels to OS environments", fontsize=9.0, fontname="heit")
                p_c1.draw_rect(pymupdf.Rect(60, 58, 444, 74), fill=(0.12, 0.12, 0.12))
                p_c1.insert_text((64, 70), "Environment", fontsize=8.5, fontname="hebo", color=(1, 1, 1))
                p_c1.insert_text((180, 70), "YAML label", fontsize=8.5, fontname="hebo", color=(1, 1, 1))
                p_c1.insert_text((320, 70), "Included software", fontsize=8.5, fontname="hebo", color=(1, 1, 1))
                for t_ri, (tc1, tc2, tc3) in enumerate((
                    ("Ubuntu 22.04", "ubuntu-latest", "ubuntu-22.04"),
                    ("macOS 12", "macos-12", "macOS-12"),
                    ("Windows Server 2022", "windows-latest", "Windows-2022"),
                )):
                    ty = 88 + t_ri * 16
                    p_c1.insert_text((64, ty), tc1, fontsize=8.5, fontname="helv")
                    p_c1.insert_text((180, ty), tc2, fontsize=8.5, fontname="cour")
                    p_c1.insert_text((320, ty), tc3, fontsize=8.5, fontname="helv")
                    p_c1.draw_line((60, ty + 4), (444, ty + 4), color=(0.75, 0.75, 0.75), width=0.5)
                p_c1.draw_rect(pymupdf.Rect(72, 160, 114, 202), color=(0.91, 0.43, 0.24), width=1.0)
                p_c1.draw_line((82, 170), (104, 192), color=(0.91, 0.43, 0.24), width=1.5)
                p_c1.insert_text((130, 172), "Costs for Using Non-Linux Systems", fontsize=10.0, fontname="hebo")
                p_c1.insert_text((130, 186), "If you are using macOS or Windows runners on a paid plan, costs are higher.", fontsize=9.5, fontname="helv")
                p_c1.insert_text((60, 236), "While we used ubuntu-latest so far, similar latest options exist for Windows.", fontsize=10.0, fontname="helv")
                p_c1.draw_rect(pymupdf.Rect(72, 272, 114, 314), color=(0.26, 0.34, 0.56), width=1.0)
                p_c1.draw_line((82, 282), (104, 304), color=(0.26, 0.34, 0.56), width=1.5)
                p_c1.insert_text((130, 284), "Support for Latest and Beta Images", fontsize=10.0, fontname="hebo")
                p_c1.insert_text((130, 298), "In the context here, latest means the most recent stable version supported.", fontsize=9.5, fontname="helv")
                p_c1.draw_line((60, 556), (444, 556), color=(0.6, 0.6, 0.6), width=0.6)
                p_c1.insert_text((60, 570), "68  |  Chapter 5: Runners", fontsize=8.5, fontname="helv")
                col_bytes = doc_col.tobytes()
                doc_col.close()
                col_book, _ = reader_parser.parse_book_bytes(col_bytes, "Learning GitHub Actions.pdf")
                col_prof = pdf_profile.load_book_profile(col_book.book_id)
                self.assertIsNotNone(col_prof)
                assert col_prof is not None
                self.assertIn("yaml", col_prof.primary_code_langs)
                self.assertLess(col_prof.even_margins.bottom_cutoff_frac, 0.86)
                self.assertLess(col_prof.odd_margins.bottom_cutoff_frac, 0.86)

                plan_p90 = pdf_layout.prepare_pdf_page_plan(col_book, 9, "Page 10", "", "Original", use_text_layer=True)
                self.assertEqual(plan_p90.mode, "direct-regions")
                self.assertEqual(plan_p90.table_crops, [])
                self.assertEqual(plan_p90.img_items, [])
                self.assertTrue(any("Chapter 5: Runners" in m for m in plan_p90.margin_lines))
                self.assertIsNotNone(plan_p90.clip_rect)
                assert plan_p90.clip_rect is not None
                self.assertLess(plan_p90.clip_rect.y1, 556.0)

                with patch.object(
                    reader_parser, "llm_parse_table_region_async", new_callable=AsyncMock
                ) as mock_tbl, patch.object(
                    reader_parser, "llm_parse_page_async", new_callable=AsyncMock
                ) as mock_full_vlm:
                    ch_p90 = asyncio.run(reader_parser.parse_pdf_page_async(col_book, 9, use_text_layer=True))
                    mock_tbl.assert_not_called()
                    mock_full_vlm.assert_not_called()
                    self.assertEqual(ch_p90.parse_source, "text")
                    self.assertIn("<table>", ch_p90.rendered_html)
                    self.assertIn("Environment", ch_p90.rendered_html)
                    self.assertIn("YAML label", ch_p90.rendered_html)
                    self.assertIn("Ubuntu 22.04", ch_p90.rendered_html)
                    self.assertIn("ubuntu-latest", ch_p90.rendered_html)
                    self.assertIn("Windows Server 2022", ch_p90.rendered_html)
                    self.assertIn("callout-warning", ch_p90.rendered_html)
                    self.assertIn("callout-note", ch_p90.rendered_html)
                    self.assertNotIn("Chapter 5: Runners", ch_p90.rendered_html)
                    # Warning stays on Costs, Note stays on Support (never cross-mislabeled!)
                    self.assertLess(ch_p90.rendered_html.index("callout-warning"), ch_p90.rendered_html.index("Costs"))
                    self.assertLess(ch_p90.rendered_html.index("callout-note"), ch_p90.rendered_html.index("Support"))

                stripped_v = pdf_layout.strip_vision_margin_lines(
                    "Chapter 5: Runners | 69\n\n---\n\nBody paragraph.\n\n---\n\n68 | Chapter 5: Runners",
                    plan_p90.margin_lines,
                )
                self.assertEqual(stripped_v, "Body paragraph.")
                storage.delete_cached_book(col_book.book_id)

                # 4b. Packt-style protruding-badge Note/Tip callout cards must NEVER be misdetected as tables
                # and must extract directly as styled callout blockquotes; GitHub [!TIP]/[!WARNING] alerts must normalize cleanly.
                doc_pk = pymupdf.open()
                p_pk = doc_pk.new_page(width=540, height=666)
                p_pk.insert_text((72, 50), "xvii", fontsize=9.5, fontname="helv")
                p_pk.insert_text((442, 50), "Preface", fontsize=9.5, fontname="heit")
                p_pk.draw_line((72, 57), (468, 57), color=(0, 0, 0), width=0.5)
                # Yellow Note card + accent border + protruding top badge
                p_pk.draw_rect(pymupdf.Rect(72, 74, 454, 115), fill=(1.0, 0.97, 0.88))
                p_pk.draw_rect(pymupdf.Rect(72, 74, 454, 115), color=(0.98, 0.75, 0.18), width=0.5)
                p_pk.draw_rect(pymupdf.Rect(88, 67, 118, 84), fill=(0.98, 0.75, 0.18))
                p_pk.insert_text((94, 78), "Note", fontsize=9.0, fontname="hebo", color=(1, 1, 1))
                p_pk.insert_text((91, 96), "Warnings or important notes appear like this.", fontsize=10.0, fontname="helv")
                # Green Tip card + accent border + protruding top badge
                p_pk.draw_rect(pymupdf.Rect(72, 127, 454, 168), fill=(0.91, 0.96, 0.91))
                p_pk.draw_rect(pymupdf.Rect(72, 127, 454, 168), color=(0.26, 0.63, 0.28), width=0.5)
                p_pk.draw_rect(pymupdf.Rect(88, 119, 113, 137), fill=(0.26, 0.63, 0.28))
                p_pk.insert_text((94, 131), "Tip", fontsize=9.0, fontname="hebo", color=(1, 1, 1))
                p_pk.insert_text((91, 149), "Tips and tricks appear like this.", fontsize=10.0, fontname="helv")
                p_pk.insert_text((72, 196), "Get in touch", fontsize=16.0, fontname="hebo")
                p_pk.insert_text((72, 214), "Feedback from our readers is always welcome.", fontsize=10.5, fontname="helv")
                pk_bytes = doc_pk.tobytes()
                doc_pk.close()
                pk_book, _ = reader_parser.parse_book_bytes(pk_bytes, "packt_conventions.pdf")
                plan_pk = pdf_layout.prepare_pdf_page_plan(pk_book, 0, "Page 1", "", "Original", use_text_layer=True)
                self.assertEqual(plan_pk.mode, "direct-regions")
                self.assertEqual(plan_pk.table_crops, [])
                self.assertEqual(plan_pk.img_items, [])
                ch_pk = asyncio.run(reader_parser.parse_pdf_page_async(pk_book, 0, use_text_layer=True))
                self.assertNotIn("<table", ch_pk.rendered_html)
                self.assertIn('class="callout-note"', ch_pk.rendered_html)
                self.assertIn('class="callout-tip"', ch_pk.rendered_html)
                pk_texts = [s.text for s in ch_pk.sentences]
                self.assertIn("Warnings or important notes appear like this.", pk_texts)
                self.assertIn("Tips and tricks appear like this.", pk_texts)
                storage.delete_cached_book(pk_book.book_id)

                gh_ch = reader_parser._build_chapter_from_markdown(
                    0,
                    "Alerts",
                    "> [!TIP]\n> Tips and tricks appear like this.\n\n> [!WARNING]\n>\n> Watch out!\n\n> **[!NOTE]** Keep this.",
                    [],
                )
                self.assertNotIn("[!TIP]", gh_ch.rendered_html)
                self.assertNotIn("[!WARNING]", gh_ch.rendered_html)
                self.assertNotIn("[!NOTE]", gh_ch.rendered_html)
                self.assertIn('class="callout-tip"', gh_ch.rendered_html)
                self.assertIn('class="callout-warning"', gh_ch.rendered_html)
                self.assertIn('class="callout-note"', gh_ch.rendered_html)
                gh_texts = [s.text for s in gh_ch.sentences]
                self.assertIn("Tip", gh_texts)
                self.assertIn("Warning", gh_texts)
                self.assertIn("Note", gh_texts)
                self.assertIn("Tips and tricks appear like this.", gh_texts)

                # 4c. Outlined vector section-opener title banner (e.g. cursive "Glossary" under a top horizontal rule)
                # must NOT be extracted as a Tier 2 figure picture above body text.
                doc_gl = pymupdf.open()
                p_gl = doc_gl.new_page(width=504, height=720)
                p_gl.draw_line((53.5, 76.5), (449.5, 76.5), color=(0.13, 0.12, 0.12), width=1.0)
                sh_gl = p_gl.new_shape()
                sh_gl.draw_rect(pymupdf.Rect(53.5, 89.0, 95.0, 125.0))
                sh_gl.draw_rect(pymupdf.Rect(98.0, 95.0, 140.0, 125.0))
                sh_gl.draw_rect(pymupdf.Rect(142.0, 95.0, 176.0, 125.0))
                sh_gl.finish(fill=(0.0, 0.68, 0.94), color=None)
                sh_gl.commit()
                p_gl.insert_text((53.5, 168.0), "50-percent rule  A statistical finding that fragmentation may lose space.", fontsize=8.5, fontname="helv")
                p_gl.insert_text((53.5, 184.0), "absolute code  Code with bindings to absolute memory addresses.", fontsize=8.5, fontname="helv")
                p_gl.insert_text((434.5, 686.0), "G-1", fontsize=9.0, fontname="hebo")
                # Page 2: Section-prefixed running header ("G-4  Glossary") must be stripped AND clipped out of clip_rect!
                p_gl2 = doc_gl.new_page(width=504, height=720)
                p_gl2.insert_text((53.5, 58.0), "G-4", fontsize=9.0, fontname="hebo")
                p_gl2.insert_text((88.0, 58.0), "Glossary", fontsize=10.0, fontname="hebo")
                p_gl2.insert_text((53.5, 82.0), "binder  In Android RPC, a framework for developing object-oriented OS services.", fontsize=8.5, fontname="helv")
                p_gl2.insert_text((53.5, 96.0), "bind  Tie together a symbolic address to a relocatable address.", fontsize=8.5, fontname="helv")
                gl_bytes = doc_gl.tobytes()
                doc_gl.close()
                gl_book, _ = reader_parser.parse_book_bytes(gl_bytes, "glossary_opener.pdf")
                plan_gl = pdf_layout.prepare_pdf_page_plan(gl_book, 0, "Page 1", "Glossary", "Original", use_text_layer=True)
                self.assertEqual(plan_gl.img_items, [])
                self.assertIn("G-1", plan_gl.margin_lines)
                plan_gl2 = pdf_layout.prepare_pdf_page_plan(gl_book, 1, "Page 2", "Glossary", "Original", use_text_layer=True)
                self.assertTrue(any("G-4" in m and "Glossary" in m for m in plan_gl2.margin_lines))
                self.assertIsNotNone(plan_gl2.clip_rect)
                assert plan_gl2.clip_rect is not None
                self.assertGreater(plan_gl2.clip_rect.y0, 60.0)
                storage.delete_cached_book(gl_book.book_id)

                # 5. Structural + book-prior code language detection (pdf_code + untagged/mis-tagged Vision fences)
                gha_yaml = [
                    "# Basic workflow",
                    "name: CI",
                    "on:",
                    "  push:",
                    "    branches: [ main ]",
                    "jobs:",
                    "  build:",
                    "    runs-on: ubuntu-latest",
                    "    steps:",
                    "      - uses: actions/checkout@v4",
                    "      - name: Run checks",
                    "        run: |",
                    '          echo "Ref is ${{ github.ref }}"; ls -la',
                    "          pytest -q",
                ]
                self.assertEqual(pdf_code.detect_code_language(gha_yaml), "yaml")
                self.assertEqual(pdf_code.detect_code_language(gha_yaml, hint="python"), "yaml")
                self.assertEqual(pdf_code.detect_code_language(gha_yaml, hint="bash"), "yaml")
                self.assertEqual(pdf_code.detect_code_language(gha_yaml, hint="yml"), "yaml")
                self.assertEqual(
                    pdf_code.detect_code_language([
                        "FROM python:3.11-slim",
                        "WORKDIR /app",
                        "COPY . .",
                        "RUN pip install -r requirements.txt",
                        'CMD ["python", "app.py"]',
                    ]),
                    "dockerfile",
                )
                # JSON (complete and page-split continuation) vs Python dict literals vs prompt templates
                self.assertEqual(
                    pdf_code.detect_code_language([
                        "{",
                        '  "interface": "GigabitEthernet0/1",',
                        '  "subnet_mask": null,',
                        '  "mtu": 1500',
                        "}",
                    ]),
                    "json",
                )
                self.assertEqual(
                    pdf_code.detect_code_language([
                        '  "subnet_mask": null,',
                        '  "mac_address": "0000.0c07.ac01",',
                        '  "mtu": 1500',
                        "}",
                    ]),
                    "json",
                )
                self.assertEqual(
                    pdf_code.detect_code_language([
                        "INTERFACE_SCHEMA = {",
                        '    "type": "object",',
                        '    "properties": {',
                        '        "interface": {"type": "string"},',
                        '        "mtu": {"type": ["integer", "null"]}',
                        "    },",
                    ]),
                    "python",
                )
                self.assertEqual(
                    pdf_code.detect_code_language(
                        [
                            '        "ip_address",',
                            '        "mtu"',
                            "    ],",
                            '    "additionalProperties": False',
                            "}",
                        ],
                        book_langs=("python",),
                    ),
                    "python",
                )
                self.assertEqual(
                    pdf_code.detect_code_language([
                        "ROLE:",
                        "You are a Network Operations Center analyst triaging network alerts.",
                        "",
                        "CONTEXT:",
                        "Use only the alert text and provided device context.",
                    ]),
                    "",
                )
                self.assertEqual(
                    pdf_code.detect_code_language([
                        "RACE Prompt Engineering Workshop",
                        "============================================================",
                        "",
                        "Framework:",
                        "  R - Role",
                        "  A - Anchors",
                        "",
                        "Goal:",
                        "  Show why vague prompts fail for network automation use cases.",
                    ]),
                    "",
                )
                self.assertEqual(
                    pdf_code.detect_code_language([
                        "schema_review:",
                        '  object_name: "bgp_summary"',
                        "  required_fields:",
                        "    - device",
                        "    - total_peers",
                    ]),
                    "yaml",
                )
                self.assertEqual(
                    pdf_code.detect_code_language([
                        "import React from 'react';",
                        "const App = () => console.log('hi');",
                    ]),
                    "javascript",
                )
                self.assertEqual(
                    pdf_code.detect_code_language([
                        "interface User { id: number; name: string; }",
                        "const load = (id: number): Promise<User> => fetch('/u/' + id);",
                    ], hint="javascript"),
                    "typescript",
                )
                self.assertEqual(
                    pdf_code.detect_code_language([
                        "package main",
                        'import "fmt"',
                        "func main() {",
                        "    x := 42",
                        "    fmt.Println(x)",
                        "}",
                    ]),
                    "go",
                )
                self.assertEqual(
                    pdf_code.detect_code_language([
                        "fn main() {",
                        "    let mut v = vec![1, 2, 3];",
                        '    println!("{:?}", v);',
                        "}",
                    ]),
                    "rust",
                )
                self.assertEqual(
                    pdf_code.detect_code_language([
                        "#include <iostream>",
                        "int main() { std::cout << 1 << std::endl; }",
                    ], hint="c"),
                    "cpp",
                )
                self.assertEqual(pdf_code.detect_code_language(['{"name": "ci", "on": ["push"]}']), "json")
                self.assertEqual(pdf_code.detect_code_language(["SELECT id, name FROM runners WHERE os = 'ubuntu' ORDER BY id;"]), "sql")
                self.assertEqual(pdf_code.detect_code_language(["Get-ChildItem -Path C:\\Logs | Where-Object { $_.Length -gt 100 }"]), "powershell")
                self.assertEqual(pdf_code.detect_code_language(['[tool.ruff]', 'line-length = 120', 'select = ["E", "F"]']), "toml")
                self.assertEqual(pdf_code.detect_code_language(['resource "aws_s3_bucket" "logs" {', '  bucket = "demo"', '}']), "hcl")
                self.assertEqual(pdf_code.detect_code_language(["diff --git a/a.py b/a.py", "--- a/a.py", "+++ b/a.py", "@@ -1,2 +1,2 @@"]), "diff")
                self.assertEqual(pdf_code.detect_code_language(["--snip--"]), "")
                # Untagged fenced block in Markdown gets auto-tagged cleanly without server-side Pygments bloat
                ch_untagged = reader_parser._build_chapter_from_markdown(
                    0, "Code", "```\n" + "\n".join(gha_yaml) + "\n```", []
                )
                self.assertIn('data-lang="yaml"', ch_untagged.rendered_html)
                self.assertNotIn("codehilite", ch_untagged.rendered_html)

                # Without a Conventions page, left-margin icons still fall back by accent color (blue=Note, orange=Warning)
                doc_noconv = pymupdf.open()
                pnc = doc_noconv.new_page(width=612, height=792)
                pnc.insert_text((72, 80), "Body paragraph describing socket timeouts in network daemons.", fontsize=10.5, fontname="helv")
                _draw_blue_bird(pnc, 116)
                pnc.insert_text((138, 126), "Editing the Workflow File's Path", fontsize=10.0, fontname="hebo")
                pnc.insert_text((138, 141), "Socket keepalive intervals default to two hours on most Linux kernels.", fontsize=10.0, fontname="helv")
                pnc.insert_text((72, 185), "Configure explicit read deadlines before accepting untrusted peers.", fontsize=10.5, fontname="helv")
                pnc.insert_image(pymupdf.Rect(72, 215, 118, 261), pixmap=scorp_pix)
                pnc.insert_text((138, 229), "Leaving read timeouts unset allows slowloris clients to exhaust workers.", fontsize=10.0, fontname="helv")
                noconv_bytes = doc_noconv.tobytes()
                doc_noconv.close()
                noconv_book, _ = reader_parser.parse_book_bytes(noconv_bytes, "noconv_book.pdf")
                plan_nc = pdf_layout.prepare_pdf_page_plan(noconv_book, 0, "Page 1", "", "Original", use_text_layer=True)
                self.assertEqual(plan_nc.img_items, [])
                self.assertEqual(plan_nc.mode, "direct-regions")
                h_nc = pdf_layout.assemble_regions_markdown(plan_nc.regions)
                self.assertIn("> **Note: Editing the Workflow File's Path**\n>\n> Socket keepalive", h_nc)
                self.assertIn("> **Warning**", h_nc)
                storage.delete_cached_book(noconv_book.book_id)

                storage.delete_cached_book(qr_book.book_id)

                # Separate syntax-colored code spans with horizontal gaps (no literal space char) must preserve spaces
                doc_gap = pymupdf.open()
                pgap = doc_gap.new_page(width=612, height=792)
                pgap.insert_text((72, 90), "The helper function parses tool calls cleanly before dispatch.", fontsize=10.5, fontname="helv")
                pgap.insert_text((80, 120), "if", fontsize=9.0, fontname="cour", color=(0.5, 0.1, 0.6))
                pgap.insert_text((96, 120), "tool_name", fontsize=9.0, fontname="cour", color=(0.1, 0.1, 0.1))
                pgap.insert_text((150, 120), "in", fontsize=9.0, fontname="cour", color=(0.5, 0.1, 0.6))
                pgap.insert_text((166, 120), "self.tools_map:", fontsize=9.0, fontname="cour", color=(0.7, 0.4, 0.1))
                pgap.insert_text((80, 136), "return", fontsize=9.0, fontname="cour", color=(0.5, 0.1, 0.6))
                pgap.insert_text((118, 136), "None", fontsize=9.0, fontname="cour", color=(0.1, 0.5, 0.7))
                gap_prof = pdf_profile.BookProfile(book_id="gap", page_count=1)
                gap_regs = pdf_layout._extract_page_regions(pgap, 0, gap_prof, [], pdf_profile.get_clean_text_dict(pgap), [], [], [], [])
                doc_gap.close()
                self.assertIsNotNone(gap_regs)
                assert gap_regs is not None
                hybrid_gap = pdf_layout.assemble_regions_markdown(gap_regs)
                self.assertIn("if tool_name in self.tools_map:", hybrid_gap)
                self.assertIn("return None", hybrid_gap)
                self.assertNotIn("inself", hybrid_gap)
                self.assertNotIn("returnNone", hybrid_gap)

                # Hidden PDF index anchors (tiny size, invisible render_mode=3, or white-on-white) must be stripped
                # while visible white text on a dark terminal banner is preserved.
                doc_hid = pymupdf.open()
                phid = doc_hid.new_page(width=612, height=792)
                phid.insert_text((72, 90), "A tool result ", fontsize=10.5, fontname="helv")
                phid.insert_text((135, 90), "idx_8b961f99", fontsize=1.0, fontname="helv", color=(1, 1, 1))
                phid.insert_text((136, 90), "idx_invis123", fontsize=10.0, fontname="helv", render_mode=3)
                phid.insert_text((136, 90), "idx_white999", fontsize=10.0, fontname="helv", color=(1, 1, 1))
                phid.insert_text((136, 90), "is only useful if the model can inspect it cleanly.", fontsize=10.5, fontname="helv")
                phid.draw_rect(pymupdf.Rect(72, 120, 480, 140), fill=(0.15, 0.16, 0.22))
                phid.insert_text((82, 134), "python3 examples/tool_loop.py", fontsize=9.0, fontname="cour", color=(1, 1, 1))
                hid_prof = pdf_profile.BookProfile(book_id="hid", page_count=1)
                hid_regs = pdf_layout._extract_page_regions(
                    phid, 0, hid_prof, phid.get_drawings(), pdf_profile.get_clean_text_dict(phid), [], [], [], []
                )
                doc_hid.close()
                self.assertIsNotNone(hid_regs)
                assert hid_regs is not None
                hybrid_hid = pdf_layout.assemble_regions_markdown(hid_regs)
                self.assertIn("A tool result is only useful", hybrid_hid)
                self.assertNotIn("idx_8b961f99", hybrid_hid)
                self.assertNotIn("idx_invis123", hybrid_hid)
                self.assertNotIn("idx_white999", hybrid_hid)
                self.assertIn("python3 examples/tool_loop.py", hybrid_hid)

                storage.delete_cached_book(book.book_id)

    def test_tables_skipped_in_tts_grouped_colspan_and_lettered_subitems(self) -> None:
        """Tables must be skipped by TTS, merge grouped empty th headers via colspan, and split a./b./c./d. items."""
        md = (
            "8.27 Consider the following snapshot of a system:\n\n"
            "| | *Allocation* | | | | *Max* | | | |\n"
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- |\n"
            "| | *A* | *B* | *C* | *D* | *A* | *B* | *C* | *D* |\n"
            "| $T_0$ | 1 | 2 | 0 | 2 | 4 | 3 | 1 | 6 |\n"
            "| $T_1$ | 0 | 1 | 1 | 2 | 2 | 4 | 2 | 4 |\n\n"
            "Using the banker's algorithm, determine whether each state is safe.\n\n"
            "a. $Available = (2,2,2,3)$\n"
            "b. $Available = (4,4,1,1)$\n"
            "c. $Available = (3,0,1,4)$\n"
            "d. $Available = (1,5,2,2)$\n"
        )
        ch = reader_parser._build_chapter_from_markdown(0, "Page 448", md, [])

        # 1. Table cells must NOT produce TTS sentences or clickable .w spans
        all_spoken = " ".join(s.text for s in ch.sentences)
        self.assertIn("Consider the following snapshot", all_spoken)
        self.assertIn("banker's algorithm", all_spoken)
        self.assertNotIn("Allocation", all_spoken)
        self.assertNotIn("Max", all_spoken)
        self.assertNotIn("1 2 0 2", all_spoken)

        # 2. Grouped headers collapse empty trailing th cells into colspan="4" and wrap table in .table-wrap
        self.assertIn('<div class="table-wrap">', ch.rendered_html)
        self.assertIn('colspan="4"', ch.rendered_html)
        self.assertIn('class="table-subheader"', ch.rendered_html)

        # 3. Lettered items a./b./c./d. render as separate paragraphs instead of one collapsed line
        from bs4 import BeautifulSoup
        soup = BeautifulSoup(ch.rendered_html, "html.parser")
        p_texts = [p.get_text(" ", strip=True) for p in soup.find_all("p")]
        self.assertTrue(any(t.startswith("a.") and "b." not in t for t in p_texts))
        self.assertTrue(any(t.startswith("b.") and "c." not in t for t in p_texts))
        self.assertTrue(any(t.startswith("c.") and "d." not in t for t in p_texts))
        self.assertTrue(any(t.startswith("d.") for t in p_texts))

    def test_parse_source_tracking_and_badge_rendering(self) -> None:
        """Verify Chapter.parse_source round-trips, records parser/model, and renders cleanly without polluting rendered_html."""
        import routes

        # Chapter with empty parse_source omits badge cleanly
        untagged = Chapter.from_dict({"chapter_id": 0, "title": "Page 1", "rendered_html": '<h1 class="reader-chapter-title">Page 1</h1><p>Hi</p>'})
        self.assertEqual(untagged.parse_source, "")
        self.assertNotIn("parse-source-badge", routes.render_chapter_html(untagged))

        # Vision region helpers pass max_tokens cleanly through post_vision_completion_async
        local_cfg = config.LLMConfig(url="http://localhost:8080")
        with patch.object(llm, "post_chat_completion_async", new_callable=AsyncMock, return_value="| A | B |\n| --- | --- |\n| 1 | 2 |") as mock_post:
            tbl_md = asyncio.run(llm.llm_parse_table_region_async(b"\xff\xd8\xff\xd9", llm_config=local_cfg))
            self.assertIn("| A | B |", tbl_md)
            self.assertEqual(mock_post.call_args.args[0]["max_tokens"], 2048)
        with patch.object(llm, "post_chat_completion_async", new_callable=AsyncMock, return_value="1|Note\n2|Warning") as mock_post2:
            roles = asyncio.run(llm.llm_classify_conventions_page_async(b"\xff\xd8\xff\xd9", ["Icon 1", "Icon 2"], llm_config=local_cfg))
            self.assertEqual(roles, {1: "Note", 2: "Warning"})
            self.assertEqual(mock_post2.call_args.args[0]["max_tokens"], 256)

        # Direct text + Vision model badges render inside h1.reader-chapter-title without mutating chapter.rendered_html
        ch_text = Chapter(chapter_id=0, title="Page 1", rendered_html='<h1 class="reader-chapter-title">Page 1</h1><p>Hello</p>', parse_source="text")
        roundtrip_text = Chapter.from_dict(ch_text.to_dict())
        self.assertEqual(roundtrip_text.parse_source, "text")
        html_text = routes.render_chapter_html(roundtrip_text)
        self.assertIn("parse-source-local", html_text)
        self.assertIn("Direct Text", html_text)
        self.assertNotIn("parse-source-badge", roundtrip_text.rendered_html)

        ch_vlm = Chapter(chapter_id=1, title="Page 2", rendered_html='<h1 class="reader-chapter-title">Page 2</h1><p>Fig</p>', parse_source="vision:qwen4-35b")
        html_vlm = routes.render_chapter_html(ch_vlm)
        self.assertIn("parse-source-llm", html_vlm)
        self.assertIn("Vision · qwen4-35b", html_vlm)
        self.assertNotIn("parse-source-badge", ch_vlm.rendered_html)

    def test_cache_compaction_llm_validation_queue_tts_and_reparse(self) -> None:
        """Regression suite covering cache compaction, language isolation, LLM validation, queue cancellation, TTS keys, and re-parse."""
        import pymupdf

        import llm as reader_llm
        import tts as reader_tts
        from reader_ui.parse_queue import ParseQueueMixin

        # 1. Concurrent-tab compaction must merge ALL 48 pages instead of dropping half
        bid = "c" * 64
        with tempfile.TemporaryDirectory() as tmpdir:
            with patch.object(storage, "CACHE_BOOKS_DIR", pathlib.Path(tmpdir) / "books"):
                def _make_blank_book() -> Book:
                    return Book(
                        book_id=bid,
                        title="Concurrent Book",
                        source_format="pdf",
                        chapters=[Chapter(chapter_id=i, title=f"Page {i + 1}", is_parsed=False) for i in range(50)],
                    )

                tab_a = _make_blank_book()
                tab_b = _make_blank_book()
                storage.save_cached_book(tab_a, target_language="Original")
                for i in range(48):
                    target = tab_a if i % 2 == 0 else tab_b
                    target.chapters[i] = Chapter(
                        chapter_id=i,
                        title=f"Page {i + 1}",
                        sentences=[Sentence(sentence_id=0, text=f"Text on page {i + 1}.", w0=0, word_count=4)],
                        is_parsed=True,
                        rendered_html=f"<p>Text on page {i + 1}.</p>",
                    )
                    storage.save_cached_chapter(target, i, target_language="Original")

                reloaded = storage.load_cached_book(bid, target_language="Original")
                self.assertIsNotNone(reloaded)
                assert reloaded is not None
                self.assertEqual(sum(1 for c in reloaded.chapters if c.is_parsed), 48)

                # 2. Language isolation: opening cached Original PDF in Spanish must NOT leak Original pages
                es_book = storage.load_cached_book_or_default(bid, target_language="Spanish")
                self.assertIsNotNone(es_book)
                assert es_book is not None
                self.assertEqual(len(es_book.chapters), 50)
                self.assertEqual(sum(1 for c in es_book.chapters if c.is_parsed), 0)
                storage.delete_cached_book(bid)

        # 3. LLM response validation: reject finish_reason="length" & empty content, retry transient 503
        class _Resp:
            def __init__(self, status: int, data: dict):
                self.status_code = status
                self.is_error = status >= 400
                self.is_success = status < 400
                self.text = str(data)
                self._data = data

            def json(self) -> dict:
                return self._data

        class _SeqClient:
            def __init__(self, responses):
                self._resps = list(responses)
                self.calls = 0

            async def post(self, *args, **kwargs):
                self.calls += 1
                return self._resps.pop(0)

        with patch.object(reader_llm.asyncio, "sleep", new_callable=AsyncMock):
            # Truncated (finish_reason=length) rejected
            trunc_client = _SeqClient([
                _Resp(200, {"choices": [{"finish_reason": "length", "message": {"content": "Partial..."}}]})
                for _ in range(3)
            ])
            local_cfg = config.LLMConfig(url="http://localhost:8080")
            with patch.object(reader_llm, "_get_http_client", return_value=trunc_client):
                with self.assertRaises(RuntimeError) as ctx:
                    asyncio.run(reader_llm.post_chat_completion_async({"messages": []}, llm_config=local_cfg, max_retries=1))
                self.assertIn("truncated", str(ctx.exception).lower())

            # Empty response rejected
            empty_client = _SeqClient([
                _Resp(200, {"choices": [{"finish_reason": "stop", "message": {"content": "   "}}]})
                for _ in range(3)
            ])
            with patch.object(reader_llm, "_get_http_client", return_value=empty_client):
                with self.assertRaises(RuntimeError) as ctx2:
                    asyncio.run(reader_llm.post_chat_completion_async({"messages": []}, llm_config=local_cfg, max_retries=1))
                self.assertIn("empty", str(ctx2.exception).lower())

            # Transient 503 retries and succeeds
            retry_client = _SeqClient([
                _Resp(503, {"error": "overloaded"}),
                _Resp(200, {"choices": [{"finish_reason": "stop", "message": {"content": "Recovered OK"}}]}),
            ])
            with patch.object(reader_llm, "_get_http_client", return_value=retry_client):
                out = asyncio.run(reader_llm.post_chat_completion_async({"messages": []}, llm_config=local_cfg, max_retries=2))
                self.assertEqual(out, "Recovered OK")
                self.assertEqual(retry_client.calls, 2)

        # 4. Background queue rapid pause/resume must clear workers cancelled before coroutine start
        class _DummyQueue(ParseQueueMixin):
            def __init__(self):
                self.state = type("S", (), {"chapter_idx": 0})()
                self.pending_pages: set[int] = set()
                self.active_workers: dict[int, asyncio.Task] = {}
                self.page_waiters: dict[int, list] = {}
                self.force_vision_pages: set[int] = set()

        async def _test_preempt_race() -> None:
            q = _DummyQueue()

            async def _never_started():
                await asyncio.sleep(10)

            # Create tasks and immediately preempt BEFORE event loop steps them
            q.active_workers[0] = asyncio.create_task(_never_started())
            q.active_workers[1] = asyncio.create_task(_never_started())
            await q._preempt_background_pages()
            self.assertEqual(q.active_workers, {})
            self.assertEqual(q.pending_pages, {0, 1})

        asyncio.run(_test_preempt_race())

        # 5. TTS make_cache_key must include w0 so re-parsed shifted word offsets never collide
        k1 = reader_tts.make_cache_key("book1", 0, 2, "alba", "Hello world.", w0=10)
        k2 = reader_tts.make_cache_key("book1", 0, 2, "alba", "Hello world.", w0=18)
        self.assertNotEqual(k1, k2)

        # 6 & 7. Re-parse Force Vision on TOC page & restoring missing source.pdf on re-upload
        doc = pymupdf.open()
        p_toc = doc.new_page(width=612, height=792)
        p_toc.insert_text((72, 80), "Table of Contents", fontsize=16, fontname="hebo")
        for idx_row in range(1, 8):
            p_toc.insert_text((72, 110 + idx_row * 22), f"Chapter {idx_row} Overview .............................. {idx_row * 10}", fontsize=10, fontname="helv")
        for _ in range(3):
            pb = doc.new_page(width=612, height=792)
            pb.insert_text((72, 100), "Body page prose content for testing PDF source restoration.", fontsize=10.5, fontname="helv")
        pdf_bytes = doc.tobytes()
        doc.close()

        with tempfile.TemporaryDirectory() as tmpdir2:
            with patch.object(storage, "CACHE_BOOKS_DIR", pathlib.Path(tmpdir2) / "books"):
                book, from_cache = reader_parser.parse_book_bytes(pdf_bytes, "toc_restore.pdf")
                self.assertFalse(from_cache)
                # Direct TOC when use_text_layer=True
                plan_direct = pdf_layout.prepare_pdf_page_plan(book, 0, "Page 1", "Contents", "Original", use_text_layer=True)
                self.assertEqual(plan_direct.mode, "direct-toc")
                self.assertIsNotNone(plan_direct.direct_chapter)
                self.assertIsNone(plan_direct.page_jpg)
                # Forced Vision when use_text_layer=False must route TOC to Vision ("vision-toc" + page_jpg)
                plan_vis = pdf_layout.prepare_pdf_page_plan(book, 0, "Page 1", "Contents", "Original", use_text_layer=False)
                self.assertEqual(plan_vis.mode, "vision-toc")
                self.assertIsNone(plan_vis.direct_chapter)
                self.assertIsNotNone(plan_vis.page_jpg)

                # Delete source.pdf, then re-upload same PDF -> must restore source.pdf on disk
                src_pdf = storage.book_source_pdf_path(book.book_id)
                self.assertTrue(src_pdf.exists())
                src_pdf.unlink()
                self.assertFalse(src_pdf.exists())
                book2, from_cache2 = reader_parser.parse_book_bytes(pdf_bytes, "toc_restore.pdf")
                self.assertTrue(from_cache2)
                self.assertEqual(book2.book_id, book.book_id)
                self.assertTrue(src_pdf.exists())
                storage.delete_cached_book(book.book_id)


if __name__ == "__main__":
    unittest.main()
