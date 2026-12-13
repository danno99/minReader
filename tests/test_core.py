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
import llm
import parser as reader_parser
import storage
import structured_pages
from models import Book, Chapter, MediaItem, Sentence
from reader_ui.annotations import highlight_snippet
from reader_ui.library import compute_book_display, filter_and_sort_books
from tts import _SPACED_DASH_RE, _prepare_spoken_text


class TestCore(unittest.TestCase):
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

        serialized = book.to_dict()
        self.assertNotIn("pdf_bytes", serialized)
        self.assertEqual(serialized["chapters"][0]["sentences"], ["Hello world"])

        restored = Book.from_dict(serialized)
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
                storage.schedule_save_cached_book(book, delay=10.0)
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
                storage.save_annotations(book.book_id, notes)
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
            out_path = pathlib.Path(tmpdir) / "exported.epub"
            out_path.write_bytes(epub_bytes)
            with patch.object(storage, "CACHE_BOOKS_DIR", pathlib.Path(tmpdir) / "books"):
                reparsed = reader_parser.parse_epub(out_path)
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


if __name__ == "__main__":
    unittest.main()
