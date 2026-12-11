"""Unit tests for minReader core models, parser, caching, and TTS text rules."""

from __future__ import annotations

import pathlib
import tempfile
import unittest
from unittest.mock import patch

import pymupdf
from ebooklib import epub

import parser as reader_parser
from models import Book, Chapter, MediaItem, Sentence, Word
from tts import _SPACED_DASH_RE, _prepare_spoken_text


class TestCore(unittest.TestCase):
    def test_book_serialization_roundtrip_excludes_pdf_bytes(self) -> None:
        media = MediaItem(
            media_id="abc-img0",
            mime_type="image/png",
            data=b"\x89PNG\r\n\x1a\nfake",
            alt="Figure 1",
        )
        word = Word(word_id=0, sentence_id=0, text="Hello")
        sent = Sentence(sentence_id=0, chapter_id=0, text="Hello", words=[word], paragraph_index=0)
        ch = Chapter(
            chapter_id=0,
            title="Page 1",
            sentences=[sent],
            is_parsed=True,
            group_title="Chapter 1",
            rendered_html='<p><span class="w" id="w0-0">Hello</span></p>',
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

        restored = Book.from_dict(serialized)
        self.assertEqual(restored.book_id, "deadbeef")
        self.assertIsNone(restored.pdf_bytes)
        self.assertEqual(restored.chapters[0].group_title, "Chapter 1")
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

            with patch.object(reader_parser, "CACHE_BOOKS_DIR", cache_dir):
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
                alt="Diagram",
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

            with patch.object(reader_parser, "CACHE_BOOKS_DIR", books_dir):
                orig_path = reader_parser.save_cached_book(book, target_language="Original")
                en_path = reader_parser.save_cached_book(book, target_language="English")

                self.assertEqual(orig_path, books_dir / "sha256test" / "original.json")
                self.assertEqual(en_path, books_dir / "sha256test" / "english.json")
                self.assertTrue((books_dir / "sha256test" / "media" / "book1-p1-img0.png").exists())
                # Book JSON should reference the external file, not embed base64 bytes.
                self.assertNotIn("data_b64", orig_path.read_text(encoding="utf-8"))

                loaded = reader_parser.load_cached_book("sha256test", target_language="English")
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

            with patch.object(reader_parser, "CACHE_BOOKS_DIR", books_dir):
                book, from_cache = reader_parser.parse_book_bytes(pdf_bytes, "test.pdf")
                self.assertFalse(from_cache)
                src_pdf = reader_parser.book_source_pdf_path(book.book_id)
                self.assertTrue(src_pdf.exists())
                self.assertTrue((books_dir / book.book_id / "meta.json").exists())

                # Reopening partial PDF from cache keeps pdf_bytes out of RAM and reads source.pdf on demand.
                reopened = reader_parser.load_cached_book(book.book_id)
                self.assertIsNotNone(reopened)
                self.assertIsNone(reopened.pdf_bytes)
                self.assertTrue(reader_parser.has_pdf_source(reopened))

                # Library listing reports parsed progress cleanly.
                listed = reader_parser.list_cached_books()
                self.assertEqual(len(listed), 1)
                self.assertEqual(listed[0]["parsed_chapters"], 0)
                self.assertEqual(listed[0]["total_chapters"], 2)

                # Even once 100% parsed, source.pdf is kept for original PDF side-by-side preview.
                for ch in book.chapters:
                    ch.is_parsed = True
                reader_parser.save_cached_book(book)
                self.assertTrue(src_pdf.exists())
                self.assertIsNotNone(reader_parser.render_pdf_page_image(book.book_id, 0, dpi=72))
                self.assertEqual(reader_parser.list_cached_books()[0]["parsed_chapters"], 2)

                # Deleting cancels pending debounced saves and removes the folder.
                reader_parser.schedule_save_cached_book(book, delay=10.0)
                reader_parser.delete_cached_book(book.book_id)
                self.assertFalse((books_dir / book.book_id).exists())
                self.assertEqual(reader_parser.list_cached_books(), [])

    def test_toc_lines_and_nested_list_word_wrapping(self) -> None:
        md = (
            "## 4 WORKING WITH LISTS 49\n\n"
            "Looping Through an Entire List — 49\n"
            "  A Closer Look at Looping . . . 50\n"
            "  Doing More Work Within a for Loop. . . 51\n"
            "Avoiding Indentation Errors .... 53\n"
        )
        ch = reader_parser._build_chapter_from_markdown(0, "Page 13", md, [])
        texts = [s.text for s in ch.sentences]
        self.assertEqual(
            texts,
            [
                "4 WORKING WITH LISTS 49",
                "Looping Through an Entire List 49",
                "A Closer Look at Looping 50",
                "Doing More Work Within a for Loop 51",
                "Avoiding Indentation Errors 53",
            ],
        )
        self.assertIn('class="reader-toc"', ch.rendered_html)
        self.assertIn('class="toc-leader"', ch.rendered_html)
        self.assertIn('class="toc-page"', ch.rendered_html)
        self.assertNotIn(". . .", ch.rendered_html)
        self.assertIn('<span class="w" id="w0-5">Looping</span>', ch.rendered_html)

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
            reader_parser._strip_thinking("<think>Thinking Process:\n1. Step</think>\n\n**Output** is the reply."),
            "**Output** is the reply.",
        )
        self.assertEqual(
            reader_parser._strip_thinking("Thinking Process:\n1. Analyze\n</think>\nFinal definition."),
            "Final definition.",
        )
        self.assertEqual(
            reader_parser._strip_thinking("<|channel>thought\nScratchpad<channel|>\nDirect answer."),
            "Direct answer.",
        )
        self.assertEqual(
            reader_parser._strip_thinking("Plain answer without tags."),
            "Plain answer without tags.",
        )


if __name__ == "__main__":
    unittest.main()
