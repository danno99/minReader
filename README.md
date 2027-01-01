# minReader

A minimal, distraction-free, 100% Python **PDF & EPUB read-along web app** powered by [**Kyutai Pocket TTS**](https://github.com/kyutai-labs/pocket-tts) and any **OpenAI-compatible Multimodal LLM API** (supporting both **vision** and **chat**).

- **EPUBs** work completely offline with zero external services.
- **PDFs & "Explain This" lookups** connect to any OpenAI-compatible `/v1/chat/completions` endpoint (a local [**llama.cpp**](https://github.com/ggml-org/llama.cpp) server, `llama-server` router, Gemini, OpenRouter, Groq, etc.).

![minReader reading view with 60fps word highlight, syntax-highlighted code, callout card, collapsible TOC, and Pocket TTS bar](docs/screenshot-reader.png)

<details>
<summary><strong>More screenshots: Side-by-Side Original PDF + Notes &amp; Bookshelf Library</strong></summary>

<br>

**Side-by-Side Original PDF Preview, Inline Notes & Minimized TTS Pill**

![minReader side-by-side original PDF preview with bookmarks, highlights, inline notes, and minimized TTS pill](docs/screenshot-pdf-preview.png)

**Bookshelf Library with Search, Filter & Sort**

![minReader Library view with cover thumbnails, search, status filter, and progress bars](docs/screenshot-library.png)

</details>

---

## Features

- **60fps Read-Along, Seeking & Dyslexia-Friendly Assist:** Smooth `requestAnimationFrame` tracking (0% idle CPU) with **9 switchable Read-Along styles** in **Aa → Assist** (*Paragraph Reveal*, *Sentence Reveal*, *Focus Spotlight*, *Spotlight + Reveal*, *Line Ruler*, *Sentence + Word*, *Word Highlight*, *Underline*, and *Off*), optional **Comfort Pacing** pauses between sentences (`Normal` / `Calm` / `Relaxed`), and automatic color restoration on pause. Click any word to jump playback, or step word-by-word and sentence-by-sentence with keyboard shortcuts.
- **Print-Grade Reflowable Formatting & Cross-Page Stitching:** Converts PDF pages into rich Markdown (headings, **bold**/*italic*, structural syntax-highlighted code blocks across 26 languages with filename/listing header bars & styled terminal prompts, KaTeX LaTeX math, striped tables with grouped headers, Note/Tip/Warning/Exercise & titled sidebar callout cards, footnotes, and strikethrough) with optional live translation, and preserves full rich HTML formatting in EPUBs. In continuous scroll mode, code blocks, callouts, and mid-sentence prose split across PDF page breaks stitch seamlessly (preserving indentation and copying the full multi-page block in one click). Each page header displays a subtle **parse-source badge** (`Direct Text`, `Hybrid · <model>`, `Vision · <model>`, `LLM TOC`, `LLM Index`, `LLM Glossary`, `Direct TOC`, `Direct Index`, `Glossary`), and blank PDF pages are skipped locally with zero API calls.
- **Structured TOC, 2-Column Index & Glossary Framework (Priority-Parsed):** Automatically discovers a PDF's Table of Contents, Glossary, and Back-of-Book Index pages on book open and prioritizes parsing them ahead of body pages. Extracts clean text, dot-leader rows, 2-column reading order, and exact clickable PDF links (`LINK_GOTO`, `LINK_NAMED`, `/PageLabels`, outlines) deterministically from PDF geometry, then optionally runs a fast **text-only LLM refinement pass** to infer multi-level hierarchy, merge wrapped index lines, and format 1-/2-column glossaries while keeping every clickable link 100% lossless (with automatic fallback to deterministic output if no LLM is configured). **Clicking any TOC row or Index page number jumps directly to that page.**
- **Code-, Table- & Math-Aware Narration:** Fenced code blocks, standalone code lines, tables, and LaTeX math are rendered cleanly on screen while being **automatically skipped by TTS**, so technical books read naturally without narrating raw syntax or grid cells.
- **3-Tier Figure Extraction, Lightbox Zoom & Captions:** Extracts embedded raster images, composite vector diagrams/charts, and QR codes (with automatic white quiet zones) using caption-anchored bands (Tier 1), prose-bounded slot union (Tier 2), and VLM `FIGURE_BOX` native cropping (Tier 3), while filtering out code cards, callout boxes, full-page backgrounds, and recurring margin icons. Includes styled `<figcaption>` captions and click-to-zoom lightbox viewing.
- **Side-by-Side Original PDF Preview:** Press `O` (or click the header PDF icon) to toggle the original PDF page right beside the converted text—never leaves your spot or opens a new tab, auto-syncs as you turn pages or scroll, supports **drag-to-resize** on its left edge (persisted automatically), and uses an in-memory LRU render cache.
- **Unified Sidebar Table of Contents, Notes & Resizable Sidebar:** Automatically builds a clean 2-level sidebar TOC (and synced `CHAPTER · PAGE` dividers) by normalizing PDF outlines (unwrapping single-root books, merging split chapter numbers, dropping duplicate subtitles, and flattening 1-child accordions) and automatically falling back to printed Table of Contents pages when a PDF's outline is missing or noisy. Includes live muted/crisp parsed status, per-chapter progress counts, auto-scroll tracking, a one-click **✦ Recap** chapter summary button, a **Notes** tab for saved bookmarks and highlights (with inline personal comments and **Markdown export**), and a drag-to-resize sidebar edge (persisted automatically).
- **PDF Document Intelligence, Book Profiles & Region-Level Hybrid Parsing:** Builds and persists a per-book **`BookProfile`** (`profile.json`) that learns even/odd running header & footer bands, body typography, dominant code languages, and recurring margin admonition icons (from the book's *Conventions* page + cross-book scan, with optional 1-shot Vision verification and a **Settings → PDF Book Profile** inspector to override any icon as `Note` / `Tip` / `Warning` / `Ignore` or **Rebuild**). Pages route automatically to the fastest accurate engine:
  - **`Direct Text` (0 LLM calls, ~10 ms):** Deterministic region rendering for clean digital pages—including pages with figures, clean bordered/unruled tables, borderless 2-column credits blocks, vector bullet lists, margin-icon callouts, and structurally classified code blocks in exact reading order (uses a fast text-only LLM pass when translating).
  - **`Hybrid` (table-only Vision):** When a table contains math symbols or complex merged layouts, sends **only** tight cropped table images to Vision while keeping surrounding prose, code blocks, and callouts 100% deterministic.
  - **`Vision` (full-page Vision):** Used only when needed (scans, math-heavy layouts, multi-column prose, custom shaded callout cards, side-by-side figure grids, or forced via the header **↻ Re-parse** button).
  Pages parse via an `O(log n)` parallel priority queue (`MINREADER_LLM_PARALLEL`, default `2`, enforced via a global LLM semaphore and cross-tab parse deduplication) that prioritizes your current page, then discovered TOC/Glossary/Index pages, then surrounding pages—with a compact header queue pill (`● 25/226`), **Pause / Resume**, automatic urgent preemption, and an optional **Background-parse full book** toggle.
- **Local Dictionary, "Explain This", Chapter Recap & Follow-Up Q&A:** Double-click any word, `Alt + Click`, or drag-select any phrase or code snippet (`Highlight | Copy | ✦ Explain`) for an instant context-aware definition or explanation, or click **✦ Recap** in the sidebar to summarize the current chapter into 4–6 key bullets—then ask follow-up questions directly inside the card.
- **Highlights, Personal Notes, Bookmarks, Copy Buttons & Book Export:** Highlight passages in 4 colors (`amber`, `green`, `blue`, `pink`), press `B` to bookmark pages, attach inline personal notes to any bookmark or highlight, export reading notes to `.md`, export any parsed book to clean **Markdown (`.md`)** or reflowable **EPUB 3 (`.epub`)** from the Settings menu, and copy any code block (including cross-page continuations), terminal command, callout box, or explanation in one click.
- **In-Book Search & Jump History:** Press `/` or `Ctrl+K` to search across all parsed pages/chapters with highlighted snippets and jump straight to any match. Non-adjacent jumps (TOC/Index clicks, sidebar jumps, search hits, bookmarks, page jumps) are tracked in a **Back / Forward jump history** (`Alt + ←` / `Alt + →`, plus pinned header arrows).
- **Built-In + Zero-Shot Cloned Voices (Lazy-Loaded & Pre-Warmed):** Ships with Pocket TTS's 8 built-in voices (`alba`, `marius`, `javert`, `jean`, `fantine`, `cosette`, `eponine`, `azelma`) plus instant voice cloning from any `.wav` / `.mp3` / `.flac` / `.ogg` / `.safetensors` prompt in `~/.cache/minreader/voices/`. Pocket TTS and PyTorch are lazy-loaded to keep app startup fast and lightweight, then warmed up in the background as soon as you open a book so playback starts quickly.
- **Calm Reading UI & Bookshelf Library:** Opens on a visual **Library** landing page with automatic **Page-1 PDF / EPUB cover thumbnails**, instant **search, status filtering (`All | Reading | Finished`), and sorting (`Recent | Title | Progress`)**, local **resume-where-you-left-off** tracking, and one-click cache removal. Includes a 2px reading-progress hairline, a **collapsible bottom TTS & page-jump bar** (collapses in place to a compact corner pill with live `p. N / Total`, press `P` to jump from anywhere), a unified **`Aa` Appearance** popover (**Typography** with Google Fonts presets *Lexend* & *Atkinson Hyperlegible*, **20 color schemes**, and an **Assist** tab with one-click presets, **Letter/Word Spacing**, **Text Contrast**, **Reveal Dim**, **Color Overlay**, **Warmth slider**, **Bionic Anchor**, **Cursor Reading Ruler**, and **Dim Images & PDF Preview**), persisted sidebar open/closed state, **Continuous Scroll** or **Page** view (with full-height left/right tap zones), fluid **2-Page Spread**, and a keyboard shortcuts cheat sheet (`?`).
- **Optional Hardcover.app Sync:** Auto-link books on open, auto-resume to your saved Hardcover page, and sync reading progress on pause, page/chapter advance, or manual **Sync Now** (zero API calls while scrolling).

---

## Quick Start

### Requirements

- **Python 3.11–3.14** *(3.14 recommended)*
- **[`uv`](https://docs.astral.sh/uv/)** (recommended) or `pip`
- **Optional (for PDFs & "Explain This"):** Any OpenAI-compatible multimodal LLM endpoint (vision + chat)

### 1. Install

**Using `uv` (recommended):**
```bash
git clone https://github.com/danno99/minReader.git
cd minReader

uv venv --python 3.14
uv pip install -r pyproject.toml --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match
```

**Using `pip`:**
```bash
git clone https://github.com/danno99/minReader.git
cd minReader

python3.14 -m venv .venv
source .venv/bin/activate
pip install . --extra-index-url https://download.pytorch.org/whl/cpu
```

> **First run:** Pocket TTS downloads its ~100M-parameter weights from Hugging Face automatically into `~/.cache/huggingface/hub/`.

### 2. Run

```bash
# Linux / macOS
.venv/bin/python main.py

# Windows (PowerShell / CMD)
.venv\Scripts\python.exe main.py
```

Open **http://127.0.0.1:7777** in your browser and drop any `.epub` or `.pdf` onto the Library page.

---

## Multimodal LLM Setup (PDFs & "Explain This")

minReader uses a single OpenAI-compatible `/v1/chat/completions` endpoint for both **PDF-to-Markdown parsing (vision)** and **Local Dictionary / "Explain This" lookups (chat)**. To use all features, choose a model that supports **both vision and general chat**.

By default, minReader connects to `http://localhost:8080`. Configure the URL, model name, and optional API key in the top-right **Settings** menu (or via environment variables).

### Local `llama-server` Examples

```bash
# Standalone all-rounder: Qwen3-VL-8B (~7–8 GB VRAM, 2 parallel slots × 16k context)
llama-server -hf unsloth/Qwen3-VL-8B-Instruct-GGUF:Q4_K_M --port 8080 --ctx-size 32768 --parallel 2

# Lighter / faster: Qwen3-VL-4B (~4–5 GB VRAM)
llama-server -hf unsloth/Qwen3-VL-4B-Instruct-GGUF:Q4_K_M --port 8080 --ctx-size 32768 --parallel 2
```

- **Choosing a model:** Use a general-purpose multimodal chat model with vision enabled—such as **Qwen4-35B-A3B** (with its `mmproj` loaded, e.g. via `llama-server` router), **Qwen3-VL-8B**, or **Qwen3-VL-4B**.
- **Thinking / reasoning models:** minReader automatically disables reasoning on API calls (`chat_template_kwargs: {"enable_thinking": false}`, with automatic fallback for strict cloud APIs) so parsing and lookups stay fast.
- **Router mode & cloud APIs:** For `llama-server` router, Gemini, OpenRouter, or Groq, set **Base URL**, **Model**, and (for cloud providers) **API Key** in the top-right **Settings** menu or via `MINREADER_LLM_URL`, `MINREADER_LLM_MODEL`, and `MINREADER_LLM_API_KEY`.

---

## Running with Docker / Podman

```bash
# Docker
docker compose up -d --build

# Rootless Podman
podman-compose up -d --build
```

Then open **http://127.0.0.1:7777**.

- **Shared host cache:** `docker-compose.yml` mounts `~/.cache/minreader` → `/data/cache` (`:z` for SELinux), persisting `settings.json`, parsed books (`books/`), extracted images (`media/`), custom voices (`voices/`), and Pocket TTS weights (`huggingface/` via `HF_HOME`).
- **Host LLM access:** `docker-compose.yml` uses `network_mode: host` so the container reaches your local `llama-server` directly on `localhost` with no extra port mapping.

---

## Voices & Voice Cloning (Pocket TTS)

The 8 built-in Pocket TTS voices (`alba`, `marius`, `javert`, `jean`, `fantine`, `cosette`, `eponine`, `azelma`) work out of the box with no Hugging Face login.

To clone custom voices from audio prompts:

1. **Accept the model terms (one-time):** Visit [huggingface.co/kyutai/pocket-tts](https://huggingface.co/kyutai/pocket-tts) and click **Agree**.
2. **Add a Hugging Face Read token:** Create a free Read token at [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens) (`hf_...`), paste it into **Settings → Pocket TTS → HF Token**, and click **Test** to verify access (or pass `HF_TOKEN=hf_...` as an environment variable).
3. **Add voice files:** Drop any clean 5–15 second `.wav`, `.mp3`, `.flac`, or `.ogg` file into `~/.cache/minreader/voices/` and refresh the browser.

To download Kyutai's official `.wav` voice pack (`kyutai/tts-voices`) cleanly without `git-lfs` pointer issues:

```bash
uvx --from huggingface-hub hf download kyutai/tts-voices --include "*.wav" --local-dir /tmp/tts-voices
find /tmp/tts-voices -name "*.wav" -exec cp {} ~/.cache/minreader/voices/ \;
```

*(Only copy `.wav` files—skip `.safetensors` files from `kyutai/tts-voices`, which are for Kyutai's larger 1.6B model.)*

---

## Hardcover.app Sync (Optional)

1. Copy your personal API token from [hardcover.app/settings](https://hardcover.app/settings).
2. Paste it into **Settings → Hardcover.app → API Token** (or set `MINREADER_HARDCOVER_TOKEN`) and click **Test**.
3. Leave **Auto-link & sync** enabled to automatically match books on open, resume from your saved Hardcover page, and sync progress when you pause TTS or finish a page/chapter. You can also link, unlink, jump, or mark **Finished** manually from the header cloud icon.

---

## Keyboard Shortcuts & Controls

| Input | Action |
| :--- | :--- |
| `Space` | Play / Pause |
| `←` / `→` | Step highlight & playback to previous / next word |
| `Shift + ←` / `Shift + →` | Jump to previous / next sentence |
| `[` / `]` | Previous / next page or chapter |
| `Alt + ←` / `Alt + →` | Back / Forward jump history (after TOC, Index, search, or page jumps) |
| `P` | Jump to a specific PDF page (type page number + `Enter`) |
| `O` | Toggle side-by-side **Original PDF** page preview (drag left edge to resize) |
| `B` | Bookmark / unbookmark current page or chapter |
| `/` or `Ctrl + K` | Search across parsed pages/chapters |
| `?` | Show / hide Keyboard Shortcuts cheat sheet |
| `Esc` | Close active overlay (Lightbox, Shortcuts, Lookup, or PDF preview) |
| **Click any word** | Jump highlight & playback directly to that word |
| **Double-click** or **`Alt + Click`** | Instant word definition |
| **Select text** | **Highlight**, **Copy**, or **✦ Explain** (with follow-up Q&A) |
| **Drag sidebar / PDF edge** | Resize panel width (double-click edge to reset) |

---

## Configuration Reference

| CLI Flag | Environment Variable | Default | Description |
| :--- | :--- | :--- | :--- |
| `--host` | `MINREADER_HOST` | `127.0.0.1` | Host interface to bind |
| `--port` | `MINREADER_PORT` | `7777` | Port for the web UI |
| `--llm-url` | `MINREADER_LLM_URL` | `http://localhost:8080` | OpenAI-compatible multimodal LLM base URL |
| — | `MINREADER_LLM_MODEL` | *(empty)* | Model name (optional for standalone `llama-server`, required for router/cloud) |
| — | `MINREADER_LLM_API_KEY` | *(empty)* | Bearer API key for cloud providers |
| — | `MINREADER_LLM_PARALLEL` | `2` | Max concurrent PDF page requests |
| — | `MINREADER_PDF_DPI` | `144` | Render DPI for PDF pages sent to the LLM (higher = sharper scans, slower prefill) |
| — | `MINREADER_DATA_DIR` | `~/.cache/minreader` | Root directory for persisted data (`books/`, `voices/`, `settings.json`) |
| — | `MINREADER_CACHE_DIR` | `~/.cache/minreader/books` | Directory for SHA-256 parsed-book JSON cache |
| — | `MINREADER_VOICES_DIR` | `~/.cache/minreader/voices` | Custom voice prompt directory for Pocket TTS |
| — | `MINREADER_SETTINGS_PATH` | `~/.cache/minreader/settings.json` | Persisted UI & playback preferences |
| — | `HF_TOKEN` | *(empty)* | Optional Hugging Face token for Pocket TTS voice cloning |
| — | `MINREADER_HARDCOVER_TOKEN` | *(empty)* | Optional Hardcover.app Bearer token |
| `--log-level` | `MINREADER_LOG_LEVEL` | `INFO` | Logging verbosity (`DEBUG`, `INFO`, `WARNING`, `ERROR`) |
| `--open` | — | `false` | Open the reader in your default browser on startup |

Example:
```bash
.venv/bin/python main.py --port 7777 --llm-url http://localhost:8080 --open
```

---

## Caching & Project Structure

All app data lives under `~/.cache/minreader/` (Windows: `%USERPROFILE%\.cache\minreader\`):

- **`settings.json`** — UI, typography, theme, layout, and API preferences.
- **`books/{sha256}/`** — Self-contained folder per book holding `meta.json` (including saved reading position), `profile.json` (persisted PDF `BookProfile`: learned margins, icon registry, and code language priors), `cover.jpg` (auto-extracted cover thumbnail), `annotations.json` (bookmarks & highlights), `original.json` + incremental `pages/{lang}/` deltas (auto-compacted safely across tabs), any translated `{lang}.json`, optional `hardcover.json`, `media/` for extracted images, and `source.pdf` for PDFs (removed automatically when deleting the book from the Library).
- **`voices/`** — Optional custom voice prompts for Pocket TTS zero-shot cloning.
- **TTS audio** — Content-hashed in-memory LRU cache only (never written to disk).

```text
.
├── main.py                  # Thin CLI entrypoint & NiceGUI runner
├── config.py                # Theme/font/speed presets, ReaderState, and settings.json persistence
├── routes.py                # Shared TTS/media singletons, parse-source badges, FastAPI /api/* endpoints & shutdown
├── reader_ui/               # Modular class-based NiceGUI reader UI
│   ├── session.py           # ReaderSession: TTS playback, chapter rendering, jump history, events, layout
│   ├── parse_queue.py       # Heap-backed priority PDF parse queue, preemption, and header status strip
│   ├── library.py           # Library view, search/filter/sort, upload, and book open/close
│   ├── annotations.py       # Sidebar TOC, in-book search, bookmarks, highlights, inline notes, exports
│   └── panels.py            # Lookup/Recap card, Hardcover popover, PDF preview, Appearance, Book Profile & Settings
├── parser.py                # Document parser orchestrating PDF framework, Markdown/HTML TTS wrapping & EPUB ingestion
├── pdf_profile.py           # Persisted per-book BookProfile: statistical margins, recurring icons & Vision check
├── pdf_layout.py            # Typed PageRegion/PagePlan layout analyzer, 3-tier figure extraction & hybrid tables
├── pdf_code.py              # Structural + multi-signal code language classifier (26 languages + book priors)
├── structured_pages.py      # PDF TOC, 2-column Index & Glossary classifier, geometry extractors & LLM refinement
├── storage.py               # SHA-256 disk cache, O(1) page deltas with adaptive compaction, covers & PDF render LRU
├── llm.py                   # OpenAI-compatible async vision/chat client (pages, tables, TOC/Index/Glossary, lookups)
├── exporter.py              # Markdown (.md) and reflowable EPUB 3 (.epub) book & notes exporters
├── tts.py                   # Lazy-loaded Kyutai Pocket TTS wrapper, background warmup, timings & in-memory LRU cache
├── hardcover.py             # Optional async Hardcover.app GraphQL client (linking & progress sync)
├── models.py                # Dataclasses & compact external-media JSON serialization
├── static/
│   ├── reader.css           # 20 color schemes, fluid Markdown & typography styles, tap zones & floating controls
│   └── reader.js            # 60fps word highlight sync, virtualized HTTP scroll, cross-page stitching & shortcuts
├── docs/                    # README screenshots (excluded from Docker builds)
├── tests/
│   ├── test_core.py         # Core unit tests for models, PDF framework, caching, exports, LLM helpers, UI & TTS
│   └── test_audit_fixes.py  # Regression tests for performance, concurrency, direct tables, TOC/Index/Glossary & PDF fixes
├── .github/workflows/
│   └── test.yml             # GitHub Actions CI (ruff lint, syntax/unit tests, Docker build check)
├── Dockerfile               # Container image using uv layer caching
├── docker-compose.yml       # Docker & rootless Podman compose setup
└── pyproject.toml           # Project metadata & dependencies
```

---

## Running Tests

```bash
.venv/bin/python -m unittest discover -s tests -v
```
