"""OpenAI-compatible multimodal LLM client for PDF page parsing, lookups, follow-ups, and chapter recaps."""

from __future__ import annotations

import asyncio
import base64
import logging
import re
import time
import weakref

import httpx
import markdown2

import config as _config
from config import (
    DEFAULT_LANGUAGE,
    LLMConfig,
    is_original_language,
)
from structured_pages import INDEX_LLM_SYSTEM_PROMPT, TOC_LLM_SYSTEM_PROMPT

_http_client: httpx.AsyncClient | None = None
_NO_THINKING_KWARGS_ENDPOINTS: set[str] = set()
_llm_semaphores: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, tuple[int, asyncio.Semaphore]] = (
    weakref.WeakKeyDictionary()
)
logger = logging.getLogger(__name__)


def _get_llm_semaphore() -> asyncio.Semaphore:
    """Return a per-event-loop global semaphore enforcing MINREADER_LLM_PARALLEL across all LLM requests."""
    loop = asyncio.get_running_loop()
    limit = max(1, int(_config.LLM_PARALLEL))
    entry = _llm_semaphores.get(loop)
    if entry is None or entry[0] != limit:
        sem = asyncio.Semaphore(limit)
        _llm_semaphores[loop] = (limit, sem)
        return sem
    return entry[1]


class PlainMarkdown(markdown2.Markdown):
    """markdown2 without server-side Pygments (client reader.js applies themed .hl-* highlighting)."""

    def _get_pygments_lexer(self, lexer_name: str):
        return None

_THINK_BLOCK_RE = re.compile(
    r"<(?:think|thought)>.*?</(?:think|thought)>\s*|<\|channel>thought.*?<channel\|>\s*",
    re.DOTALL | re.IGNORECASE,
)
_ORPHAN_THINK_END_RE = re.compile(r"^.*?(?:</(?:think|thought)>|<channel\|>)\s*", re.DOTALL | re.IGNORECASE)
_UNCLOSED_THINK_RE = re.compile(r"<(?:think|thought)>.*$", re.DOTALL | re.IGNORECASE)

_LOOKUP_SYSTEM_PROMPT = (
    "You are a concise reading assistant. Output ONLY the final definition or explanation "
    "in clean Markdown—never show reasoning steps, scratchpad notes, or a 'Thinking Process' section."
)


def _get_http_client() -> httpx.AsyncClient:
    """Return a shared httpx.AsyncClient so TCP/TLS connections are reused across parallel pages."""
    global _http_client
    if _http_client is None or _http_client.is_closed:
        _http_client = httpx.AsyncClient(
            timeout=300.0,
            limits=httpx.Limits(max_connections=16, max_keepalive_connections=8),
        )
    return _http_client


async def close_http_client_async() -> None:
    """Close the shared LLM HTTP client cleanly on shutdown."""
    global _http_client
    if _http_client is not None and not _http_client.is_closed:
        await _http_client.aclose()
    _http_client = None


def _chat_completions_url(base_url: str) -> str:
    """Resolve any OpenAI-compatible base URL (llama.cpp, Gemini, OpenRouter, Groq, etc.) to /chat/completions."""
    url = base_url.strip().rstrip("/")
    if url.endswith("/chat/completions"):
        return url
    if url.endswith("/v1") or url.endswith("/openai"):
        return f"{url}/chat/completions"
    return f"{url}/v1/chat/completions"


def strip_thinking(content: str) -> str:
    """Remove model reasoning blocks (closed, prompt-prefilled closing-only, or truncated)."""
    text = _THINK_BLOCK_RE.sub("", content)
    text = _ORPHAN_THINK_END_RE.sub("", text)
    text = _UNCLOSED_THINK_RE.sub("", text)
    return text.strip()


async def post_chat_completion_async(
    payload: dict,
    *,
    llm_config: LLMConfig | None = None,
    error_prefix: str = "LLM API request failed",
    max_retries: int = 2,
) -> str:
    """POST to /chat/completions with thinking disabled, global concurrency limit, and bounded backoff."""
    cfg = llm_config or LLMConfig()
    endpoint = _chat_completions_url(cfg.url)
    body = dict(payload)
    if cfg.model and cfg.model.strip():
        body["model"] = cfg.model.strip()
    headers = {"Authorization": f"Bearer {cfg.api_key.strip()}"} if cfg.api_key and cfg.api_key.strip() else {}
    client = _get_http_client()
    attempts = max(1, int(max_retries) + 1)
    last_exc: Exception | None = None

    for attempt in range(attempts):
        t0 = time.perf_counter()
        retryable = False
        try:
            async with _get_llm_semaphore():
                if endpoint in _NO_THINKING_KWARGS_ENDPOINTS:
                    resp = await client.post(endpoint, json=body, headers=headers)
                else:
                    req_payload = {
                        **body,
                        "chat_template_kwargs": {"enable_thinking": False},
                        "thinking_budget_tokens": 0,
                        "reasoning_effort": "none",
                    }
                    resp = await client.post(endpoint, json=req_payload, headers=headers)
                    if resp.status_code in (400, 422):
                        resp = await client.post(endpoint, json=body, headers=headers)
                        if resp.is_success:
                            _NO_THINKING_KWARGS_ENDPOINTS.add(endpoint)
                            logger.info("Endpoint %s rejected thinking kwargs; caching plain request mode", endpoint)
            if resp.is_error:
                retryable = resp.status_code in (408, 429) or resp.status_code >= 500
                body_preview = (resp.text or "").strip()[:300]
                raise RuntimeError(f"HTTP {resp.status_code}" + (f": {body_preview}" if body_preview else ""))
            data = resp.json()
            if not isinstance(data, dict):
                raise RuntimeError(f"Unexpected JSON response type: {type(data).__name__}")
            if data.get("error"):
                err_obj = data["error"]
                err_msg = err_obj.get("message", str(err_obj)) if isinstance(err_obj, dict) else str(err_obj)
                raise RuntimeError(f"API error: {err_msg}")
            choices = data.get("choices")
            if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
                retryable = True
                raise RuntimeError("API returned empty choices list")
            choice0 = choices[0]
            finish_reason = str(choice0.get("finish_reason") or "").strip().lower()
            if finish_reason == "length":
                raise RuntimeError("LLM response truncated (finish_reason=length)")
            msg = choice0.get("message")
            if not isinstance(msg, dict):
                raise RuntimeError("API response missing choices[0].message")
            content = str(msg.get("content") or "")
            cleaned = strip_thinking(content)
            if not cleaned.strip():
                retryable = True
                raise RuntimeError("LLM returned empty response")
            logger.debug(
                "POST %s -> %d (%.2fs, model=%s)",
                endpoint,
                resp.status_code,
                time.perf_counter() - t0,
                body.get("model") or "default",
            )
            return cleaned
        except asyncio.CancelledError:
            raise
        except (httpx.TimeoutException, httpx.NetworkError, httpx.RemoteProtocolError) as exc:
            last_exc = exc
            retryable = True
        except Exception as exc:
            last_exc = exc

        if retryable and attempt + 1 < attempts:
            delay = min(4.0, 0.5 * (2**attempt))
            logger.info(
                "%s at %s (%s); retrying %d/%d in %.1fs",
                error_prefix,
                endpoint,
                str(last_exc) or type(last_exc).__name__,
                attempt + 1,
                attempts - 1,
                delay,
            )
            await asyncio.sleep(delay)
            continue
        break

    detail = (str(last_exc) if last_exc else "unknown error") or type(last_exc).__name__
    logger.warning("%s at %s: %s", error_prefix, endpoint, detail)
    raise RuntimeError(f"{error_prefix} at {endpoint}: {detail}") from last_exc


async def post_vision_completion_async(
    page_jpg: bytes,
    system_prompt: str,
    user_text: str,
    *,
    llm_config: LLMConfig | None = None,
    temperature: float = 0.1,
    max_tokens: int = 4096,
    frequency_penalty: float | None = None,
) -> str:
    """Send a base64 JPEG page image with system/user prompts to an OpenAI-compatible vision API."""
    cfg = llm_config or LLMConfig()
    b64_img = base64.b64encode(page_jpg).decode("ascii")
    payload: dict = {
        "messages": [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": user_text},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_img}"}},
                ],
            },
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if frequency_penalty is not None:
        payload["frequency_penalty"] = frequency_penalty
    return await post_chat_completion_async(payload, llm_config=cfg)


async def llm_parse_page_async(
    page_jpg: bytes,
    target_language: str = DEFAULT_LANGUAGE,
    num_images: int = 0,
    img_hints: list[str] | None = None,
    *,
    llm_config: LLMConfig | None = None,
    has_callout: bool = False,
    admonition_labels: list[str] | None = None,
) -> str:
    """Send a rendered PDF page image to an OpenAI-compatible multimodal LLM and return Markdown."""
    translate_clause = (
        "Keep the text in its original language."
        if is_original_language(target_language)
        else f"Translate prose naturally into {target_language} (keep code blocks verbatim)."
    )
    # Keep instructions in a static system message so llama-server reuses the KV prompt cache across pages.
    system_prompt = (
        "You convert document pages into clean, faithful Markdown in top-to-bottom reading order.\n"
        "- Merge wrapped prose lines and de-hyphenate split words into smooth sentences.\n"
        "- Use Markdown headings (`#` for chapter titles, `##` for major sections, `###` for subsections, `####` for minor bold/italic subheadings like `On Windows`) for every heading—never leave headings as plain or italic paragraphs.\n"
        "- Preserve **bold**, *italic*, inline `code` (for commands, filenames, keys, and identifiers), bullet/numbered lists, and tables.\n"
        "- Wrap ANY visually distinct shaded, tinted, colored-background, or bordered sidebar/callout/exercise box (such as NOTE, TIP, WARNING, TRY IT YOURSELF, or titled topic boxes) in a single Markdown `>` blockquote—prefix its heading, every paragraph/list item, and every blank line inside the box with `>`. Never render a shaded/colored box as plain unquoted text. Conversely, do NOT wrap plain unboxed ALL-CAPS or colored subheadings, `Listing X.Y` title bars/banners, or their body paragraphs in `>`—render those as normal headings (e.g. `####` or `**Listing X.Y ...**`) followed by plain paragraphs or code blocks. Keep every sidebar/callout box in its exact top-to-bottom visual position on the page—never move a top-of-page box to the bottom even if the prose below it continues mid-sentence from the previous page.\n"
        "- Always wrap code snippets and terminal sessions (including `>>>` Python prompts, `C:\\>` commands, and partial code/JSON/YAML/template blocks continuing from the previous page—even at the very top of the page with no listing header or closing braces like `} } ]`) in fenced ``` code blocks with an accurate language tag (e.g. ```yaml, ```bash, ```python, ```json, ```dockerfile, ```javascript). For annotated code listings with pointer arrows and side-margin notes pointing to lines of code, always transcribe the full code in a fenced code block (never omit it and never emit `[[FIGURE_BOX]]` for it), and add the side-margin notes as brief comments or a short list below the block. Do not emit visual line-wrap arrows (like `↪` or `↵`) inside code—rejoin the wrapped line cleanly.\n"
        "- Use LaTeX math ($...$ inline, $$...$$ display) for mathematical equations and formulas.\n"
        "- Omit running page headers, footers (such as `68 | Chapter 5: Runners`, `Chapter 5 | 69`, section titles, or roman/arabic page numbers in the top/bottom margin), and standalone page numbers.\n"
        f"- {translate_clause}\n"
        "- If the page is blank, output an empty string.\n"
        "- Output ONLY the raw Markdown—no commentary, and do NOT wrap the whole page in a ```markdown fence."
    )
    if num_images > 0:
        hint_clause = f" ({'; '.join(img_hints)})" if img_hints else ""
        if num_images == 1:
            marker_inst = "output a standalone line [[FIGURE_1]] at the exact spot where Image 1 appears"
        else:
            marker_inst = (
                f"output a standalone line [[FIGURE_1]] .. [[FIGURE_{num_images}]] at the exact spot "
                "where each numbered image appears (matching the Image 1..N position hints; for side-by-side grids, "
                "pair each marker with its caption one by one left-to-right)"
            )
        user_text = (
            f"Convert this page to Markdown. This page has {num_images} pre-extracted graphic(s){hint_clause}: "
            f"{marker_inst}, followed immediately by its caption. "
            "Do NOT place [[FIGURE_k]] at a different diagram's position. If the page ALSO contains an additional "
            "visual diagram, chart, or illustration NOT covered by those Image position hints, output a standalone line "
            "[[FIGURE_BOX: ymin, xmin, ymax, xmax]] (integers 0–1000 tightly enclosing that graphic and its labels, "
            "excluding its caption) at its spot. Do NOT use FIGURE_BOX for plain text paragraphs, headings, terminal/command "
            "listings, code blocks, tables, equations, or the text parts of shaded callout boxes. "
            "However, if a visual diagram, memory layout, flowchart, or arrow-annotated graphic appears "
            "inside a shaded callout box, DO emit [[FIGURE_BOX: ymin, xmin, ymax, xmax]] tightly enclosing "
            "just that graphic (not the surrounding box prose), and do not transcribe text inside screenshots."
        )
    else:
        user_text = (
            "Convert this page to Markdown. If the page contains any visual diagram, chart, illustration, "
            "or photograph, output a standalone line [[FIGURE_BOX: ymin, xmin, ymax, xmax]] "
            "(integers 0–1000: top, left, bottom, right edges of the graphic in this image, tightly enclosing "
            "the graphic and its diagram labels, excluding its caption) at the exact spot where it appears, "
            "followed by its caption; do not transcribe diagram labels into prose or ASCII art. "
            "Do NOT use FIGURE_BOX for plain text paragraphs, headings, terminal/command listings, code blocks, "
            "tables, equations, or the text parts of shaded callout boxes. However, if a visual diagram, "
            "memory layout, flowchart, or arrow-annotated graphic appears inside a shaded callout box, "
            "DO emit [[FIGURE_BOX: ymin, xmin, ymax, xmax]] tightly enclosing just that graphic (not the surrounding box prose)."
        )
    if admonition_labels:
        desc = "; ".join(admonition_labels)
        user_text += (
            f" Note: Per this book's conventions, this page has left-margin icon callout(s): {desc}. "
            "Format each callout IN PLACE at its exact reading-order position as a single Markdown `>` blockquote "
            "starting with `> **Label**` (or `> **Label: Title**` if it has a bold title), followed by `>` and its "
            "indented body text. NEVER output a callout's text twice (do NOT emit it as a plain heading/paragraph AND "
            "again as a blockquote), and do NOT emit FIGURE_BOX for those small margin icons."
        )
    if has_callout:
        user_text += (
            " Note: This page contains a shaded/colored sidebar or callout box—"
            "keep it in its exact top-to-bottom visual position on the page (do NOT move it to the bottom), "
            "and wrap its title heading (e.g. `> **Title**`) and every paragraph inside it in a single Markdown `>` blockquote."
        )

    return await post_vision_completion_async(
        page_jpg,
        system_prompt,
        user_text,
        llm_config=llm_config,
        temperature=0.1,
        frequency_penalty=0.2,
    )


async def llm_parse_text_page_async(
    markdown_text: str,
    target_language: str = DEFAULT_LANGUAGE,
    *,
    llm_config: LLMConfig | None = None,
) -> str:
    """Translate or polish pre-extracted digital PDF Markdown via a fast text-only LLM call."""
    translate_clause = (
        "Keep the text in its original language and fix any broken spacing or formatting."
        if is_original_language(target_language)
        else f"Translate all prose and headings naturally into {target_language} while keeping fenced code blocks and inline code verbatim."
    )
    system_prompt = (
        "You receive Markdown extracted from a digital book page.\n"
        f"- {translate_clause}\n"
        "- Preserve Markdown structure: headings (#/##/###), lists, blockquotes (>), **bold**, *italic*, inline `code`, and fenced ``` code blocks.\n"
        "- Output ONLY the raw Markdown—no commentary, and do NOT wrap the whole page in a ```markdown fence."
    )
    payload: dict = {
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": markdown_text},
        ],
        "temperature": 0.1,
        "max_tokens": 4096,
        "frequency_penalty": 0.15,
    }
    return await post_chat_completion_async(
        payload,
        llm_config=llm_config,
        error_prefix="Text-layer page parse failed",
    )


async def llm_parse_structured_page_async(
    page_jpg: bytes,
    page_kind: str,
    target_language: str = DEFAULT_LANGUAGE,
    *,
    llm_config: LLMConfig | None = None,
) -> str:
    """Extract a scanned or translated TOC/Index page using dedicated strict pipe-delimited prompts."""
    base_prompt = TOC_LLM_SYSTEM_PROMPT if page_kind == "toc" else INDEX_LLM_SYSTEM_PROMPT
    if not is_original_language(target_language):
        system_prompt = (
            f"{base_prompt}\n"
            f"- Translate titles/terms naturally into {target_language} while preserving page numbers verbatim."
        )
    else:
        system_prompt = base_prompt
    user_text = (
        "Extract this Table of Contents page into strict pipe-delimited lines."
        if page_kind == "toc"
        else "Extract this Back-of-Book Index page into strict pipe-delimited lines."
    )
    return await post_vision_completion_async(
        page_jpg,
        system_prompt,
        user_text,
        llm_config=llm_config,
        temperature=0.0,
    )


async def llm_parse_table_region_async(
    table_jpg: bytes,
    target_language: str = DEFAULT_LANGUAGE,
    *,
    llm_config: LLMConfig | None = None,
) -> str:
    """Convert a cropped PDF table image into clean GitHub-Flavored Markdown table(s) only."""
    translate_clause = (
        "Keep all text in its original language."
        if is_original_language(target_language)
        else f"Translate prose cells naturally into {target_language} (keep identifiers and code verbatim)."
    )
    system_prompt = (
        "You convert a cropped document table image into clean GitHub-Flavored Markdown.\n"
        "- If a table title/caption (e.g. `Table 5-1. ...`) appears above or below the table, include it on its own line.\n"
        "- Output a faithful Markdown pipe table (`| col1 | col2 |` with `| --- | --- |` separator) preserving inline `code`, **bold**, and *italic*.\n"
        "- Merge wrapped multi-line cells onto a single cell line.\n"
        f"- {translate_clause}\n"
        "- Output ONLY the table (and its caption if shown)—no commentary and no surrounding ```markdown fence."
    )
    return await post_vision_completion_async(
        table_jpg,
        system_prompt,
        "Convert this cropped table into clean Markdown.",
        llm_config=llm_config,
        temperature=0.05,
        max_tokens=2048,
    )


async def llm_classify_conventions_page_async(
    page_jpg: bytes,
    icon_descriptions: list[str],
    *,
    llm_config: LLMConfig | None = None,
) -> dict[int, str]:
    """One-shot Vision classifier for a book's 'Conventions Used in This Book' page mapping icon index -> role."""
    if not icon_descriptions:
        return {}
    system_prompt = (
        "You read a book's 'Conventions Used in This Book' page to identify what each small left-margin icon means.\n"
        "- For each numbered icon, output ONE line: `<index>|<role>` where `<role>` is strictly one of: "
        "`Note`, `Tip`, `Warning`, `Ignore`.\n"
        "- Map general notes/info/important to `Note`, tips/hints/suggestions to `Tip`, warnings/cautions/pitfalls to `Warning`, "
        "and unrelated/decorative graphics to `Ignore`.\n"
        "- Output ONLY those `<index>|<role>` lines, nothing else."
    )
    user_text = "Identify the meaning of each icon shown on this Conventions page:\n" + "\n".join(icon_descriptions)
    raw = await post_vision_completion_async(
        page_jpg,
        system_prompt,
        user_text,
        llm_config=llm_config,
        temperature=0.0,
        max_tokens=1024,
    )
    out: dict[int, str] = {}
    valid = {"note": "Note", "tip": "Tip", "warning": "Warning", "caution": "Warning", "ignore": "Ignore"}
    for ln in (raw or "").splitlines():
        parts = [p.strip() for p in ln.split("|")]
        if len(parts) < 2:
            continue
        try:
            idx = int(re.sub(r"[^\d]", "", parts[0]))
        except ValueError:
            continue
        role = valid.get(parts[1].lower())
        if role:
            out[idx] = role
    return out


async def _complete_markdown_chat(
    messages: list[dict[str, str]],
    *,
    llm_config: LLMConfig | None,
    temperature: float,
    max_tokens: int,
    error_prefix: str,
) -> tuple[str, str, list[dict[str, str]]]:
    """Run a chat completion and return (rendered_html, raw_markdown, updated_history)."""
    raw_md = await post_chat_completion_async(
        {"messages": messages, "temperature": temperature, "max_tokens": max_tokens},
        llm_config=llm_config,
        error_prefix=error_prefix,
    )
    history = [*messages, {"role": "assistant", "content": raw_md}]
    rendered = PlainMarkdown(
        extras=["fenced-code-blocks", "tables", "strike", "task_list", "cuddled-lists", "code-friendly"],
    ).convert(raw_md)
    return rendered, raw_md, history


def _lang_clause(target_language: str) -> str:
    return "" if is_original_language(target_language) else f" Respond in {target_language}."


async def _run_lookup_prompt(
    user_msg: str,
    *,
    llm_config: LLMConfig | None,
    temperature: float,
    max_tokens: int,
    error_prefix: str,
) -> tuple[str, str, list[dict[str, str]]]:
    messages = [
        {"role": "system", "content": _LOOKUP_SYSTEM_PROMPT},
        {"role": "user", "content": user_msg},
    ]
    return await _complete_markdown_chat(
        messages,
        llm_config=llm_config,
        temperature=temperature,
        max_tokens=max_tokens,
        error_prefix=error_prefix,
    )


async def explain_selection_async(
    selection: str,
    context: str = "",
    target_language: str = DEFAULT_LANGUAGE,
    *,
    llm_config: LLMConfig | None = None,
) -> tuple[str, str, list[dict[str, str]]]:
    """Ask the LLM to define a word or explain a passage. Returns (html, raw_md, conversation_messages)."""
    sel = selection.strip()[:1200]
    ctx = context.strip()[:1500]
    lang = _lang_clause(target_language)
    if len(sel.split()) <= 3:
        instruction = f"Define the term `{sel}` briefly (1–3 sentences) as used in this context.{lang} Be direct and skip filler."
    else:
        instruction = (
            "Explain the following selected passage or code snippet clearly and concisely "
            f"(2–4 sentences, or short bullets if helpful) in the context of the book.{lang} "
            "Be direct and skip filler."
        )
    user_msg = f"{instruction}\n\nSelected text:\n{sel}"
    if ctx and ctx != sel:
        user_msg += f"\n\nSurrounding context:\n{ctx}"
    return await _run_lookup_prompt(
        user_msg,
        llm_config=llm_config,
        temperature=0.2,
        max_tokens=2048,
        error_prefix="Lookup failed",
    )


async def ask_lookup_followup_async(
    history: list[dict[str, str]],
    question: str,
    *,
    page_context: str = "",
    llm_config: LLMConfig | None = None,
) -> tuple[str, str, list[dict[str, str]]]:
    """Continue a lookup conversation with a user follow-up question."""
    q = question.strip()[:1000]
    if not q:
        return "", "", history
    msgs = list(history) if history else [{"role": "system", "content": _LOOKUP_SYSTEM_PROMPT}]
    user_content = q
    if page_context and len(msgs) <= 2:
        user_content += f"\n\nCurrent page excerpt:\n{page_context.strip()[:2000]}"
    msgs.append({"role": "user", "content": user_content})
    return await _complete_markdown_chat(
        msgs,
        llm_config=llm_config,
        temperature=0.25,
        max_tokens=2048,
        error_prefix="Follow-up failed",
    )


async def summarize_chapter_async(
    chapter_title: str,
    chapter_text: str,
    *,
    target_language: str = DEFAULT_LANGUAGE,
    llm_config: LLMConfig | None = None,
) -> tuple[str, str, list[dict[str, str]]]:
    """Summarize the current chapter's parsed text into a crisp bullet recap with follow-up history."""
    raw = chapter_text.strip()
    if len(raw) > 24000:
        cut = raw[:24000]
        last_break = max(cut.rfind("\n\n"), cut.rfind(". "), cut.rfind("! "), cut.rfind("? "))
        body = (cut[: last_break + 1].strip() if last_break > 12000 else cut.strip()) + "\n\n[Excerpt truncated due to length]"
    else:
        body = raw
    if not body:
        return "<p>No parsed text in this chapter yet.</p>", "", []
    user_msg = (
        f'Summarize the chapter "{chapter_title or "Current Chapter"}" into 4–6 concise, high-signal bullet points '
        f"covering the key concepts, takeaways, and any essential terms or commands.{_lang_clause(target_language)} "
        f"Be direct and skip filler.\n\nChapter text:\n{body}"
    )
    return await _run_lookup_prompt(
        user_msg,
        llm_config=llm_config,
        temperature=0.2,
        max_tokens=1536,
        error_prefix="Chapter recap failed",
    )


def _parse_refinement_decisions(
    raw: str,
    *,
    max_level: int,
    allowed_tags: tuple[str, ...],
) -> dict[int, tuple[int, str]]:
    """Parse `<idx>|<level>|<tag>` lines returned by text-only TOC/Index refinement prompts."""
    out: dict[int, tuple[int, str]] = {}
    for ln in (raw or "").splitlines():
        parts = [p.strip() for p in ln.strip().split("|")]
        if len(parts) < 3 or not parts[0].isdigit() or not parts[1].isdigit():
            continue
        idx = int(parts[0])
        lvl = max(0, min(max_level, int(parts[1])))
        tag = parts[2].upper()[:1]
        if tag in allowed_tags:
            out[idx] = (lvl, tag)
    return out


async def llm_refine_toc_items_async(
    rows_spec: list[tuple[int, int, str, str]],
    page_heading: str | None = None,
    *,
    llm_config: LLMConfig | None = None,
) -> dict[int, tuple[int, str]]:
    """Fast text-only LLM pass that classifies hierarchy levels (0..3) and heading/skip tags for extracted TOC rows."""
    if not rows_spec:
        return {}
    system_prompt = (
        "You analyze extracted Table of Contents lines from a book page and assign their true hierarchy.\n"
        "Each input line has the format: `<idx>|L<hint_level>|<title>|<page>`.\n"
        "For EVERY line, output ONE line: `<idx>|<level>|<tag>` where:\n"
        "- `<level>` is 0 (Part / Chapter / Appendix / top-level front or back matter), "
        "1 (major section like 1.1 or A.2), 2 (subsection like 1.1.1 or A.9.1 or nested sub-topic), "
        "or 3 (deep sub-subsection).\n"
        "- `<tag>` is strictly one of:\n"
        "  - `H`: prominent top-level divider/chapter/part/appendix heading\n"
        "  - `N`: normal TOC entry (including chapters listed as sub-items under an Appendix like 'References')\n"
        "  - `S`: skip (running page header/footer, date/filename stamp, or non-TOC body prose starting after the TOC)\n"
        "- Use numbering (1., 1.1, 1.1.1, A.4, A.9.1), indent hints (L0..L3), and semantic context together.\n"
        "- Output ONLY `<idx>|<level>|<tag>` lines, nothing else."
    )
    lines = [f"{idx}|L{lvl}|{title}|{pg}" for idx, lvl, title, pg in rows_spec]
    user_text = (f"Page heading: {page_heading}\n" if page_heading else "") + "\n".join(lines)
    raw = await post_chat_completion_async(
        {
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_text},
            ],
            "temperature": 0.0,
            "max_tokens": min(2048, max(768, len(rows_spec) * 18)),
        },
        llm_config=llm_config,
        error_prefix="TOC text refinement failed",
        max_retries=0,
    )
    return _parse_refinement_decisions(raw, max_level=3, allowed_tags=("H", "N", "S"))


async def llm_refine_index_entries_async(
    rows_spec: list[tuple[int, str, int, str, str]],
    *,
    llm_config: LLMConfig | None = None,
) -> dict[int, tuple[int, str]]:
    """Fast text-only LLM pass that refines Back-of-Book Index hierarchy, wrapped continuations, and noise rows."""
    if not rows_spec:
        return {}
    system_prompt = (
        "You analyze extracted Back-of-Book Index lines and assign clean hierarchy and continuation merges.\n"
        "Each input line has the format: `<idx>|<H|E>|L<hint_level>|<text>|<refs>`.\n"
        "For EVERY line, output ONE line: `<idx>|<level>|<tag>` where:\n"
        "- `<level>` is 0 (letter header or main term), 1 (sub-entry under a main term), or 2 (nested sub-sub-entry).\n"
        "- `<tag>` is strictly one of:\n"
        "  - `H`: alphabet/section header (e.g. 'A', 'B', 'Symbols')\n"
        "  - `E`: index entry (main term or sub-entry)\n"
        "  - `M`: wrapped continuation of the immediately preceding entry (e.g. broken phrase, trailing page numbers, or 'see also ...')\n"
        "  - `S`: skip (running page header/footer or non-index artifact)\n"
        "- Output ONLY `<idx>|<level>|<tag>` lines, nothing else."
    )
    lines = [f"{idx}|{kind}|L{lvl}|{text}|{refs}" for idx, kind, lvl, text, refs in rows_spec]
    raw = await post_chat_completion_async(
        {
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": "\n".join(lines)},
            ],
            "temperature": 0.0,
            "max_tokens": min(2560, max(768, len(rows_spec) * 18)),
        },
        llm_config=llm_config,
        error_prefix="Index text refinement failed",
        max_retries=0,
    )
    return _parse_refinement_decisions(raw, max_level=2, allowed_tags=("H", "E", "M", "S"))


async def llm_format_glossary_page_async(
    raw_text: str,
    target_language: str = DEFAULT_LANGUAGE,
    *,
    llm_config: LLMConfig | None = None,
) -> str:
    """Fast text-only LLM pass that formats a digital Glossary page into clean Term/Definition Markdown."""
    translate_clause = (
        "Keep every term and definition in its original language."
        if is_original_language(target_language)
        else f"Translate definitions naturally into {target_language} (keep technical terms/acronyms clear)."
    )
    system_prompt = (
        "You format a book's Glossary page from extracted text into clean, readable Markdown.\n"
        "- If the page begins with a title like 'Glossary', emit `## Glossary`.\n"
        "- If there are alphabetical section headers (A, B, C...), emit `### A`, `### B`, etc.\n"
        "- Format each glossary entry as a standalone paragraph: `**Term** — Definition text.`\n"
        "- Merge wrapped multi-line definitions into smooth single paragraphs and de-hyphenate split words.\n"
        "- Omit running page headers, footers, and standalone page numbers.\n"
        f"- {translate_clause}\n"
        "- Output ONLY raw Markdown—no commentary and no surrounding ```markdown fence."
    )
    return await post_chat_completion_async(
        {
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": raw_text},
            ],
            "temperature": 0.05,
            "max_tokens": 4096,
            "frequency_penalty": 0.1,
        },
        llm_config=llm_config,
        error_prefix="Glossary text formatting failed",
        max_retries=0,
    )
