"""minReader — Local PDF & EPUB Read-Along Web App (NiceGUI + Kyutai Pocket TTS)."""

from __future__ import annotations

import argparse
import logging
import os

from nicegui import ui

import config
from reader_ui import ReaderSession
from routes import register_routes

logging.basicConfig(level=logging.INFO)
register_routes()


@ui.page("/")
async def reader_page() -> None:
    """Mount a fresh per-tab ReaderSession."""
    ReaderSession().mount()


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="minReader — Local PDF & EPUB Read-Along Web App")
    parser.add_argument(
        "--host",
        default=os.environ.get("MINREADER_HOST", "127.0.0.1"),
        help="Host interface to bind (default: 127.0.0.1 or MINREADER_HOST)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.environ.get("MINREADER_PORT", "7777")),
        help="Port to serve the web UI on (default: 7777 or MINREADER_PORT)",
    )
    parser.add_argument(
        "--llm-url",
        default=None,
        help=f"Default llama.cpp server URL for PDF parsing (default: {config.DEFAULT_LLM_URL} or MINREADER_LLM_URL)",
    )
    parser.add_argument(
        "--open",
        action="store_true",
        help="Automatically open the reader in your default web browser",
    )
    return parser.parse_args()


if __name__ in {"__main__", "__mp_main__"}:
    args = _parse_args()
    if args.llm_url:
        os.environ["MINREADER_LLM_URL"] = args.llm_url
        config.DEFAULT_LLM_URL = args.llm_url
    ui.run(
        title="minReader",
        host=args.host,
        port=args.port,
        reload=False,
        show=args.open,
    )
