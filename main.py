"""minReader — Local PDF & EPUB Read-Along Web App (NiceGUI + Kyutai Pocket TTS)."""

from __future__ import annotations

import argparse
import logging
import os

from nicegui import ui

import config
from reader_ui import ReaderSession
from routes import register_routes

if not logging.getLogger().handlers:
    config.configure_logging()
logger = logging.getLogger("minreader")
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
        "--log-level",
        default=config.DEFAULT_LOG_LEVEL,
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        type=str.upper,
        help=f"Logging verbosity (default: {config.DEFAULT_LOG_LEVEL} or MINREADER_LOG_LEVEL)",
    )
    parser.add_argument(
        "--open",
        action="store_true",
        help="Automatically open the reader in your default web browser",
    )
    return parser.parse_args()


if __name__ in {"__main__", "__mp_main__"}:
    args = _parse_args()
    if args.log_level != config.DEFAULT_LOG_LEVEL or not logging.getLogger().handlers:
        config.configure_logging(args.log_level)
    if args.llm_url:
        os.environ["MINREADER_LLM_URL"] = args.llm_url
        config.DEFAULT_LLM_URL = args.llm_url
    logger.info(
        "Starting minReader on http://%s:%d (llm=%s, parallel=%d)",
        args.host,
        args.port,
        config.DEFAULT_LLM_URL,
        config.LLM_PARALLEL,
    )
    ui.run(
        title="minReader",
        host=args.host,
        port=args.port,
        reload=False,
        show=args.open,
        show_welcome_message=False,
        uvicorn_logging_level="warning",
        log_config=None,
    )
