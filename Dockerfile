FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MINREADER_HOST=0.0.0.0 \
    MINREADER_PORT=7777 \
    MINREADER_DATA_DIR=/data/cache \
    HF_HOME=/data/cache/huggingface

WORKDIR /app

# libsndfile1 is required by the Python soundfile package
RUN apt-get update \
    && apt-get install -y --no-install-recommends libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

# Install Python dependencies first so code edits reuse this cached layer
COPY pyproject.toml ./
RUN uv pip install --system --no-cache -r pyproject.toml \
    --extra-index-url https://download.pytorch.org/whl/cpu \
    --index-strategy unsafe-best-match

COPY config.py exporter.py hardcover.py llm.py main.py models.py parser.py pdf_code.py pdf_layout.py pdf_profile.py routes.py storage.py structured_pages.py tts.py ./
COPY reader_ui ./reader_ui
COPY static ./static

RUN mkdir -p /data/cache/books /data/cache/voices /data/cache/huggingface

EXPOSE 7777

CMD ["python", "main.py"]
