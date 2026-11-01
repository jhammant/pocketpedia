"""Runtime paths and embedding defaults."""

import os
from pathlib import Path

EMBED_URL = "http://localhost:1234/v1"
EMBED_MODEL = "text-embedding-nomic-embed-text-v1.5"


def data_dir(value=None):
    return Path(value or os.environ.get("POCKETPEDIA_HOME") or "~/.pocketpedia").expanduser()


def embed_url(value=None):
    url = value or os.environ.get("POCKETPEDIA_EMBED_URL") or EMBED_URL
    return url.rstrip("/")
