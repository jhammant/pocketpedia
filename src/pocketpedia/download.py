"""Resumable downloads of the 41 English Wikipedia 20231101 parquet shards."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
from http.client import HTTPException
from importlib.resources import files
import json
from pathlib import Path
import re
import sys
import time
import urllib.error
import urllib.request

BASE = "https://huggingface.co/datasets/wikimedia/wikipedia/resolve/main/20231101.en"
SHARD_MANIFEST = json.loads(files("pocketpedia").joinpath("shard_manifest.json").read_text())[
    "shards"
]
SHARDS = len(SHARD_MANIFEST)
CHUNK = 1024 * 1024


class ShardMismatch(OSError):
    """The file was readable but did not match the published manifest."""


def verify_shard(path, name):
    expected = SHARD_MANIFEST[name]
    size = path.stat().st_size
    if size != expected["size"]:
        raise ShardMismatch(
            f"Incomplete shard {name}: expected {expected['size']} bytes, got {size}"
        )
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(CHUNK):
            digest.update(chunk)
    if digest.hexdigest() != expected["sha256"]:
        raise ShardMismatch(f"Checksum mismatch for {name}")


def download_shard(directory, number, retries=5):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    name = f"train-{number:05d}-of-{SHARDS:05d}.parquet"
    dest = directory / name
    part = directory / (name + ".part")
    if dest.is_file():
        try:
            verify_shard(dest, name)
        except ShardMismatch as exc:
            print(f"{exc}. Downloading a replacement.", file=sys.stderr, flush=True)
        else:
            print(f"{name}: already present", file=sys.stderr, flush=True)
            return dest
    if part.is_file() and part.stat().st_size >= SHARD_MANIFEST[name]["size"]:
        try:
            verify_shard(part, name)
        except ShardMismatch as exc:
            # Resuming cannot repair a full-size file, so start this shard again.
            print(f"{exc}. Discarding {part}.", file=sys.stderr, flush=True)
            part.unlink()
        else:
            part.replace(dest)
            return dest
    for attempt in range(retries + 1):
        offset = part.stat().st_size if part.exists() else 0
        headers = {"Range": f"bytes={offset}-"} if offset else {}
        req = urllib.request.Request(f"{BASE}/{name}", headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                if resp.status == 206:
                    span = re.fullmatch(
                        r"bytes (\d+)-(\d+)/(\d+)", resp.headers.get("Content-Range", "")
                    )
                    if not span or int(span[1]) != offset or int(span[2]) + 1 != int(span[3]):
                        raise OSError("Server returned an unexpected byte range")
                    total, mode = int(span[3]), "ab"
                elif resp.status == 200:
                    # A server may ignore Range. Restart instead of appending a second copy.
                    offset, mode = 0, "wb"
                    length = resp.headers.get("Content-Length")
                    total = int(length) if length is not None else None
                else:
                    raise OSError(f"Unexpected HTTP status {resp.status}")
                received, last = offset, time.monotonic()
                print(f"{name}: starting at {offset / 1e6:.1f} MB", file=sys.stderr, flush=True)
                with part.open(mode) as output:
                    while chunk := resp.read(CHUNK):
                        output.write(chunk)
                        received += len(chunk)
                        if time.monotonic() - last >= 2:
                            size = f" / {total / 1e6:.1f}" if total is not None else ""
                            print(
                                f"{name}: {received / 1e6:.1f}{size} MB",
                                file=sys.stderr,
                                flush=True,
                            )
                            last = time.monotonic()
                if total is not None and received != total:
                    raise OSError(f"Incomplete shard: received {received} of {total} bytes")
            verify_shard(part, name)
            part.replace(dest)
            print(f"{name}: done ({received / 1e6:.1f} MB)", file=sys.stderr, flush=True)
            return dest
        except (OSError, HTTPException) as exc:
            if isinstance(exc, urllib.error.HTTPError):
                exc.close()
            unusable = (
                isinstance(exc, ShardMismatch)
                and part.stat().st_size >= SHARD_MANIFEST[name]["size"]
            )
            if unusable and offset == 0:
                # The server sent a whole file that differs from the manifest. Downloading
                # hundreds of megabytes again straight away would give the same result.
                raise OSError(
                    f"Download failed for {name}: {exc}. The published file may have changed."
                ) from exc
            if attempt == retries:
                raise OSError(f"Download failed for {name}: {exc}") from exc
            if unusable:
                part.unlink()  # The earlier part was damaged; fetch the whole shard once.
            print(f"{name}: retry {attempt + 1}/{retries}", file=sys.stderr, flush=True)
            time.sleep(min(2**attempt, 30))


def download(directory):
    with ThreadPoolExecutor(max_workers=3) as executor:
        return list(executor.map(lambda n: download_shard(directory, n), range(SHARDS)))
