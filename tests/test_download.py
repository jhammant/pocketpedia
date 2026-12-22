import contextlib
import hashlib
import io
from pathlib import Path
import tempfile
import unittest
import urllib.error
from unittest.mock import patch

from pocketpedia.download import download, download_shard


def response(body, status=200, headers=None):
    result = io.BytesIO(body)
    result.status = status
    result.headers = headers if headers is not None else {"Content-Length": str(len(body))}
    return result


class DownloadTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)
        self.dest = self.directory / "train-00000-of-00041.parquet"
        self.part = self.dest.with_suffix(".parquet.part")
        manifest = {self.dest.name: {"size": 6, "sha256": hashlib.sha256(b"abcdef").hexdigest()}}
        patcher = patch("pocketpedia.download.SHARD_MANIFEST", manifest)
        patcher.start()
        self.addCleanup(patcher.stop)
        stderr = contextlib.redirect_stderr(io.StringIO())
        stderr.__enter__()
        self.addCleanup(stderr.__exit__, None, None, None)

    def test_download_and_skip_complete(self):
        with patch(
            "pocketpedia.download.urllib.request.urlopen", return_value=response(b"abcdef")
        ) as request:
            self.assertEqual(download_shard(self.directory, 0), self.dest)
            download_shard(self.directory, 0)
        self.assertEqual(self.dest.read_bytes(), b"abcdef")
        self.assertFalse(self.part.exists())
        self.assertEqual(request.call_count, 1)
        self.assertTrue(
            request.call_args.args[0].full_url.endswith("20231101.en/train-00000-of-00041.parquet")
        )

    def test_download_repairs_truncated_and_corrupt_destinations(self):
        for corrupt in (b"abc", b"abcdeX"):
            with self.subTest(corrupt=corrupt):
                self.dest.write_bytes(corrupt)

                with patch(
                    "pocketpedia.download.urllib.request.urlopen", return_value=response(b"abcdef")
                ) as request:
                    download_shard(self.directory, 0)

                request.assert_called_once()
                self.assertEqual(self.dest.read_bytes(), b"abcdef")
                self.assertFalse(self.part.exists())

    def test_failed_repair_does_not_replace_existing_file(self):
        self.dest.write_bytes(b"abc")

        with (
            patch("pocketpedia.download.urllib.request.urlopen", return_value=response(b"abcdeX")),
            self.assertRaisesRegex(OSError, "Checksum mismatch"),
        ):
            download_shard(self.directory, 0, retries=0)

        self.assertEqual(self.dest.read_bytes(), b"abc")
        self.assertEqual(self.part.read_bytes(), b"abcdeX")

    def test_resume_with_range(self):
        self.part.write_bytes(b"abc")
        with patch(
            "pocketpedia.download.urllib.request.urlopen",
            return_value=response(b"def", 206, {"Content-Range": "bytes 3-5/6"}),
        ) as request:
            download_shard(self.directory, 0)
        self.assertEqual(request.call_args.args[0].get_header("Range"), "bytes=3-")
        self.assertEqual(self.dest.read_bytes(), b"abcdef")

    def test_range_ignored_restarts_cleanly(self):
        self.part.write_bytes(b"abc")
        with patch("pocketpedia.download.urllib.request.urlopen", return_value=response(b"abcdef")):
            download_shard(self.directory, 0)
        self.assertEqual(self.dest.read_bytes(), b"abcdef")

    def test_incomplete_download_remains_resumable(self):
        with patch(
            "pocketpedia.download.urllib.request.urlopen",
            return_value=response(b"abc", headers={"Content-Length": "6"}),
        ):
            with self.assertRaisesRegex(OSError, "Incomplete shard"):
                download_shard(self.directory, 0, retries=0)
        self.assertEqual(self.part.read_bytes(), b"abc")
        self.assertFalse(self.dest.exists())

    def test_truncated_response_without_length_remains_partial(self):
        with patch(
            "pocketpedia.download.urllib.request.urlopen",
            return_value=response(b"abc", headers={}),
        ):
            with self.assertRaisesRegex(OSError, "Incomplete shard"):
                download_shard(self.directory, 0, retries=0)
        self.assertEqual(self.part.read_bytes(), b"abc")
        self.assertFalse(self.dest.exists())

    def test_checksum_mismatch_remains_partial(self):
        with patch("pocketpedia.download.urllib.request.urlopen", return_value=response(b"abcdeX")):
            with self.assertRaisesRegex(OSError, "Checksum mismatch"):
                download_shard(self.directory, 0, retries=0)
        self.assertEqual(self.part.read_bytes(), b"abcdeX")
        self.assertFalse(self.dest.exists())

    def test_retry_resumes_partial_response(self):
        responses = [
            response(b"abc", headers={"Content-Length": "6"}),
            response(b"def", 206, {"Content-Range": "bytes 3-5/6"}),
        ]
        with (
            patch("pocketpedia.download.urllib.request.urlopen", side_effect=responses),
            patch("pocketpedia.download.time.sleep"),
        ):
            download_shard(self.directory, 0)
        self.assertEqual(self.dest.read_bytes(), b"abcdef")

    def test_wrong_range_does_not_corrupt_partial_file(self):
        self.part.write_bytes(b"abc")
        with patch(
            "pocketpedia.download.urllib.request.urlopen",
            return_value=response(b"ef", 206, {"Content-Range": "bytes 4-5/6"}),
        ):
            with self.assertRaisesRegex(OSError, "unexpected byte range"):
                download_shard(self.directory, 0, retries=0)
        self.assertEqual(self.part.read_bytes(), b"abc")

    def test_complete_partial_finishes_without_a_request(self):
        self.part.write_bytes(b"abcdef")
        with patch("pocketpedia.download.urllib.request.urlopen") as request:
            download_shard(self.directory, 0)
        request.assert_not_called()
        self.assertEqual(self.dest.read_bytes(), b"abcdef")
        self.assertFalse(self.part.exists())

    def test_damaged_full_size_partial_is_downloaded_again(self):
        for damaged in (b"abcdeX", b"abcdefgh"):
            with self.subTest(damaged=damaged):
                self.dest.unlink(missing_ok=True)
                self.part.write_bytes(damaged)
                with patch(
                    "pocketpedia.download.urllib.request.urlopen", return_value=response(b"abcdef")
                ) as request:
                    download_shard(self.directory, 0, retries=0)
                self.assertIsNone(request.call_args.args[0].get_header("Range"))
                self.assertEqual(self.dest.read_bytes(), b"abcdef")
                self.assertFalse(self.part.exists())

    def test_damaged_resumed_prefix_restarts_from_the_beginning(self):
        self.part.write_bytes(b"Xbc")
        responses = [
            response(b"def", 206, {"Content-Range": "bytes 3-5/6"}),
            response(b"abcdef"),
        ]
        with (
            patch("pocketpedia.download.urllib.request.urlopen", side_effect=responses) as request,
            patch("pocketpedia.download.time.sleep"),
        ):
            download_shard(self.directory, 0, retries=1)
        self.assertIsNone(request.call_args.args[0].get_header("Range"))
        self.assertEqual(self.dest.read_bytes(), b"abcdef")

    def test_whole_file_that_differs_from_the_manifest_is_not_fetched_repeatedly(self):
        with (
            patch(
                "pocketpedia.download.urllib.request.urlopen",
                side_effect=lambda *args, **kwargs: response(b"abcdeX"),
            ) as request,
            patch("pocketpedia.download.time.sleep"),
            self.assertRaisesRegex(OSError, "published file may have changed"),
        ):
            download_shard(self.directory, 0)
        self.assertEqual(request.call_count, 1)
        self.assertFalse(self.dest.exists())

    def test_http_error_is_retried(self):
        error = urllib.error.HTTPError("https://example.invalid", 503, "busy", {}, io.BytesIO())
        with (
            patch(
                "pocketpedia.download.urllib.request.urlopen",
                side_effect=[error, response(b"abcdef")],
            ),
            patch("pocketpedia.download.time.sleep"),
        ):
            download_shard(self.directory, 0, retries=1)
        self.assertEqual(self.dest.read_bytes(), b"abcdef")

    def test_all_41_shards_are_scheduled(self):
        with patch(
            "pocketpedia.download.download_shard", side_effect=lambda directory, number: number
        ) as shard:
            results = download(self.directory)
        self.assertEqual(results, list(range(41)))
        self.assertEqual(shard.call_count, 41)
