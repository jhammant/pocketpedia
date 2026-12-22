import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from fixtures import ARTICLES
from pocketpedia.build import CORPUS, build_articles
from pocketpedia.cli import main
from pocketpedia.config import data_dir, embed_url
from pocketpedia.download import SHARD_MANIFEST
from pocketpedia.mcp_server import Server, serve
from pocketpedia.retrieve import EmbeddingError


class CLITests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.home = Path(cls.temp.name)
        with contextlib.redirect_stderr(io.StringIO()):
            build_articles(ARTICLES, cls.home / "index")

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def run_cli(self, *args):
        stdout, stderr = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            code = main(list(args))
        return code, stdout.getvalue(), stderr.getvalue()

    def test_search_console_entry_point(self):
        executable = Path(sys.executable).parent / "pocketpedia"
        command = str(executable) if executable.exists() else shutil.which("pocketpedia")
        self.assertIsNotNone(command, "Install the package before running tests: pip install -e .")
        result = subprocess.run(
            [
                command,
                "search",
                "Who directed Pixels?",
                "--retrieval",
                "v1",
                "--json",
                "--data-dir",
                str(self.home),
            ],
            capture_output=True,
            text=True,
            timeout=20,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)[0]["title"], "Pixels")
        self.assertEqual(result.stderr, "")

    def test_options_before_subcommand_and_read_limit(self):
        code, stdout, stderr = self.run_cli(
            "--data-dir", str(self.home), "read", "pixels", "--max-chars", "12"
        )
        self.assertEqual(code, 0, stderr)
        self.assertEqual(stdout, "Pixels\n\nPixels are t\n")

    def test_doctor_with_unavailable_embeddings(self):
        with patch("pocketpedia.cli.request_embeddings", side_effect=EmbeddingError("offline")):
            code, stdout, stderr = self.run_cli("doctor", "--data-dir", str(self.home))
        self.assertEqual(code, 0, stderr)
        self.assertIn("Articles: 20", stdout)
        self.assertIn("Embeddings: unavailable", stdout)
        self.assertIn("bytes", stdout)

    def test_doctor_rejects_index_without_corpus_manifest(self):
        with tempfile.TemporaryDirectory() as temp:
            home = Path(temp)
            with contextlib.redirect_stderr(io.StringIO()):
                build_articles(ARTICLES, home / "index")
            (home / "index/build_stats.json").write_text("{}\n")
            with patch("pocketpedia.cli.request_embeddings", side_effect=EmbeddingError("offline")):
                code, stdout, stderr = self.run_cli("doctor", "--data-dir", temp)
            self.assertEqual(code, 1, stderr)
            self.assertIn("Corpus: UNKNOWN", stdout)

    def test_doctor_rejects_unverified_shard_names(self):
        with tempfile.TemporaryDirectory() as temp:
            home = Path(temp)
            with contextlib.redirect_stderr(io.StringIO()):
                stats = build_articles(ARTICLES, home / "index")
            stats["corpus"] = {"kind": CORPUS, "partial": False, "shards": list(SHARD_MANIFEST)}
            (home / "index/build_stats.json").write_text(json.dumps(stats))

            with patch("pocketpedia.cli.request_embeddings", side_effect=EmbeddingError("offline")):
                code, stdout, stderr = self.run_cli("doctor", "--data-dir", temp)

            self.assertEqual(code, 1, stderr)
            self.assertIn("Corpus: UNKNOWN", stdout)
            self.assertNotIn("Corpus: complete", stdout)

    def test_missing_index_is_actionable(self):
        code, stdout, stderr = self.run_cli(
            "search", "Pixels", "--data-dir", str(self.home / "missing")
        )
        self.assertEqual(code, 1)
        self.assertIn("pocketpedia build", stderr)
        self.assertNotIn("Traceback", stderr)

    def test_missing_doctor_fails(self):
        with patch("pocketpedia.cli.request_embeddings", side_effect=EmbeddingError("offline")):
            code, stdout, _ = self.run_cli("doctor", "--data-dir", str(self.home / "missing"))
        self.assertEqual(code, 1)
        self.assertIn("MISSING", stdout)

    def test_environment_precedence(self):
        with patch.dict(
            os.environ,
            {
                "POCKETPEDIA_HOME": str(self.home),
                "POCKETPEDIA_EMBED_URL": "http://example.invalid/v1/",
            },
        ):
            self.assertEqual(data_dir(), self.home)
            self.assertEqual(data_dir("/tmp/explicit"), Path("/tmp/explicit"))
            self.assertEqual(embed_url(), "http://example.invalid/v1")
            self.assertEqual(embed_url("http://explicit.invalid/v1/"), "http://explicit.invalid/v1")
            code, stdout, stderr = self.run_cli("search", "Pixels", "--retrieval", "v1", "-k", "1")
        self.assertEqual(code, 0, stderr)
        self.assertIn("[1] Pixels", stdout)

    def test_build_extra_is_lazy_and_error_is_clear(self):
        with patch.dict(sys.modules, {"pyarrow": None, "pyarrow.parquet": None}):
            code, _, stderr = self.run_cli(
                "search", "Pixels", "--retrieval", "v1", "--data-dir", str(self.home)
            )
            self.assertEqual(code, 0, stderr)
            code, _, stderr = self.run_cli("build", "--data-dir", str(self.home / "empty"))
            self.assertEqual(code, 1)
            self.assertIn('pip install "pocketpedia[build]"', stderr)

    def test_cli_build_from_tiny_parquet(self):
        try:
            import pyarrow as pa
            import pyarrow.parquet as pq
        except ImportError:
            self.skipTest("optional build extra is not installed")
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            source = directory / "parquet"
            source.mkdir()
            table = pa.table(
                {
                    "id": [str(i) for i, _, _ in ARTICLES],
                    "title": [t for _, t, _ in ARTICLES],
                    "text": [x for _, _, x in ARTICLES],
                }
            )
            pq.write_table(table, source / "fixture.parquet")
            code, output, stderr = self.run_cli(
                "build", "--parquet", str(source), "--out", str(directory / "index")
            )
            self.assertEqual(code, 1)
            self.assertIn("--allow-partial", stderr)
            code, output, stderr = self.run_cli(
                "build",
                "--parquet",
                str(source),
                "--out",
                str(directory / "index"),
                "--allow-partial",
            )
            self.assertEqual(code, 0, stderr)
            self.assertIn("Built 20 articles", output)
            stats = json.loads((directory / "index/build_stats.json").read_text())
            self.assertTrue(stats["corpus"]["partial"])
            self.assertEqual(stats["corpus"]["shards"], ["fixture.parquet"])
            code, output, stderr = self.run_cli(
                "search", "Pixels", "--retrieval", "v1", "--data-dir", temp
            )
            self.assertEqual(code, 0, stderr)
            self.assertIn("[1] Pixels", output)

    def test_standard_build_rejects_41_tiny_shards_with_correct_names(self):
        try:
            import pyarrow as pa
            import pyarrow.parquet as pq
        except ImportError:
            self.skipTest("optional build extra is not installed")
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / "wikipedia"
            source.mkdir()
            for i, name in enumerate(SHARD_MANIFEST, 1):
                table = pa.table({"id": [i], "title": [f"Title {i}"], "text": ["Tiny"]})
                pq.write_table(table, source / name)

            code, _, stderr = self.run_cli("build", "--data-dir", temp)

            self.assertEqual(code, 1)
            self.assertIn("Incomplete shard", stderr)
            self.assertFalse((Path(temp) / "index").exists())

    def test_standard_build_checks_every_shard_before_reading_any(self):
        try:
            import pyarrow as pa
            import pyarrow.parquet as pq
        except ImportError:
            self.skipTest("optional build extra is not installed")
        with tempfile.TemporaryDirectory() as temp, patch.dict(SHARD_MANIFEST, clear=True):
            source = Path(temp) / "wikipedia"
            source.mkdir()
            for i, name in enumerate(("first.parquet", "last.parquet"), 1):
                shard = source / name
                pq.write_table(pa.table({"id": [i], "title": ["T"], "text": ["x"]}), shard)
                digest = hashlib.sha256(shard.read_bytes()).hexdigest()
                SHARD_MANIFEST[name] = {"size": shard.stat().st_size, "sha256": digest}
            SHARD_MANIFEST["last.parquet"]["sha256"] = "0" * 64

            with patch("pyarrow.parquet.ParquetFile") as opened:
                code, _, stderr = self.run_cli("build", "--data-dir", temp)

            self.assertEqual(code, 1)
            self.assertIn("Checksum mismatch for last.parquet; run pocketpedia download", stderr)
            opened.assert_not_called()

    def test_standard_build_checks_hash_and_records_verified_manifest(self):
        try:
            import pyarrow as pa
            import pyarrow.parquet as pq
        except ImportError:
            self.skipTest("optional build extra is not installed")
        with (
            tempfile.TemporaryDirectory() as temp,
            patch.dict(SHARD_MANIFEST, clear=True),
            patch("pocketpedia.cli.request_embeddings", side_effect=EmbeddingError("offline")),
        ):
            source = Path(temp) / "wikipedia"
            source.mkdir()
            shard = source / "fixture.parquet"
            pq.write_table(pa.table({"id": [1], "title": ["Title"], "text": ["Tiny"]}), shard)
            SHARD_MANIFEST[shard.name] = {"size": shard.stat().st_size, "sha256": "0" * 64}

            code, _, stderr = self.run_cli("build", "--data-dir", temp)

            self.assertEqual(code, 1)
            self.assertIn("Checksum mismatch", stderr)
            self.assertFalse((Path(temp) / "index").exists())

            SHARD_MANIFEST[shard.name]["sha256"] = hashlib.sha256(shard.read_bytes()).hexdigest()
            code, _, stderr = self.run_cli("build", "--data-dir", temp)
            self.assertEqual(code, 0, stderr)
            shard.unlink()  # doctor should only need the recorded verification.
            code, output, stderr = self.run_cli("doctor", "--data-dir", temp)
            self.assertEqual(code, 0, stderr)
            self.assertIn("Corpus: complete", output)

            SHARD_MANIFEST[shard.name]["sha256"] = "0" * 64
            code, output, stderr = self.run_cli("doctor", "--data-dir", temp)
            self.assertEqual(code, 1, stderr)
            self.assertIn("Corpus: UNKNOWN", output)


class MCPTests(unittest.TestCase):
    def test_round_trip_subprocess(self):
        with tempfile.TemporaryDirectory() as temp:
            with contextlib.redirect_stderr(io.StringIO()):
                build_articles(ARTICLES, Path(temp) / "index")
            executable = Path(sys.executable).parent / "pocketpedia"
            command = str(executable) if executable.exists() else shutil.which("pocketpedia")
            self.assertIsNotNone(command, "Install pocketpedia before running the MCP test")
            requests = [
                {
                    "id": 1,
                    "method": "initialize",
                    "params": {
                        "protocolVersion": "2025-06-18",
                        "capabilities": {},
                        "clientInfo": {"name": "unittest", "version": "1"},
                    },
                },
                {"method": "notifications/initialized"},
                {"id": 2, "method": "tools/list"},
                {
                    "id": 3,
                    "method": "tools/call",
                    "params": {
                        "name": "wikipedia_search",
                        "arguments": {"query": "Who directed Pixels?", "k": 2},
                    },
                },
                {
                    "id": 4,
                    "method": "tools/call",
                    "params": {
                        "name": "wikipedia_read",
                        "arguments": {"title": "café lumen", "max_chars": 12, "offset": 7},
                    },
                },
                {
                    "id": 5,
                    "method": "tools/call",
                    "params": {"name": "wikipedia_lookup", "arguments": {"title": "mIRA vALE"}},
                },
                {
                    "id": 6,
                    "method": "tools/call",
                    "params": {"name": "wikipedia_read", "arguments": {"title": "missing"}},
                },
                {
                    "id": 7,
                    "method": "tools/call",
                    "params": {"name": "wikipedia_search", "arguments": {"query": "Pixels"}},
                },
                {"id": 8, "method": "ping"},
            ]
            wire = "".join(json.dumps({"jsonrpc": "2.0", **request}) + "\n" for request in requests)
            # An unsupported URL scheme forces the real fallback without opening a socket.
            process = subprocess.run(
                [command, "mcp", "--data-dir", temp, "--embed-url", "offline://unavailable/v1"],
                input=wire,
                text=True,
                capture_output=True,
                timeout=30,
            )
            self.assertEqual(process.returncode, 0, process.stderr)
            replies = [json.loads(line) for line in process.stdout.splitlines()]
            self.assertEqual([r["id"] for r in replies], list(range(1, 9)))
            self.assertTrue(all(r["jsonrpc"] == "2.0" for r in replies))
            self.assertEqual(replies[0]["result"]["protocolVersion"], "2025-06-18")
            self.assertEqual(
                {t["name"] for t in replies[1]["result"]["tools"]},
                {"wikipedia_search", "wikipedia_read", "wikipedia_lookup"},
            )
            for tool in replies[1]["result"]["tools"]:
                if tool["name"] in ("wikipedia_read", "wikipedia_lookup"):
                    with self.subTest(tool=tool["name"]):
                        self.assertIn("Exact case", tool["description"])
                        self.assertIn("ambiguous", tool["description"])
            search = replies[2]["result"]
            self.assertFalse(search["isError"])
            self.assertEqual(len(search["structuredContent"]["passages"]), 2)
            self.assertEqual(search["structuredContent"]["retrieval"], "v1")
            self.assertIn("lower-recall v1", search["structuredContent"]["warning"])
            self.assertEqual(json.loads(search["content"][0]["text"]), search["structuredContent"])
            self.assertEqual(
                replies[3]["result"]["structuredContent"]["text"], ARTICLES[9][2][7:19]
            )
            self.assertEqual(replies[4]["result"]["structuredContent"]["title"], "Mira Vale")
            self.assertTrue(replies[5]["result"]["isError"])
            self.assertEqual(replies[7]["result"], {})
            self.assertEqual(process.stderr.count("falling back to v1"), 1)

    def test_protocol_errors_and_lifecycle(self):
        server = Server("missing")

        def call(**message):
            return server.handle({"jsonrpc": "2.0", **message})

        self.assertEqual(call(id=1, method="tools/list")["error"]["code"], -32000)
        self.assertEqual(call(id=2, method="initialize", params={})["error"]["code"], -32602)
        result = call(id=3, method="initialize", params={"protocolVersion": "unknown"})
        self.assertEqual(result["result"]["protocolVersion"], "2025-06-18")
        self.assertEqual(call(id=4, method="tools/list")["error"]["code"], -32000)
        self.assertIsNone(call(method="notifications/initialized"))
        self.assertEqual(call(id=5, method="unknown")["error"]["code"], -32601)
        self.assertEqual(call(id=6, method="ping", params=[])["error"]["code"], -32602)
        self.assertIsNone(call(method="notifications/unknown"))

    def test_tool_errors_stay_tool_results(self):
        server = Server("missing")
        with contextlib.redirect_stderr(io.StringIO()):
            for name, args in [
                ("unknown", {}),
                ("wikipedia_search", {}),
                ("wikipedia_read", {"title": "Pixels", "offset": -1}),
                ("wikipedia_search", {"query": "Pixels", "k": True}),
                ("wikipedia_lookup", {"title": "Pixels"}),
            ]:
                with self.subTest(name=name, args=args):
                    self.assertTrue(server.call_tool(name, args)["isError"])

    def test_malformed_json_does_not_kill_server(self):
        stdin = io.StringIO('broken\n[]\n{"jsonrpc":"2.0","id":1,"method":"ping"}\n')
        stdout = io.StringIO()
        serve("missing", stdin=stdin, stdout=stdout)
        replies = [json.loads(line) for line in stdout.getvalue().splitlines()]
        self.assertEqual(replies[0]["error"]["code"], -32700)
        self.assertEqual(replies[1]["error"]["code"], -32600)
        self.assertEqual(replies[2]["result"], {})
