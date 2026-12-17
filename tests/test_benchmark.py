import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from pocketpedia import retrieve


class BenchmarkTests(unittest.TestCase):
    def test_benchmark_uses_the_shared_ranking_and_frozen_config(self):
        bench = Path(__file__).resolve().parents[1] / "bench"
        spec = importlib.util.spec_from_file_location("benchmark_popqa", bench / "scripts/popqa.py")
        popqa = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(popqa)
        self.assertIs(popqa.Retriever, retrieve.Retriever)
        self.assertIs(popqa.Embedder, retrieve.Embedder)
        self.assertIs(popqa.title_hit, retrieve.title_hit)
        self.assertEqual(
            retrieve.variant_params("v2"),
            json.loads((bench / "retrieval_v2.json").read_text())["params"],
        )

    def test_failed_run_saves_every_successful_call(self):
        bench = Path(__file__).resolve().parents[1] / "bench"
        spec = importlib.util.spec_from_file_location(
            "benchmark_closed", bench / "scripts/closed.py"
        )
        closed = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(closed)
        ids = list(range(6))
        questions = {i: f"question {i}" for i in ids}
        started = []

        def fake_ask(arm, system, question):
            if question == "What is the capital of France?":
                return None
            number = int(question.rsplit(" ", 1)[1])
            started.append(number)
            if number == 0:
                raise OSError("network down")
            return f"answer {number}", 0.1, "stop", 0, {}

        with tempfile.TemporaryDirectory() as temp:
            with (
                patch.object(closed, "RUNS", temp),
                patch.object(closed, "questions", return_value=(ids, questions, {}, {})),
                patch.object(closed, "ask", side_effect=fake_ask),
            ):
                with self.assertRaisesRegex(OSError, "network down"):
                    closed.run("test-arm", "popqa")
                path = Path(temp) / "test-arm__popqa.jsonl"
                records = [json.loads(line) for line in path.read_text().splitlines()]
            self.assertEqual({r["id"] for r in records}, set(started) - {0})
            self.assertTrue(records)
