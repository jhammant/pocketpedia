import importlib.util
import json
from pathlib import Path
import unittest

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
