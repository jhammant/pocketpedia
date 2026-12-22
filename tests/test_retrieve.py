import contextlib
import csv
import io
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from fixtures import ARTICLES, FakeEmbedder
from pocketpedia.build import build_articles, lead
from pocketpedia.retrieve import (
    AmbiguousTitle,
    Embedder,
    EmbeddingError,
    Retriever,
    split_passages,
    title_hit,
    title_ids,
    variant_params,
)


class RetrievalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.home = Path(cls.temp.name)
        with contextlib.redirect_stderr(io.StringIO()):
            cls.stats = build_articles(ARTICLES, cls.home / "index")

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def setUp(self):
        self.emb = FakeEmbedder()
        self.r = Retriever(self.home / "index", embedder=self.emb)
        self.addCleanup(self.r.close)

    def test_build_schema_and_full_text_roundtrip(self):
        self.assertEqual(self.stats["docs"], 20)
        schema = self.r.db.execute("SELECT sql FROM sqlite_master WHERE name='fts'").fetchone()[0]
        self.assertIn("content=''", schema)
        self.assertIn("porter unicode61 remove_diacritics 2", schema)
        for _, title, text in ARTICLES:
            with self.subTest(title=title):
                self.assertEqual(self.r.read(title, max_chars=None)["text"], text)
                self.assertEqual(self.r.lookup(title)["lead"], lead(text))

    def test_build_refuses_existing_index(self):
        with self.assertRaises(FileExistsError):
            build_articles(ARTICLES, self.home / "index")
        self.assertEqual(self.r.db.execute("SELECT count(*) FROM docs").fetchone()[0], 20)

    def test_v1_boost_and_k(self):
        result = self.r.search("Who directed Pixels?", retrieval="v1")
        self.assertEqual(result[0], ("Pixels", lead(ARTICLES[0][2])))
        self.assertEqual(len(result), 5)
        self.assertEqual(self.r.search("Who directed Pixels?", 1, "v1"), result[:1])
        self.assertEqual(self.emb.calls, [])

    def test_retrieval_reports_last_search_without_forcing_fallback(self):
        question = "Who directed Pixels?"

        self.r.search(question, retrieval="v1")
        first = self.r.retrieval
        self.r.search(question, retrieval="v2")

        self.assertEqual(first, "v1")
        self.assertEqual(self.r.retrieval, "v2")
        self.assertTrue(self.emb.calls)

    def test_no_results_and_stopwords(self):
        self.assertEqual(self.r.search("zzzxxyy", retrieval="v1"), [])
        self.assertEqual(self.r.search("who is the", retrieval="v1"), [])

    def test_possessive_title_and_case(self):
        self.assertEqual(title_hit(self.r.db, "Where is Mira Vale’s birthplace?"), 8)
        self.assertEqual(self.r.lookup("cAFÉ LUMEN")["title"], "Café Lumen")

    def test_read_paging(self):
        full = ARTICLES[9][2]
        first = self.r.read("café lumen", 23)
        second = self.r.read("Café Lumen", 23, first["next_offset"])
        self.assertEqual(first["text"] + second["text"], full[:46])
        self.assertEqual(first["total_chars"], len(full))
        self.assertIsNone(self.r.read("Café Lumen", offset=len(full))["next_offset"])
        self.assertEqual(self.r.read("Café Lumen", offset=len(full) + 10)["text"], "")

    def test_missing_article(self):
        self.assertIsNone(self.r.lookup("Unknown"))
        with self.assertRaisesRegex(LookupError, "Article not found"):
            self.r.read("Unknown")

    def test_case_colliding_titles_preserve_exact_articles(self):
        articles = [
            (1, "ALGOL", "ALGOL is a programming language."),
            (2, "Algol", "Algol is a star."),
        ]
        with tempfile.TemporaryDirectory() as temp:
            with contextlib.redirect_stderr(io.StringIO()):
                build_articles(articles, Path(temp) / "index")
            with Retriever(Path(temp) / "index", embedder=self.emb) as r:
                self.assertEqual(r.db.execute("SELECT count(*) FROM titles").fetchone()[0], 2)
                self.assertEqual(r.read("ALGOL")["text"], articles[0][2])
                self.assertEqual(r.read("Algol")["text"], articles[1][2])
                self.assertEqual(r.lookup("ALGOL")["title"], "ALGOL")
                for ambiguous in (r.lookup, r.read):
                    with self.assertRaisesRegex(AmbiguousTitle, "Use one of: ALGOL, Algol"):
                        ambiguous("algol")
                result = r.search("ALGOL programming language", retrieval="v1")
                self.assertEqual(result[0][0], "ALGOL")

    def test_lowercase_question_keeps_the_boost_for_case_colliding_titles(self):
        articles = [
            (1, "SILK", "SILK is a codec."),
            (2, "Silk", "Silk is a fibre."),
            (3, "Weaving", "Weaving makes cloth."),
        ]
        with tempfile.TemporaryDirectory() as temp:
            with contextlib.redirect_stderr(io.StringIO()):
                build_articles(articles, Path(temp) / "index")
            with Retriever(Path(temp) / "index", embedder=self.emb) as r:
                self.assertEqual(title_hit(r.db, "who makes silk weaving"), 1)
                self.assertEqual(title_hit(r.db, "Who makes Silk weaving"), 2)

    def test_legacy_misses_and_case_checks_skip_unrelated_docs(self):
        db = self.r.db
        visited = []
        db.create_function("observe", 1, lambda title: visited.append(title) or title)
        db.executescript("""
            CREATE TEMP TABLE titles(title_lc TEXT PRIMARY KEY, id INTEGER) WITHOUT ROWID;
            INSERT OR IGNORE INTO titles SELECT title_lc, id FROM main.titles;
            CREATE TEMP VIEW docs AS SELECT id, observe(title) AS title FROM main.docs;
        """)

        missing = title_ids(db, "missing title")
        self.assertEqual(visited, [])
        hits = title_ids(db, "mIRA vALE")

        self.assertEqual(missing, [])
        self.assertEqual(hits, [8])
        self.assertEqual(set(visited), {"Mira Vale"})

    def test_legacy_index_resolves_retained_case_collision(self):
        variants = ["KinK", "KINK", "Kink", "KiNK"]
        articles = [(1, "ALGOL", "A language."), (2, "Algol", "A star.")]
        articles.extend((i, title, title) for i, title in enumerate(variants, 3))
        with tempfile.TemporaryDirectory() as temp:
            index = Path(temp) / "index"
            with contextlib.redirect_stderr(io.StringIO()):
                build_articles(articles, index)
            with sqlite3.connect(index / "index.sqlite") as db:
                db.execute("DROP TABLE titles")
                db.execute("CREATE TABLE titles(title_lc TEXT PRIMARY KEY, id INTEGER)")
                db.execute(
                    "INSERT INTO titles SELECT lower(title), min(id) FROM docs GROUP BY lower(title)"
                )
            with Retriever(index, embedder=self.emb) as r:
                self.assertEqual(r.read("ALGOL")["text"], "A language.")
                self.assertEqual(r.read("Algol")["text"], "A star.")
                with self.assertRaisesRegex(AmbiguousTitle, "Use one of: ALGOL, Algol"):
                    r.lookup("algol")
                self.assertEqual(title_hit(r.db, "who invented algol"), 1)
                self.assertEqual(title_hit(r.db, "Who named Algol"), 2)
                for title in variants:
                    with self.subTest(title=title):
                        self.assertEqual(r.read(title)["text"], title)
                with self.assertRaisesRegex(AmbiguousTitle, "KINK, KiNK, KinK, Kink"):
                    r.lookup("kink")

    def test_passage_window_keeps_boundary_paragraph_words(self):
        first = " ".join(f"lead{i}" for i in range(7990))
        second = " ".join(f"boundary{i}" for i in range(20))
        passages = split_passages(first + "\n" + second, 120, 200, 8000)
        self.assertEqual(sum(len(passage.split()) for passage in passages), 8000)
        self.assertEqual(passages[-1].split(), [f"boundary{i}" for i in range(10)])

    def test_v2_fake_embedding_reranks_articles_and_passages(self):
        result = self.r.search("Who directed Pixels?", retrieval="v2")
        self.assertNotEqual(result[0][0], "Pixels")
        film = next(text for title, text in result if title == "Pixels (2015 film)")
        self.assertIn("Ada Quartz directed Pixels", film)
        self.assertEqual(
            [prefix for _, prefix in self.emb.calls], ["search_query: ", "search_document: "] * 2
        )

    def test_v2_frozen_golden_passages(self):
        expected = json.loads(Path(__file__).with_name("v2_expected.json").read_text())
        for question, passages in expected.items():
            with self.subTest(question=question):
                actual = self.r.search(question, retrieval="v2")
                self.assertEqual([list(p) for p in actual], passages)

    def test_fallback_warns_once_and_keeps_v1_results(self):
        expected = self.r.search("Who directed Pixels?", retrieval="v1")
        with patch.object(self.emb, "embed", side_effect=EmbeddingError("offline")) as embed:
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr):
                first = self.r.search("Who directed Pixels?")
                second = self.r.search("Who directed Pixels?")
        self.assertEqual(first, expected)
        self.assertEqual(second, expected)
        self.assertEqual(stderr.getvalue().count("falling back to v1"), 1)
        self.assertEqual(embed.call_count, 1)

    def test_strict_benchmark_retrieval_does_not_fallback(self):
        with patch.object(self.emb, "embed", side_effect=EmbeddingError("offline")):
            with self.assertRaises(EmbeddingError):
                self.r.retrieve("Who directed Pixels?", variant_params("v2"), 1)

    def test_read_only_operations_do_not_create_cache(self):
        with Retriever(self.home / "index") as r:
            r.search("Pixels", retrieval="v1")
            r.read("Pixels")
            r.lookup("Pixels")
        self.assertFalse((self.home / "embcache.sqlite").exists())
        with self.assertRaises(sqlite3.OperationalError):
            self.r.db.execute("DELETE FROM docs")

    def test_invalid_arguments(self):
        for args in [("",), ("Pixels", 0), ("Pixels", True), ("Pixels", 101), ("Pixels", 5, "v3")]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                self.r.search(*args)
        for kwargs in ({"offset": -1}, {"offset": True}, {"max_chars": 0}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                self.r.read("Pixels", **kwargs)


class EmbeddingTests(unittest.TestCase):
    def test_cache_reuse_normalisation_and_model_isolation(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cache.sqlite"
            with patch("pocketpedia.retrieve.request_embeddings", return_value=[[3, 4]]) as request:
                first = Embedder(path)
                try:
                    v = first.embed(["Pixels"], "search_query: ")[0]
                    self.assertAlmostEqual(v[0], 0.6)
                    self.assertAlmostEqual(v[1], 0.8)
                finally:
                    first.close()
                second = Embedder(path)
                try:
                    self.assertEqual(second.embed(["Pixels"], "search_query: ")[0], v)
                    self.assertEqual(request.call_count, 1)
                finally:
                    second.close()
                other = Embedder(path, model="another-model")
                try:
                    other.embed(["Pixels"], "search_query: ")
                    self.assertEqual(request.call_count, 2)
                finally:
                    other.close()


class RealIndexParityTests(unittest.TestCase):
    def test_twenty_dev_questions_match_stored_boosted_passages(self):
        repo = Path(__file__).resolve().parents[1]
        root = next(
            (
                repo / name
                for name in ("bench",)
                if (repo / name / "data/index/index.sqlite").is_file()
            ),
            None,
        )
        if root is None:
            self.skipTest("optional existing Wikipedia index is absent")
        data = root / "data"
        if not (data / "popqa_retrieval.json").is_file() or not (data / "popqa/test.tsv").is_file():
            self.skipTest("optional stored PopQA retrieval/questions are absent")
        stored = json.loads((data / "popqa_retrieval.json").read_text())
        ids = json.loads((root / "popqa_sample_ids.json").read_text())[:20]
        csv.field_size_limit(10**8)
        with (data / "popqa/test.tsv").open(encoding="utf-8", newline="") as source:
            questions = {
                row["id"]: row["question"] for row in csv.DictReader(source, delimiter="\t")
            }
        with Retriever(data / "index") as r:
            for doc_id in ids:
                with self.subTest(question=questions[doc_id]):
                    actual = r.search(questions[doc_id], retrieval="v1")
                    # The original spike stores ordered document IDs, not passage text.
                    expected = [r.lead(article_id) for article_id in stored[doc_id]["boosted"]]
                    self.assertEqual(actual, expected)
                    self.assertEqual(
                        [title for title, _ in actual], stored[doc_id]["boosted_titles"]
                    )
