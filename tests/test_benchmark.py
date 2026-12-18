from concurrent.futures import wait
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from pocketpedia import retrieve


def load_script(name):
    path = Path(__file__).resolve().parents[1] / "bench/scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"benchmark_{name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def completed_batch(futures):
    # Reproduce a failure after every request has incurred its cost.
    wait(futures)
    return futures


class BenchmarkTests(unittest.TestCase):
    def test_benchmark_uses_the_shared_ranking_and_frozen_config(self):
        bench = Path(__file__).resolve().parents[1] / "bench"
        popqa = load_script("popqa")
        self.assertIs(popqa.Retriever, retrieve.Retriever)
        self.assertIs(popqa.Embedder, retrieve.Embedder)
        self.assertIs(popqa.title_hit, retrieve.title_hit)
        self.assertEqual(
            retrieve.variant_params("v2"),
            json.loads((bench / "retrieval_v2.json").read_text())["params"],
        )

    def test_failed_run_saves_every_successful_call(self):
        closed = load_script("closed")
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

    def check_progress_recovery(self, run, path, ids):
        with (
            patch("runner.as_completed", completed_batch),
            patch("builtins.print", side_effect=BrokenPipeError("stdout closed")),
            self.assertRaisesRegex(BrokenPipeError, "stdout closed"),
        ):
            run()
        saved = path.read_text()
        run()

        self.assertCountEqual([json.loads(line)["id"] for line in saved.splitlines()], ids)
        self.assertEqual(path.read_text(), saved)

    def test_broken_progress_pipe_preserves_completed_answers_once_on_resume(self):
        openbook = load_script("openbook")
        closed, popqa = openbook.closed, openbook.popqa
        ids = [str(i) for i in range(6)]
        questions = {i: f"question {i}" for i in ids}
        rows = [{"id": i, "question": questions[i]} for i in ids]
        with (
            tempfile.TemporaryDirectory() as temp,
            patch.object(closed, "RUNS", temp),
            patch.object(openbook, "RUNS", temp),
            patch.object(openbook, "OUT", temp),
            patch.object(openbook, "bench_rows", return_value=(ids, rows)),
            patch.object(closed, "questions", return_value=(ids, questions, {}, {})),
            patch.object(closed, "ask", return_value=("answer", 0.1, "stop", 0, {})) as ask,
            patch.object(popqa, "chat", return_value=("answer", 0.1, False, "stop")) as chat,
        ):
            root = Path(temp)
            ret = root / "retrieval_popqa.json"
            ret.write_text(json.dumps({i: {"v": {"v2": {"passages": []}}} for i in ids}))

            self.check_progress_recovery(
                lambda: closed.run("arm", "popqa"), root / "arm__popqa.jsonl", ids
            )
            self.check_progress_recovery(
                lambda: openbook.run("arm", "popqa", "v2"), root / "arm__v2__popqa.jsonl", ids
            )
            self.check_progress_recovery(
                lambda: popqa.run(rows, ids, ret, "arm", temp, ["v2"]), root / "arm__v2.jsonl", ids
            )

            # Each resume performs only the warm-up request.
            self.assertEqual(ask.call_count, 2 * (len(ids) + 2))
            self.assertEqual(chat.call_count, len(ids) + 2)

    def test_broken_progress_pipe_preserves_grades_once_on_resume(self):
        closed = load_script("closed")
        ids = list(range(6))
        questions = {i: f"question {i}" for i in ids}
        rows = {i: {"id": i, "answer": "example"} for i in ids}
        reply = {"choices": [{"message": {"content": "A"}, "finish_reason": "stop"}]}
        with (
            tempfile.TemporaryDirectory() as temp,
            patch.object(closed, "RUNS", temp),
            patch.object(closed, "questions", return_value=(ids, questions, rows, {})),
            patch.object(closed, "post", return_value=reply) as post,
        ):
            answers = Path(temp) / "arm__simpleqa.jsonl"
            answers.write_text("".join(json.dumps(row) + "\n" for row in rows.values()))

            self.check_progress_recovery(
                lambda: closed.grade("grader"), answers.with_suffix(".grades.jsonl"), ids
            )

            self.assertEqual(post.call_count, len(ids))

    def test_save_failure_does_not_replay_or_block_other_saves(self):
        runner = load_script("runner")
        attempted, saved = [], []

        def save(record):
            attempted.append(record)
            if len(attempted) == 2:
                raise OSError("second write failed")
            saved.append(record)
            if len(attempted) == 1:
                raise OSError("failed after flush")

        with (
            patch.object(runner, "as_completed", completed_batch),
            self.assertRaisesRegex(OSError, "failed after flush") as error,
        ):
            runner.run_jobs(range(6), str, save)

        self.assertCountEqual(attempted, map(str, range(6)))
        self.assertEqual(saved, attempted[:1] + attempted[2:])
        self.assertIn("second write failed", error.exception.__notes__[0])
