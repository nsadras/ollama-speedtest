import csv
import io
import json
import tempfile
import unittest
from dataclasses import asdict, replace
from pathlib import Path
from unittest.mock import patch

from ollama_speedtest import (
    WARMUP_PROMPT, TrialResult, benchmark_trial, loaded_models, parse_args,
    run_benchmarks, unload_loaded_models, validate_args, write_csv, write_json,
)


RESULT = TrialResult("test", 1, 10, 20, 15, 100, 10, 80, 250)


class LifecycleTests(unittest.TestCase):
    def test_every_model_and_trial_gets_isolation_and_unscored_warmups(self):
        config = parse_args(["--trials", "2", "--warmup-runs", "2", "--num-ctx", "2048", "--seed", "7"])
        events = []

        def generate(**kwargs):
            self.assertEqual(kwargs["num_ctx"], 2048)
            self.assertEqual(kwargs["seed"], 7)
            self.assertEqual(kwargs["num_predict"], config.num_predict)
            events.append((kwargs["model"], kwargs["prompt"]))
            # A large first-request penalty must never reach the scored results.
            return replace(RESULT, model=kwargs["model"], trial=kwargs["trial"],
                           ttft_ms=99999 if kwargs["prompt"] == WARMUP_PROMPT else 15)

        with patch("ollama_speedtest.unload_loaded_models", side_effect=lambda *a, **k: events.append("unload")), \
                patch("ollama_speedtest.benchmark_trial", side_effect=generate):
            results = list(run_benchmarks(["a", "b"], config))

        self.assertEqual([(r.model, r.trial) for r in results], [("a", 1), ("b", 1), ("b", 2), ("a", 2)])
        self.assertEqual([r.ttft_ms for r in results], [15] * 4)
        self.assertEqual([r.benchmark_mode for r in results], ["warm"] * 4)
        expected = []
        for model in ["a", "b", "b", "a"]:
            expected += ["unload", (model, WARMUP_PROMPT), (model, WARMUP_PROMPT), (model, config.prompt), "unload"]
        self.assertEqual(events, expected)

    def test_cold_mode_skips_warmup_and_preserves_loading_penalty(self):
        config = parse_args(["--cold-start", "--trials", "2"])
        with patch("ollama_speedtest.unload_loaded_models") as unload, \
                patch("ollama_speedtest.benchmark_trial", return_value=replace(RESULT, ttft_ms=9999, load_ms=9000)) as measure:
            results = list(run_benchmarks(["test"], config))
        self.assertEqual(measure.call_count, 2)
        self.assertEqual(unload.call_count, 4)
        self.assertTrue(all(r.ttft_ms == 9999 and r.load_ms == 9000 and r.benchmark_mode == "cold" for r in results))

    def test_keep_loaded_only_skips_final_successful_cleanup(self):
        config = parse_args(["--keep-loaded"])
        with patch("ollama_speedtest.unload_loaded_models") as unload, \
                patch("ollama_speedtest.benchmark_trial", return_value=RESULT):
            list(run_benchmarks(["a", "b"], config))
        self.assertEqual(unload.call_count, 3)

    def test_failed_warmup_is_not_scored_and_next_model_still_runs(self):
        config = parse_args([])
        with patch("ollama_speedtest.unload_loaded_models") as unload, \
                patch("ollama_speedtest.benchmark_trial", side_effect=[RuntimeError("warmup failed"), RESULT, RESULT]) as measure:
            results = list(run_benchmarks(["bad", "good"], config))
        self.assertEqual(measure.call_count, 3)
        self.assertEqual(unload.call_count, 4)
        self.assertIn("warm-up", results[0].error)
        self.assertIsNone(results[0].ttft_ms)
        self.assertIsNone(results[1].error)

    def test_failed_isolation_prevents_measurement(self):
        with patch("ollama_speedtest.unload_loaded_models", side_effect=[TimeoutError("busy"), None]), \
                patch("ollama_speedtest.benchmark_trial") as measure:
            result, = run_benchmarks(["test"], parse_args([]))
        measure.assert_not_called()
        self.assertIn("unloading models: busy", result.error)

    def test_failed_cleanup_is_reported(self):
        with patch("ollama_speedtest.unload_loaded_models", side_effect=[None, TimeoutError("busy")]), \
                patch("ollama_speedtest.benchmark_trial", return_value=RESULT):
            result, = run_benchmarks(["test"], parse_args([]))
        self.assertIn("cleanup failed", result.error)

    def test_waits_for_async_unload(self):
        with patch("ollama_speedtest.loaded_models", side_effect=[["old"], ["old"], []]) as loaded, \
                patch("ollama_speedtest.unload_model") as unload, \
                patch("ollama_speedtest.time.sleep") as sleep:
            unload_loaded_models("host", 10, quiet=True)
        unload.assert_called_once_with("host", "old", 10)
        self.assertEqual(loaded.call_count, 3)
        sleep.assert_called_once()

    def test_unload_timeout(self):
        with patch("ollama_speedtest.loaded_models", return_value=["old"]), \
                patch("ollama_speedtest.unload_model"), \
                patch("ollama_speedtest.time.monotonic", side_effect=[0, 0, 11]):
            with self.assertRaisesRegex(TimeoutError, "unload"):
                unload_loaded_models("host", 10, quiet=True)

    def test_unavailable_model_listing_is_not_treated_as_empty(self):
        from urllib.error import HTTPError
        with patch("ollama_speedtest.request_json", side_effect=HTTPError("url", 404, "missing", {}, None)):
            with self.assertRaises(HTTPError):
                loaded_models("host", 10)

    def test_invalid_settings(self):
        for flag in ("--warmup-runs", "--num-ctx", "--timeout"):
            with self.subTest(flag=flag), self.assertRaises(SystemExit):
                validate_args(parse_args([flag, "0"]))


class TimingTests(unittest.TestCase):
    def measure(self, chunks):
        with patch("ollama_speedtest.stream_generate", return_value=iter(chunks)) as stream, \
                patch("ollama_speedtest.time.perf_counter", side_effect=[10.0, 12.0]):
            result = benchmark_trial("host", "model", 1, "prompt", 10, 32, 0, num_ctx=2048, seed=7)
        payload = stream.call_args.args[1]
        self.assertEqual(payload["keep_alive"], -1)
        self.assertEqual(payload["options"], {"num_predict": 32, "temperature": 0, "num_ctx": 2048, "seed": 7})
        return result

    def test_ttft_ignores_empty_chunks_and_counts_thinking_tokens(self):
        result = self.measure([
            (10.01, {"done": False, "response": ""}),
            (10.5, {"done": False, "thinking": "thought"}),
            (11.0, {"done": False, "response": "answer"}),
            (12.0, {"done": True, "load_duration": 400_000_000,
                    "eval_count": 20, "eval_duration": 1_000_000_000,
                    "prompt_eval_cached_count": 3}),
        ])
        self.assertEqual(result.ttft_ms, 500)
        self.assertEqual(result.total_ms, 2000)
        self.assertEqual(result.load_ms, 400)
        self.assertEqual(result.tokens_per_second, 20)
        self.assertEqual(result.prompt_eval_cached_count, 3)

    def test_errors_truncated_streams_and_empty_generations_are_rejected(self):
        for chunks in ([], [(11, {"error": "out of memory"})],
                       [(11, {"response": "partial", "done": False})], [(11, {"done": True})]):
            with self.subTest(chunks=chunks), self.assertRaises(RuntimeError):
                self.measure(chunks)

    def test_results_include_methodology_and_old_rows_still_load(self):
        with tempfile.TemporaryDirectory() as directory:
            config = parse_args(["--cold-start"])
            result = replace(RESULT, load_ms=500, benchmark_mode="cold")
            json_path = str(Path(directory) / "result.json")
            csv_path = str(Path(directory) / "result.csv")
            write_json(json_path, config, ["test"], [result])
            write_csv(csv_path, [result])
            payload = json.loads(Path(json_path).read_text())
            row, = csv.DictReader(io.StringIO(Path(csv_path).read_text()))
        self.assertEqual(payload["meta"]["benchmark_mode"], "cold")
        self.assertEqual(payload["meta"]["warmup_runs"], 0)
        self.assertEqual(payload["meta"]["num_ctx"], 4096)
        self.assertEqual(row["benchmark_mode"], "cold")
        self.assertEqual(row["load_ms"], "500")
        old_row = asdict(RESULT)
        for key in ("load_ms", "benchmark_mode", "prompt_eval_cached_count"):
            old_row.pop(key)
        restored = TrialResult(**old_row)
        self.assertEqual(restored.benchmark_mode, "legacy")
        self.assertIsNone(restored.load_ms)


if __name__ == "__main__":
    unittest.main()
