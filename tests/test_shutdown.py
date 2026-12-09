import asyncio
import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from ollama_speedtest import (
    BenchmarkCancelled, TrialResult, atomic_output, benchmark_trial, parse_args, run_benchmarks,
)
from ollama_speedtest.tui import SpeedtestTUI


RESULT = TrialResult("test-model", 1, 10, 20, 15, 100, 10, 80, 250)


class CancellationTests(unittest.TestCase):
    def test_cancelled_generation_closes_stream(self):
        cancel = threading.Event()
        closed = threading.Event()

        def stream(*args):
            try:
                cancel.set()
                yield 1.0, {"response": "token", "done": False}
                self.fail("Cancellation should stop consuming the stream")
            finally:
                closed.set()

        with patch("ollama_speedtest.stream_generate", side_effect=stream):
            with self.assertRaises(BenchmarkCancelled):
                benchmark_trial("host", "test-model", 1, "prompt", 10, 32, 0, cancel_event=cancel)
        self.assertTrue(closed.is_set())

    def test_cancellation_skips_remaining_trials_and_overrides_keep_loaded(self):
        cancel = threading.Event()

        def generate(**kwargs):
            cancel.set()
            raise BenchmarkCancelled("cancelled")

        config = parse_args(["--cold-start", "--keep-loaded", "--trials", "3"])
        with patch("ollama_speedtest.benchmark_trial", side_effect=generate) as measure, \
                patch("ollama_speedtest.unload_loaded_models") as unload:
            result, = run_benchmarks(["a", "b"], config, cancel_event=cancel)
        self.assertEqual(measure.call_count, 1)
        self.assertEqual(unload.call_count, 2)
        self.assertIn("cancelled", result.error)
        self.assertIsNone(result.ttft_ms)

    def test_atomic_write_preserves_previous_checkpoint_on_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "result.json"
            target.write_text("previous checkpoint")
            with self.assertRaises(ValueError):
                with atomic_output(str(target)) as handle:
                    handle.write("incomplete replacement")
                    raise ValueError("save failed")
            self.assertEqual(target.read_text(), "previous checkpoint")
            self.assertEqual(list(Path(directory).iterdir()), [target])


class TUIShutdownTests(unittest.IsolatedAsyncioTestCase):
    async def wait_for_worker(self, app):
        for _ in range(100):
            if not app.worker.is_alive():
                break
            await asyncio.sleep(0.03)
        self.assertFalse(app.worker.is_alive())

    async def wait_for_event(self, event):
        for _ in range(100):
            if event.is_set():
                return
            await asyncio.sleep(0.03)
        self.fail("Worker did not reach the expected request")

    async def test_quit_saves_completed_trials_and_cancels_active_trial(self):
        for key in ("q", "ctrl+q"):
            with self.subTest(key=key), tempfile.TemporaryDirectory() as directory:
                entered = threading.Event()
                calls = []

                def generate(**kwargs):
                    calls.append(kwargs["trial"])
                    if kwargs["trial"] == 1:
                        return RESULT
                    entered.set()
                    if not kwargs["cancel_event"].wait(3):
                        raise RuntimeError("test timed out waiting for quit")
                    raise BenchmarkCancelled("cancelled")

                app = SpeedtestTUI(parse_args([
                    "--results-dir", directory, "--cold-start", "--trials", "3", "--keep-loaded",
                ]))
                with patch("ollama_speedtest.tui.list_models", return_value=["test-model"]), \
                        patch("ollama_speedtest.benchmark_trial", side_effect=generate), \
                        patch("ollama_speedtest.unload_loaded_models"), \
                        patch("ollama_speedtest.tui.unload_loaded_models") as final_cleanup:
                    async with app.run_test(size=(160, 50)) as pilot:
                        app.action_start_run()
                        await self.wait_for_event(entered)
                        checkpoint = json.loads(Path(app.json_path).read_text())
                        self.assertEqual(checkpoint["meta"]["status"], "running")
                        self.assertEqual(len(checkpoint["results"]), 1)
                        await pilot.press(key)
                        await self.wait_for_worker(app)
                    final_cleanup.assert_called_once()
                saved = json.loads(Path(app.json_path).read_text())
                self.assertEqual(saved["meta"]["status"], "cancelled")
                self.assertEqual(len(saved["results"]), 2)
                self.assertEqual(saved["results"][0]["ttft_ms"], RESULT.ttft_ms)
                self.assertIn("cancelled", saved["results"][1]["error"])
                self.assertEqual(saved["summary"]["test-model"]["ok"], 1)
                self.assertEqual(calls, [1, 2])

    async def test_teardown_during_warmup_saves_without_ui_callbacks(self):
        with tempfile.TemporaryDirectory() as directory:
            entered = threading.Event()

            def generate(**kwargs):
                entered.set()
                if not kwargs["cancel_event"].wait(3):
                    raise RuntimeError("test timed out waiting for teardown")
                raise BenchmarkCancelled("cancelled")

            app = SpeedtestTUI(parse_args(["--results-dir", directory]))
            with patch("ollama_speedtest.tui.list_models", return_value=["test-model"]), \
                    patch("ollama_speedtest.benchmark_trial", side_effect=generate) as measure, \
                    patch("ollama_speedtest.unload_loaded_models"), \
                    patch("ollama_speedtest.tui.unload_loaded_models"):
                async with app.run_test(size=(160, 50)):
                    app.action_start_run()
                    await self.wait_for_event(entered)
                    app.exit()
                self.assertFalse(app.worker.is_alive())
                self.assertEqual(measure.call_count, 1)
            saved = json.loads(Path(app.json_path).read_text())
            self.assertEqual(saved["meta"]["status"], "cancelled")
            self.assertIn("warm-up", saved["results"][0]["error"])
            self.assertIsNone(saved["results"][0]["ttft_ms"])

    async def test_save_failure_is_reported_and_leaves_ui_open(self):
        with tempfile.TemporaryDirectory() as directory:
            app = SpeedtestTUI(parse_args(["--results-dir", directory]))
            with patch("ollama_speedtest.tui.list_models", return_value=["test-model"]), \
                    patch("ollama_speedtest.tui.write_json", side_effect=OSError("disk full")):
                async with app.run_test(size=(160, 50)) as pilot:
                    app.action_start_run()
                    await self.wait_for_worker(app)
                    await pilot.pause()
                    self.assertFalse(app.running)
                    self.assertTrue(app.is_running)
                    self.assertIn("saving failed: disk full", app.run_error)
                    self.assertFalse(app.quit_requested)

    async def test_quit_cleanup_failure_is_saved_and_leaves_ui_open(self):
        with tempfile.TemporaryDirectory() as directory:
            entered = threading.Event()

            def generate(**kwargs):
                entered.set()
                kwargs["cancel_event"].wait(3)
                raise BenchmarkCancelled("cancelled")

            app = SpeedtestTUI(parse_args(["--results-dir", directory]))
            with patch("ollama_speedtest.tui.list_models", return_value=["test-model"]), \
                    patch("ollama_speedtest.benchmark_trial", side_effect=generate), \
                    patch("ollama_speedtest.unload_loaded_models"), \
                    patch("ollama_speedtest.tui.unload_loaded_models", side_effect=TimeoutError("server busy")):
                async with app.run_test(size=(160, 50)) as pilot:
                    app.action_start_run()
                    await self.wait_for_event(entered)
                    await pilot.press("ctrl+q")
                    await self.wait_for_worker(app)
                    await pilot.pause()
                    self.assertTrue(app.is_running)
                    self.assertFalse(app.quit_requested)
                    self.assertIn("cleanup failed: server busy", app.run_error)
                    self.assertEqual(json.loads(Path(app.json_path).read_text())["meta"]["status"], "failed")


if __name__ == "__main__":
    unittest.main()
