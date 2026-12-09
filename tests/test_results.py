import asyncio
import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from datetime import datetime
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from textual.widgets import Button, Input, Static

from ollama_speedtest import TrialResult, default_result_paths, main, parse_args
from ollama_speedtest.tui import SpeedtestTUI


RESULT = TrialResult(
    model="test-model", trial=1, prompt_eval_count=2, eval_count=3,
    ttft_ms=10, total_ms=30, prompt_eval_ms=5, eval_ms=15, tokens_per_second=200,
)


class ResultsTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.enterContext(contextlib.chdir(self.root))
        self.enterContext(patch.dict(os.environ, {"OLLAMA_SPEEDTEST_RESULTS_DIR": ""}))

    def test_platform_default_is_independent_of_working_directory(self):
        with patch("ollama_speedtest.user_data_path", return_value=self.root / "data"):
            first = parse_args([]).results_dir
            (self.root / "elsewhere").mkdir()
            with contextlib.chdir(self.root / "elsewhere"):
                self.assertEqual(parse_args([]).results_dir, first)
        self.assertEqual(first, self.root / "data" / "results")
        self.assertFalse(first.exists())

    @unittest.skipUnless(sys.platform.startswith("linux"), "Linux XDG convention")
    def test_xdg_data_home(self):
        with patch.dict(os.environ, {"XDG_DATA_HOME": str(self.root / "xdg")}):
            self.assertEqual(
                parse_args([]).results_dir,
                self.root / "xdg" / "ollama-speedtest" / "results",
            )

    def test_flag_overrides_environment_and_resolves_relative_directory(self):
        with patch.dict(os.environ, {"OLLAMA_SPEEDTEST_RESULTS_DIR": str(self.root / "env")}):
            self.assertEqual(parse_args([]).results_dir, self.root / "env")
            self.assertEqual(
                parse_args(["--results-dir", "local"]).results_dir, self.root / "local"
            )

    def test_tilde_expansion_and_explicit_output_paths(self):
        args = parse_args([
            "--results-dir", "~/benchmarks", "--csv", "~/custom.csv", "--json", "custom.json"
        ])
        self.assertEqual(args.results_dir, (Path.home() / "benchmarks").resolve())
        # Windows expanduser can preserve forward slashes after the home directory.
        self.assertEqual(Path(args.csv), Path.home() / "custom.csv")
        self.assertEqual(args.json, "custom.json")

    def test_timestamped_names(self):
        csv, json_path = default_result_paths(
            datetime(2026, 12, 8, 12, 30, 45), results_dir=self.root / "saved"
        )
        self.assertEqual(Path(csv), self.root / "saved" / "results-20261208-123045.csv")
        self.assertEqual(Path(json_path), Path(csv).with_suffix(".json"))

    def test_cli_saves_to_selected_directory_and_honors_file_overrides(self):
        for override in (False, True):
            with self.subTest(override=override):
                directory = self.root / str(override) / "history"
                argv = [
                    "--cli", "--model", "test-model", "--keep-loaded",
                    "--results-dir", str(directory),
                ]
                if override:
                    argv += ["--csv", "exports/custom.csv", "--json", "exports/custom.json"]
                with patch("ollama_speedtest.benchmark_trial", return_value=RESULT), \
                        patch("ollama_speedtest.unload_loaded_models"), \
                        patch("ollama_speedtest.supports_completion", return_value=True), \
                        contextlib.redirect_stdout(io.StringIO()), \
                        contextlib.redirect_stderr(io.StringIO()):
                    self.assertEqual(main(argv), 0)
                if override:
                    csv = self.root / "exports" / "custom.csv"
                    saved = self.root / "exports" / "custom.json"
                    self.assertFalse(directory.exists())
                else:
                    csv, = directory.glob("results-*.csv")
                    saved, = directory.glob("results-*.json")
                self.assertIn("test-model", csv.read_text())
                self.assertEqual(json.loads(saved.read_text())["results"][0]["model"], "test-model")
                self.assertFalse((self.root / "results").exists())


class TUIResultsTests(unittest.IsolatedAsyncioTestCase):
    async def wait_for_cold_start_label(self, app, pilot, expected):
        # Keyboard delivery and the resulting Button.Pressed message may still
        # be pending when pilot.press returns, especially on Windows runners.
        async with asyncio.timeout(5):
            while str(app.query_one("#cold-start", Button).label) != expected:
                await pilot.pause(0.01)

    async def test_cold_start_controls_reach_benchmark_config(self):
        app = SpeedtestTUI(parse_args(["--cold-start", "--num-ctx", "2048", "--seed", "17"]))
        with patch("ollama_speedtest.tui.list_models", return_value=[]):
            async with app.run_test(size=(160, 50)) as pilot:
                self.assertEqual(str(app.query_one("#cold-start", Button).label), "on")
                app.query_one("#warmup-runs", Input).value = "0"
                config = app._read_config()
                self.assertTrue(config.cold_start)
                self.assertEqual(config.num_ctx, 2048)
                self.assertEqual(config.seed, 17)
                await pilot.click("#cold-start")
                await self.wait_for_cold_start_label(app, pilot, "off")
                self.assertFalse(app.cold_start)
                with self.assertRaisesRegex(ValueError, "warm-ups"):
                    app._read_config()
                self.assertIs(app.focused, app.query_one("#cold-start", Button))
                await pilot.press("enter")
                await self.wait_for_cold_start_label(app, pilot, "on")
                self.assertTrue(app._read_config().cold_start)

    async def test_run_saves_and_loads_history_from_selected_directory(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary).resolve() / "history"
            app = SpeedtestTUI(parse_args([
                "--results-dir", str(directory), "--keep-loaded", "--model", "test-model"
            ]))
            with patch("ollama_speedtest.tui.list_models", return_value=["test-model"]), \
                    patch("ollama_speedtest.benchmark_trial", return_value=RESULT), \
                    patch("ollama_speedtest.unload_loaded_models"):
                async with app.run_test(size=(160, 50)) as pilot:
                    self.assertEqual(app.result_files, [])
                    self.assertIn(str(directory), str(app.query_one("#results-directory", Static).render()))
                    self.assertFalse(directory.exists())
                    app.action_start_run()
                    for _ in range(100):
                        await pilot.pause(0.01)
                        if not app.running:
                            break
                    self.assertFalse(app.running)
                    self.assertEqual(len(app.result_files), 1)
                    self.assertEqual(app.result_files[0].parent, directory)
                    self.assertTrue(Path(app.csv_path).is_file())
                    self.assertEqual(Path(app.json_path), app.result_files[0])
                    app.results = []
                    app.action_load_latest()
                    self.assertEqual(app.results, [replace(RESULT, benchmark_mode="warm")])


if __name__ == "__main__":
    unittest.main()
