from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import threading
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar

from rich.segment import Segment
from rich.style import Style
from rich.text import Text

os.environ.setdefault("TEXTUAL_COLOR_SYSTEM", "truecolor")

from textual.app import App, ComposeResult
from textual.containers import Horizontal, Vertical
from textual.message import Message
from textual.strip import Strip
from textual.theme import Theme
from textual.widgets import Button, DataTable, Input, OptionList, SelectionList, Static, TextArea
from textual.widgets._option_list import OptionDoesNotExist

from . import (
    DEFAULT_HOST,
    DEFAULT_NUM_CTX,
    DEFAULT_NUM_PREDICT,
    DEFAULT_PROMPT,
    DEFAULT_WARMUP_RUNS,
    TrialResult,
    default_result_paths,
    fmt_ms,
    fmt_rate,
    list_models,
    parse_args,
    resolve_results_dir,
    run_benchmarks,
    summarize_results,
    unload_loaded_models,
    validate_args,
    write_csv,
    write_json,
)


MUTED = {
    "bg": "#1a1d23",
    "panel": "#1f232b",
    "border": "#2a2f38",
    "fg": "#c8ccd4",
    "dim": "#6b7280",
    "accent": "#8aa9c9",
    "cursor": "#3a4150",
    "selection": "#2f3947",
    "statusbar": "#252a33",
    "status_fg": "#a8b0bc",
    "mode_fg": "#1a1d23",
    "mode_bg": "#8aa9c9",
    "pri_a": "#e07a7a",
    "pri_b": "#d4b06a",
    "pri_c": "#7aa67a",
    "project": "#7fb3a8",
    "context": "#c89a6e",
    "done": "#5a6270",
}


class ProfileProgress(Message):
    def __init__(self, text: str) -> None:
        super().__init__()
        self.text = text


class TrialCompleted(Message):
    def __init__(self, result: TrialResult, models: list[str]) -> None:
        super().__init__()
        self.result = result
        self.models = models


class ProfileFinished(Message):
    def __init__(self, status: str, error: str | None) -> None:
        super().__init__()
        self.status = status
        self.error = error


class DotSelectionList(SelectionList[str]):
    COMPONENT_CLASSES: ClassVar[set[str]] = {
        *SelectionList.COMPONENT_CLASSES,
        "dot-selection-list--marker",
        "dot-selection-list--marker-selected",
        "dot-selection-list--marker-highlighted",
        "dot-selection-list--marker-selected-highlighted",
    }

    def render_line(self, y: int) -> Strip:
        line = super(SelectionList, self).render_line(y)
        _, scroll_y = self.scroll_offset
        selection_index = scroll_y + y
        try:
            selection = self.get_option_at_index(selection_index)
        except OptionDoesNotExist:
            return line

        component_style = "dot-selection-list--marker"
        if selection.value in self.selected:
            component_style += "-selected"
        if self.highlighted == selection_index:
            component_style += "-highlighted"

        underlying_style = next(iter(line)).style or self.rich_style
        assert underlying_style is not None
        marker_style = self.get_component_rich_style(component_style)
        marker_style += Style(meta={"option": selection_index})
        return Strip([Segment("• ", style=marker_style), *line])


class SpeedtestTUI(App[None]):
    TITLE = "Ollama Speedtest"
    SUB_TITLE = "Muted Slate"
    BINDINGS = [
        ("q", "quit", "quit"),
        ("r", "refresh_models", "refresh"),
        ("s", "start_run", "start"),
        ("l", "load_latest", "latest"),
    ]
    RESULT_COLUMNS = ("model", "trial", "mode", "ttft", "load", "total", "tok/s", "prompt", "eval", "status")
    SORTABLE_RESULT_COLUMNS = {"ttft", "load", "total", "tok/s", "prompt", "eval"}

    CSS = """
    Screen {
        background: #1a1d23;
        color: #c8ccd4;
    }

    #topbar, #statusbar {
        layout: horizontal;
    }

    #topbar {
        height: 1;
        color: #c8ccd4;
    }

    #top-left {
        width: 32;
        background: #1f232b;
        color: #6b7280;
        text-style: bold;
    }

    #top-center {
        width: 1fr;
        background: #1f232b;
        color: #c8ccd4;
    }

    #top-right {
        width: 50;
        background: #1f232b;
        color: #6b7280;
        text-style: bold;
    }

    #body {
        height: 1fr;
        background: #1a1d23;
    }

    #models-pane {
        width: 32;
        height: 1fr;
        background: #1f232b;
        padding: 1 1 0 1;
    }

    #center-pane {
        width: 1fr;
        height: 1fr;
        background: #1a1d23;
        padding: 1 1 0 0;
    }

    #details-pane {
        width: 50;
        height: 1fr;
        background: #1f232b;
        padding: 1 1 0 1;
    }

    .pane-title {
        height: 1;
        color: #6b7280;
        text-style: bold;
    }

    .hint {
        height: 1;
        color: #6b7280;
    }

    #results-directory {
        height: auto;
    }

    #model-list {
        height: 1fr;
        background: #1f232b;
        color: #c8ccd4;
        scrollbar-background: #1f232b;
        scrollbar-color: #2a2f38;
        scrollbar-color-hover: #3a4150;
        scrollbar-color-active: #3a4150;
    }

    SelectionList > .option-list--option {
        background: #1f232b;
        color: #c8ccd4;
    }

    DotSelectionList > .dot-selection-list--marker {
        color: #6b7280;
        background: #1f232b;
    }

    DotSelectionList > .dot-selection-list--marker-selected {
        color: #8aa9c9;
        background: #1f232b;
    }

    DotSelectionList > .dot-selection-list--marker-highlighted,
    DotSelectionList > .dot-selection-list--marker-selected-highlighted {
        color: #8aa9c9;
        background: #3a4150;
    }

    SelectionList > .selection-list--button {
        color: #6b7280;
        background: #1f232b;
    }

    SelectionList > .selection-list--button-selected {
        color: #8aa9c9;
        background: #1f232b;
    }

    SelectionList > .option-list--option-highlighted {
        background: #3a4150;
        color: #c8ccd4;
    }

    SelectionList > .selection-list--button-highlighted,
    SelectionList > .selection-list--button-selected-highlighted {
        background: #3a4150;
        color: #8aa9c9;
    }

    #section-header {
        height: 3;
        background: #1a1d23;
        color: #c8ccd4;
    }

    DataTable {
        height: 1fr;
        background: #1a1d23;
        color: #c8ccd4;
        border: none;
        scrollbar-background: #1a1d23;
        scrollbar-color: #2a2f38;
        scrollbar-color-hover: #3a4150;
        scrollbar-color-active: #3a4150;
    }

    DataTable > .datatable--header {
        background: #1f232b;
        color: #6b7280;
        text-style: bold;
    }

    DataTable > .datatable--cursor {
        background: #3a4150;
        color: #c8ccd4;
    }

    DataTable > .datatable--odd-row,
    DataTable > .datatable--even-row {
        background: #1a1d23;
        color: #c8ccd4;
    }

    #config {
        height: auto;
    }

    #cold-start {
        width: 1fr;
        min-width: 0;
        height: 1;
        border: none;
        padding: 0;
        margin: 0;
        content-align: left middle;
        text-align: left;
        line-pad: 1;
        background: #1f232b;
        color: #c8ccd4;
        text-style: none;
    }

    #cold-start:focus, #cold-start:hover {
        background: #3a4150;
    }

    .field-row {
        height: 1;
        margin-bottom: 1;
    }

    .prompt-row {
        height: 4;
        margin-bottom: 1;
    }

    .field-label {
        width: 12;
        color: #6b7280;
        text-style: bold;
    }

    #results-picker {
        height: 8;
        background: #1f232b;
        color: #c8ccd4;
        scrollbar-background: #1f232b;
        scrollbar-color: #2a2f38;
        scrollbar-color-hover: #3a4150;
        scrollbar-color-active: #3a4150;
    }

    OptionList > .option-list--option {
        background: #1f232b;
        color: #c8ccd4;
    }

    OptionList > .option-list--option-highlighted {
        background: #3a4150;
        color: #c8ccd4;
    }

    Input {
        height: 1;
        background: #1f232b;
        color: #c8ccd4;
        border: none;
        padding: 0 1;
        margin-bottom: 0;
    }

    Input:focus {
        background: #3a4150;
        color: #c8ccd4;
        border: none;
    }

    TextArea {
        height: 4;
        background: #1f232b;
        color: #c8ccd4;
        border: none;
        padding: 0 1;
        scrollbar-background: #1f232b;
        scrollbar-color: #2a2f38;
        scrollbar-color-hover: #3a4150;
        scrollbar-color-active: #3a4150;
    }

    TextArea:focus {
        background: #3a4150;
        color: #c8ccd4;
        border: none;
    }

    TextArea .text-area--cursor-line {
        background: #3a4150;
    }

    #prompt {
        height: 4;
    }

    Button {
        height: 1;
        min-width: 9;
        margin-right: 2;
        background: #1f232b;
        color: #8aa9c9;
        border: none;
        text-style: bold;
    }

    Button:focus {
        background: #3a4150;
        color: #c8ccd4;
        border: none;
    }

    #details {
        height: 1fr;
        color: #c8ccd4;
    }

    #statusbar {
        height: 1;
        background: #252a33;
    }

    #mode-chip {
        width: auto;
        background: #8aa9c9;
        color: #1a1d23;
        text-style: bold;
    }

    #status-text {
        width: 1fr;
        background: #252a33;
        color: #a8b0bc;
    }
    """

    def __init__(self, args: argparse.Namespace | None = None) -> None:
        super().__init__(ansi_color=False)
        self.register_theme(
            Theme(
                name="muted-slate",
                primary=MUTED["accent"],
                secondary=MUTED["cursor"],
                accent=MUTED["context"],
                foreground=MUTED["fg"],
                background=MUTED["bg"],
                surface=MUTED["bg"],
                panel=MUTED["panel"],
                success=MUTED["project"],
                warning=MUTED["pri_b"],
                error=MUTED["pri_a"],
                variables={
                    "block-cursor-background": MUTED["cursor"],
                    "block-cursor-foreground": MUTED["fg"],
                    "block-cursor-text-style": "bold",
                    "input-cursor-background": MUTED["fg"],
                    "input-cursor-foreground": MUTED["bg"],
                    "input-selection-background": MUTED["selection"],
                    "input-selection-foreground": MUTED["fg"],
                    "button-focus-text-style": "bold",
                },
            )
        )
        self.theme = "muted-slate"
        self.args = args
        self.cold_start = bool(self._arg("cold_start", False))
        self.results_dir = resolve_results_dir(self._arg("results_dir", None))
        self.results: list[TrialResult] = []
        self.running = False
        self.worker: threading.Thread | None = None
        self.cancel_event = threading.Event()
        self.quit_requested = False
        self.run_error: str | None = None
        self.csv_path = ""
        self.json_path = ""
        self.result_files: list[Path] = []
        self.result_sort: tuple[str, bool] | None = None

    def compose(self) -> ComposeResult:
        with Horizontal(id="topbar"):
            yield Static(" MODELS", id="top-left")
            yield Static(self._topbar_text(0), id="top-center")
            yield Static(" CONFIG", id="top-right")
        with Horizontal(id="body"):
            with Vertical(id="models-pane"):
                yield Static("space toggles · r refresh", classes="hint")
                yield DotSelectionList(id="model-list", compact=True)
            with Vertical(id="center-pane"):
                yield Static(id="section-header")
                yield DataTable(id="results-table", zebra_stripes=False)
            with Vertical(id="details-pane"):
                with Vertical(id="config"):
                    with Horizontal(classes="field-row"):
                        yield Static("cold start", classes="field-label")
                        cold_start_toggle = Button(
                            "on" if self.cold_start else "off", id="cold-start",
                            tooltip="Include model loading in timings. Click or press Enter to toggle.",
                        )
                        cold_start_toggle.active_effect_duration = 0
                        yield cold_start_toggle
                    with Horizontal(classes="field-row"):
                        yield Static("warm-ups", classes="field-label")
                        yield Input(value=str(self._arg("warmup_runs", DEFAULT_WARMUP_RUNS)), id="warmup-runs")
                    with Horizontal(classes="field-row"):
                        yield Static("context", classes="field-label")
                        yield Input(value=str(self._arg("num_ctx", DEFAULT_NUM_CTX)), id="num-ctx")
                    with Horizontal(classes="field-row"):
                        yield Static("host", classes="field-label")
                        yield Input(
                            value=self._arg("host", DEFAULT_HOST),
                            placeholder="Ollama host",
                            id="host",
                        )
                    with Horizontal(classes="field-row"):
                        yield Static("trials", classes="field-label")
                        yield Input(
                            value=str(self._arg("trials", 1)),
                            placeholder="Trials",
                            id="trials",
                        )
                    with Horizontal(classes="field-row"):
                        yield Static("tokens", classes="field-label")
                        yield Input(
                            value=str(self._arg("num_predict", DEFAULT_NUM_PREDICT)),
                            placeholder="num_predict",
                            id="num-predict",
                        )
                    with Horizontal(classes="field-row"):
                        yield Static("temp", classes="field-label")
                        yield Input(
                            value=str(self._arg("temperature", 0.0)),
                            placeholder="temperature",
                            id="temperature",
                        )
                    with Horizontal(classes="field-row"):
                        yield Static("timeout", classes="field-label")
                        yield Input(
                            value=str(self._arg("timeout", 600.0)),
                            placeholder="timeout seconds",
                            id="timeout",
                        )
                    with Horizontal(classes="prompt-row"):
                        yield Static("prompt", classes="field-label")
                        yield TextArea(
                            text=self._arg("prompt", DEFAULT_PROMPT),
                            placeholder="Prompt",
                            id="prompt",
                            compact=True,
                            soft_wrap=True,
                        )
                    with Horizontal(classes="field-row"):
                        yield Button("Start", id="start")
                        yield Button("Latest", id="latest")
                yield Static(" RESULTS", classes="pane-title")
                yield Static(
                    str(self.results_dir), id="results-directory", classes="hint", markup=False
                )
                yield Static("enter loads · l latest", classes="hint")
                yield OptionList(id="results-picker", compact=True)
                yield Static(" DETAILS", classes="pane-title")
                yield Static(id="details")
        with Horizontal(id="statusbar"):
            yield Static(" READY ", id="mode-chip")
            yield Static("  s start · l latest · r refresh · q quit", id="status-text")

    def on_mount(self) -> None:
        table = self.query_one("#results-table", DataTable)
        table.cursor_type = "row"
        for column in self.RESULT_COLUMNS:
            table.add_column(column, key=column)
        self._set_section_header()
        self._set_details("No run yet.\n\nSelect one or more models, adjust config, then press s.")
        self._refresh_result_picker()
        self.action_refresh_models()

    def action_refresh_models(self) -> None:
        if self.running:
            self._set_status("RUNNING", "  refresh is disabled while a run is active")
            return
        host = self.query_one("#host", Input).value.strip() or DEFAULT_HOST
        try:
            timeout = self._float_input("#timeout", 600.0)
        except ValueError as exc:
            self._set_status("CONFIG", f"  invalid timeout: {exc}")
            return
        self._set_status("REFRESH", f"  loading models from {host}")
        try:
            models = list_models(host, timeout)
        except (OSError, ValueError) as exc:
            self.query_one("#model-list", SelectionList).clear_options()
            self._set_status("ERROR", f"  could not reach Ollama: {exc}")
            self._set_details(f"Could not reach Ollama at {host}.\n\n{exc}")
            self.query_one("#top-center", Static).update(self._topbar_text(0))
            return

        selected = set(self._initial_models() or models)
        model_list = self.query_one("#model-list", SelectionList)
        model_list.clear_options()
        model_list.add_options((model, model, model in selected) for model in models)
        self.query_one("#top-center", Static).update(self._topbar_text(len(models)))
        self._set_status("READY", f"  {len(models)} models · space toggles · s starts profiling")
        if not models:
            self._set_status("EMPTY", "  no text-generation models found · install one with ollama pull")

    async def action_quit(self) -> None:
        if self.running:
            self.quit_requested = True
            self.cancel_event.set()
            self._set_status("STOPPING", "  waiting for request to respond, then unloading and saving results")
            return
        self.exit()

    async def on_unmount(self) -> None:
        # Also cover programmatic exit or terminal teardown. The worker owns its
        # results and can persist them without a live UI or synchronous callbacks.
        if self.worker is not None and self.worker.is_alive():
            self.cancel_event.set()
            while self.worker.is_alive():
                await asyncio.sleep(0.05)

    def action_start_run(self) -> None:
        if self.running:
            self._set_status("RUNNING", "  a profiling run is already active")
            return

        model_list = self.query_one("#model-list", SelectionList)
        models = list(model_list.selected)
        if not models:
            self._set_status("SELECT", "  select at least one model with space")
            return

        try:
            config = self._read_config()
        except ValueError as exc:
            self._set_status("CONFIG", f"  {exc}")
            return

        self.running = True
        self.cancel_event.clear()
        self.quit_requested = False
        self.run_error = None
        self.results = []
        default_csv, default_json = default_result_paths(results_dir=self.results_dir)
        self.csv_path = self._arg("csv", None) or default_csv
        self.json_path = self._arg("json", None) or default_json
        table = self.query_one("#results-table", DataTable)
        table.clear(columns=False)
        self._set_section_header(models=models, result_count=0)
        self._set_details("Profiling run started.\n\nResults will appear as trials complete.")
        self._set_status("RUNNING", f"  {len(models)} models · {config.trials} trial(s) each")

        self.worker = threading.Thread(
            target=self._run_profile,
            args=(models, config),
            name="ollama-speedtest-profiler",
            daemon=False,
        )
        self.worker.start()

    def on_data_table_header_selected(self, event: DataTable.HeaderSelected) -> None:
        if event.data_table.id != "results-table":
            return
        column = str(event.column_key.value)
        if column not in self.SORTABLE_RESULT_COLUMNS:
            return
        event.stop()
        current_column, descending = self.result_sort or ("", False)
        if column == current_column:
            descending = not descending
        else:
            descending = False
        self.result_sort = (column, descending)
        self._sort_results_table()
        self._set_section_header(result_count=len(self.results))
        direction = "descending" if descending else "ascending"
        self._set_status("SORT", f"  sorted by {column} {direction}")

    def action_load_latest(self) -> None:
        if self.running:
            self._set_status("RUNNING", "  latest results are disabled while a run is active")
            return

        self._refresh_result_picker()
        if not self.result_files:
            self._set_status("EMPTY", f"  no results-*.json files found in {self.results_dir}")
            return

        self._load_result_file(self.result_files[0])

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        if event.option_list.id != "results-picker":
            return
        event.stop()
        if event.option_index < len(self.result_files):
            self._load_result_file(self.result_files[event.option_index])

    def _load_result_file(self, path: Path) -> None:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            rows = [TrialResult(**row) for row in payload.get("results", [])]
        except (OSError, TypeError, json.JSONDecodeError) as exc:
            self._set_status("ERROR", f"  could not load {path}: {exc}")
            return

        self.results = rows
        table = self.query_one("#results-table", DataTable)
        table.clear(columns=False)
        for result in rows:
            self._append_result_row(result)
        self._sort_results_table()
        self._set_section_header(
            models=payload.get("meta", {}).get("models", []),
            result_count=len(rows),
            label=f"loaded {path}",
        )
        self._set_details(self._summary_text(rows, path))
        self._set_status("LOADED", f"  {path} · {len(rows)} trial rows")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "cold-start":
            self.cold_start = not self.cold_start
            event.button.label = "on" if self.cold_start else "off"
        elif event.button.id == "start":
            self.action_start_run()
        elif event.button.id == "latest":
            self.action_load_latest()

    def _run_profile(self, models: list[str], config: SimpleNamespace) -> None:
        results: list[TrialResult] = []
        status = "running"
        error = None

        def progress(message: str) -> None:
            self.post_message(ProfileProgress(message))

        def save() -> None:
            write_csv(self.csv_path, results)
            write_json(self.json_path, config, models, results, status=status)

        try:
            save()
            with closing(run_benchmarks(models, config, progress, self.cancel_event)) as trials:
                for result in trials:
                    results.append(result)
                    self.post_message(TrialCompleted(result, models))
                    save()
            status = "cancelled" if self.cancel_event.is_set() else "completed"
        except Exception as exc:
            status = "failed"
            error = str(exc)
        finally:
            if self.cancel_event.is_set():
                status = "cancelled"
                # Cancellation also overrides --keep-loaded, including a quit
                # arriving after the final result but before persistence finishes.
                try:
                    unload_loaded_models(config.host, min(config.timeout, 30), quiet=True)
                except (OSError, ValueError, RuntimeError) as exc:
                    error = f"{error}; cleanup failed: {exc}" if error else f"cleanup failed: {exc}"
            if error:
                status = "failed"
            try:
                save()
            except (OSError, ValueError) as exc:
                error = f"{error}; saving failed: {exc}" if error else f"saving failed: {exc}"
                status = "failed"
            self.run_error = error
            self.post_message(ProfileFinished(status, error))

    def on_profile_progress(self, event: ProfileProgress) -> None:
        if not self.quit_requested:
            self._set_status("RUNNING", f"  {event.text}")

    def on_trial_completed(self, event: TrialCompleted) -> None:
        self._record_result(event.result, event.models)

    def on_profile_finished(self, event: ProfileFinished) -> None:
        self._finish_run(event.status, event.error)

    def _record_result(self, result: TrialResult, models: list[str]) -> None:
        self.results.append(result)
        self._append_result_row(result)
        self._sort_results_table()
        self._set_section_header(models=models, result_count=len(self.results))
        self._set_details(self._summary_text(self.results))

    def _finish_run(self, status: str, error: str | None) -> None:
        self.running = False
        self._refresh_result_picker(selected=Path(self.json_path))
        if error:
            self.quit_requested = False
            self._set_status("ERROR", f"  {error}")
            self._set_details(f"Run could not finish cleanly: {error}\n\n" + self._summary_text(self.results))
            return
        errors = sum(1 for result in self.results if result.error)
        mode = "CANCELLED" if status == "cancelled" else "DONE" if errors == 0 else "ERRORS"
        suffix = f"{len(self.results)} trials · CSV {self.csv_path} · JSON {self.json_path}"
        if errors:
            suffix = f"{errors} failed · {suffix}"
        self._set_status(mode, f"  {suffix}")
        self._set_details(self._summary_text(self.results, Path(self.json_path)))
        if self.quit_requested:
            self.exit()

    def _append_result_row(self, result: TrialResult) -> None:
        status = Text("ok", style=MUTED["project"]) if result.error is None else Text("error", style=MUTED["pri_a"])
        self.query_one("#results-table", DataTable).add_row(
            result.model,
            str(result.trial),
            result.benchmark_mode,
            fmt_ms(result.ttft_ms),
            fmt_ms(result.load_ms),
            fmt_ms(result.total_ms),
            fmt_rate(result.tokens_per_second),
            fmt_ms(result.prompt_eval_ms),
            fmt_ms(result.eval_ms),
            status,
            key=self._result_row_key(result),
        )

    def _sort_results_table(self) -> None:
        if self.result_sort is None:
            return
        column, descending = self.result_sort
        self.query_one("#results-table", DataTable).sort(
            column,
            key=lambda value: self._sort_value(column, value),
            reverse=descending,
        )

    def _sort_value(self, column: str, value: Any) -> tuple[int, float | str]:
        if isinstance(value, str) and value == "n/a":
            return (1, 0.0)
        if column in {"ttft", "load", "total", "prompt", "eval"}:
            try:
                return (0, float(value))
            except (TypeError, ValueError):
                return (1, 0.0)
        if column == "tok/s":
            try:
                return (0, float(value))
            except (TypeError, ValueError):
                return (1, 0.0)
        return (0, str(value))

    def _result_row_key(self, result: TrialResult) -> str:
        error_key = abs(hash(result.error)) if result.error else 0
        return f"{result.model}:{result.trial}:{len(self.results)}:{error_key}"

    def _refresh_result_picker(self, selected: Path | None = None) -> None:
        picker = self.query_one("#results-picker", OptionList)
        files = sorted(self.results_dir.glob("results-*.json"), reverse=True)
        self.result_files = files
        picker.clear_options()
        if not files:
            picker.add_option(Text("no saved runs", style=MUTED["dim"]))
            return

        picker.add_options(self._result_file_label(path) for path in files)
        if selected is not None:
            try:
                picker.highlighted = files.index(selected.resolve())
            except ValueError:
                picker.highlighted = 0
        else:
            picker.highlighted = 0

    def _result_file_label(self, path: Path) -> Text:
        label = path.stem.removeprefix("results-")
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return Text(f"• {label}", style=MUTED["dim"])

        meta = payload.get("meta", {})
        models = meta.get("models", [])
        trials = meta.get("trials", "?")
        model_count = len(models) if isinstance(models, list) else "?"
        text = Text("• ", style=MUTED["accent"])
        text.append(label, style=MUTED["fg"])
        text.append(f"  {model_count}m/{trials}t", style=MUTED["dim"])
        return text

    def _set_section_header(
        self,
        models: list[str] | None = None,
        result_count: int | None = None,
        label: str | None = None,
    ) -> None:
        models = models or []
        result_count = 0 if result_count is None else result_count
        title = Text()
        title.append(" RESULTS", style=f"bold {MUTED['dim']}")
        if self.result_sort is not None:
            column, descending = self.result_sort
            arrow = "desc" if descending else "asc"
            title.append(f"  sort:{column} {arrow}", style=MUTED["accent"])
        if label:
            title.append(f"  {label}", style=MUTED["accent"])
        elif models:
            title.append(f"  {len(models)} selected", style=MUTED["dim"])
            title.append(f"  {result_count} rows", style=MUTED["accent"])
        elif result_count:
            title.append(f"  {result_count} rows", style=MUTED["accent"])
        else:
            title.append("  select models and start a profiling run", style=MUTED["dim"])
        self.query_one("#section-header", Static).update(title)

    def _set_details(self, text: str) -> None:
        self.query_one("#details", Static).update(Text(text, style=MUTED["fg"]))

    def _set_status(self, mode: str, text: str) -> None:
        self.query_one("#mode-chip", Static).update(f" {mode} ")
        self.query_one("#status-text", Static).update(text)

    def _summary_text(self, results: list[TrialResult], path: Path | None = None) -> str:
        if not results:
            return "No results yet."

        lines = []
        modes = ", ".join(sorted({result.benchmark_mode for result in results}))
        lines.append(f"Mode: {modes}")
        if path is not None:
            lines.append(str(path))
            lines.append("")

        summary = summarize_results(results)
        for model, model_summary in sorted(summary.items()):
            metrics = model_summary["metrics"]
            ttft = metrics["ttft_ms"]["mean"]
            total = metrics["total_ms"]["mean"]
            tps = metrics["tokens_per_second"]["mean"]
            lines.append(model)
            lines.append(
                f"  ok {model_summary['ok']} · err {model_summary['errors']} · "
                f"ttft {fmt_ms(ttft)} ms"
            )
            lines.append(f"  total {fmt_ms(total)} ms · tok/s {fmt_rate(tps)}")
            lines.append(f"  load {fmt_ms(metrics['load_ms']['mean'])} ms")
        if any(result.error for result in results):
            lines.append("")
            lines.append("Errors")
            for result in results:
                if result.error:
                    lines.append(f"  {result.model} trial {result.trial}: {result.error}")
        return "\n".join(lines)

    def _read_config(self) -> SimpleNamespace:
        trials = self._int_input("#trials", 1)
        num_predict = self._int_input("#num-predict", DEFAULT_NUM_PREDICT)
        timeout = self._float_input("#timeout", 600.0)
        temperature = self._float_input("#temperature", 0.0)
        num_ctx = self._int_input("#num-ctx", DEFAULT_NUM_CTX)
        warmup_runs = self._int_input("#warmup-runs", DEFAULT_WARMUP_RUNS)
        cold_start = self.cold_start
        if trials < 1:
            raise ValueError("trials must be at least 1")
        if num_predict < 1:
            raise ValueError("num_predict must be at least 1")
        if timeout <= 0:
            raise ValueError("timeout must be greater than 0")
        if num_ctx < 1:
            raise ValueError("context must be at least 1")
        if not cold_start and warmup_runs < 1:
            raise ValueError("warm-ups must be at least 1 (select cold start to skip)")
        return SimpleNamespace(
            host=self.query_one("#host", Input).value.strip() or DEFAULT_HOST,
            trials=trials,
            prompt=self.query_one("#prompt", TextArea).text or DEFAULT_PROMPT,
            timeout=timeout,
            num_predict=num_predict,
            temperature=temperature,
            keep_loaded=bool(self._arg("keep_loaded", False)),
            cold_start=cold_start,
            warmup_runs=warmup_runs,
            num_ctx=num_ctx,
            seed=self._arg("seed", 0),
        )

    def _int_input(self, selector: str, default: int) -> int:
        value = self.query_one(selector, Input).value.strip()
        return default if not value else int(value)

    def _float_input(self, selector: str, default: float) -> float:
        value = self.query_one(selector, Input).value.strip()
        return default if not value else float(value)

    def _initial_models(self) -> list[str]:
        return list(self._arg("model", []) or [])

    def _arg(self, name: str, default: Any) -> Any:
        if self.args is None:
            return default
        return getattr(self.args, name, default)

    def _topbar_text(self, model_count: int) -> Text:
        text = Text(" ")
        text.append("▸", style=MUTED["dim"])
        text.append("▸", style=MUTED["accent"])
        text.append("▸", style=MUTED["pri_b"])
        text.append(" ollama-speedtest", style=f"bold {MUTED['fg']}")
        text.append("  •  ", style=MUTED["dim"])
        text.append(f"{model_count} models", style=MUTED["dim"])
        return text

def run_tui(args: argparse.Namespace | None = None) -> int:
    app = SpeedtestTUI(args)
    app.run()
    if app.run_error:
        print(f"Benchmark could not finish cleanly: {app.run_error}", file=sys.stderr)
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    validate_args(args)
    return run_tui(args)
