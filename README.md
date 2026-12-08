# Ollama Speedtest

Small `uv`-managed utility for measuring basic latency metrics for local Ollama
models.

![Ollama Speedtest TUI](speedtest-screenshot.png)

## Usage

Start Ollama first, then launch the TUI:

```bash
uv run ollama-speedtest
```

For the non-interactive CLI benchmark, pass `--cli`:

```bash
uv run ollama-speedtest --cli
```

Results are written to timestamped CSV and JSON files in your user data directory:

- Linux: `~/.local/share/ollama-speedtest/results/` (or
  `$XDG_DATA_HOME/ollama-speedtest/results/` when set).
- macOS: `~/Library/Application Support/ollama-speedtest/results/`.
- Windows: `%LOCALAPPDATA%\ollama-speedtest\results\`.

The TUI displays the active directory and loads saved history from it, regardless
of where you launch the program. Override it for a single invocation with
`--results-dir`, or set `OLLAMA_SPEEDTEST_RESULTS_DIR` for a persistent preference:

```bash
uv run ollama-speedtest --results-dir ./results
export OLLAMA_SPEEDTEST_RESULTS_DIR="$HOME/.ollama-speedtest/results"
```

`--results-dir` takes precedence over the environment variable. The directory is
created when results are saved. Existing repo-local results are not moved; use
`--results-dir ./results` from the repo to view them, or move them to the new
directory yourself.

`--csv` and `--json` override individual output paths without changing the history
directory. Relative paths are resolved from your current working directory, and
`~` is expanded. The history picker lists `results-*.json` files in the active
results directory.

example CLI options:

```bash
uv run ollama-speedtest --cli --trials 3
uv run ollama-speedtest --cli --trials 3 --csv custom.csv --json custom.json
uv run ollama-speedtest --cli --model llama3.2:latest --model qwen2.5:latest
uv run ollama-speedtest --cli --prompt "Explain why repeatable benchmarks matter." --num-predict 512
```

Use `--keep-loaded` if you want warm-cache measurements instead.

## Metrics

- `ttft_ms`: wall-clock time from request start until the first streamed response token.
- `total_ms`: wall-clock time from request start until Ollama reports the generation is done.
- `tokens_per_second`: generated token throughput derived from Ollama's `eval_count`
  and `eval_duration`.
- `prompt_eval_ms` and `eval_ms`: Ollama-reported durations
