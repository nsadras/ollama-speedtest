# Ollama Speedtest

Small `uv`-managed utility for measuring basic latency metrics for local Ollama
models, including time to first token.

![Ollama Speedtest TUI](speedtest-screenshot.png)

## Usage

Start Ollama first, then launch the TUI:

```bash
uv run ollama-speedtest
```

The TUI uses a Muted Slate style based on Tuxedo: dark slate background,
low-contrast panels, dim metadata, blue-gray accents, and a bottom mode/status
bar. Use space to toggle models, `s` to start profiling, `r` to refresh models,
`l` to load the latest JSON result, and `q` to quit.

For the non-interactive CLI benchmark, pass `--cli`:

```bash
uv run ollama-speedtest --cli
```

By default, the CLI benchmarks every model returned by `GET /api/tags`.
It unloads currently loaded models before each trial and unloads the tested model
after each trial by calling Ollama generation with `keep_alive: 0`.
Results are written to timestamped CSV and JSON files under `results/`.

Common options:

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
- `prompt_eval_ms` and `eval_ms`: Ollama-reported durations converted from nanoseconds.

The default `--num-predict` is 512 so thinking-capable models have enough budget
to produce visible output and throughput is measured over a less noisy sample.
The terminal summary reports TTFT mean, standard deviation, minimum, and maximum
per model. JSON output includes the full run configuration, per-trial records,
and summary stats for every numeric metric.
