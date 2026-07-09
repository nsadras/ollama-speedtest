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

Results are written to timestamped CSV and JSON files under `results/`.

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
