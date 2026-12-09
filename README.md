# Ollama Speedtest

Small `uv`-managed utility for measuring basic latency metrics for local Ollama
models.

![Ollama Speedtest TUI](https://raw.githubusercontent.com/nsadras/ollama-speedtest/main/speedtest-screenshot.png)

## Installation

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then install
Ollama Speedtest as a command you can run from any directory:

```bash
uv tool install git+https://github.com/nsadras/ollama-speedtest.git
```

After the first PyPI release is published, you can install it with
`uv tool install ollama-speedtest` or try it with `uvx ollama-speedtest`.

If you already have this repository checked out, install your local copy instead
by running this once from the repository directory:

```bash
uv tool install .
```

uv installs the command for your user account in an isolated environment. No
virtualenv activation or `sudo` is needed. If your shell cannot find the command,
add uv's executable directory to your `PATH`:

```bash
uv tool update-shell
```

Open a new terminal afterward. With Ollama running and a model installed, launch
the TUI or CLI from any directory:

```bash
ollama-speedtest
ollama-speedtest --cli --trials 3
```

For development, use an editable install so source changes are picked up without
reinstalling:

```bash
uv tool install --editable /absolute/path/to/ollama-speedtest
```

Keep the repository at that path. Rerun the install command if dependencies or
command entry points change. To remove the installed tool:

```bash
uv tool uninstall ollama-speedtest
```

## Usage

The examples below use `uv run` from the repository directory. After installing
with `uv tool`, use `ollama-speedtest` directly with the same options.

Start Ollama first, then launch the TUI:

```bash
uv run ollama-speedtest
```

For the non-interactive CLI benchmark, pass `--cli`:

```bash
uv run ollama-speedtest --cli
```

Automatic discovery and the TUI list only models with text-generation support;
embedding-only models are excluded. For older Ollama versions that omit
capabilities from `/api/tags`, the tool checks `/api/show`. If neither endpoint
provides capability information, the model remains available for compatibility.
An explicitly requested CLI model with known unsupported capabilities is rejected
before any benchmark models are unloaded.

To quit during a TUI run, press `q` outside a text field or `Ctrl+Q` from anywhere.
The tool stops scheduling trials, cancels the active generation when the next
stream message arrives, unloads models, saves partial results, and then closes.
While a model is loading or a server is unresponsive, shutdown may wait for the
request to respond or reach its configured timeout. Cancellation overrides
`--keep-loaded`. Completed trials are saved after each trial using atomic file
replacement; JSON metadata records `running`, `completed`, `cancelled`, or
`failed`. A cancelled request is recorded as an error, excluded from summary
scores. If cleanup or saving fails, the TUI displays the error and stays open.
Forced process termination cannot guarantee cleanup, but completed checkpoints
remain on disk.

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

## Benchmark methodology

The default measures **warmed inference**. Before every scored trial, the tool:

1. Unloads resident Ollama models and waits until `/api/ps` reports none.
2. Runs one unscored generation request to load the selected model and exercise
   inference. It uses a separate warm-up prompt and the same context size,
   generation limit, temperature, and seed as the scored request.
3. Immediately times the benchmark prompt, keeping the model resident between
   warm-up and measurement.
4. Unloads the model after the trial.

The CLI and TUI use the same procedure. Each trial starts with a new runner so
later trials do not simply inherit the previous trial's in-memory prompt cache.
Warm-up and model loading are outside the measured request. The warm-up prompt
differs from the benchmark prompt to avoid deliberately pre-caching the measured
input; model templates may still share cached prefixes. When Ollama reports
`prompt_eval_cached_count`, it is preserved in the result files.

Use `--cold-start` to skip warm-up and include model loading in TTFT and total
time. This measures a request to an unloaded model, **not a cold OS/disk cache or
a freshly started Ollama server**. Filesystem caches, persistent backend caches,
GPU power state, and background activity can still affect results.

```bash
uv run ollama-speedtest --cli --trials 3
uv run ollama-speedtest --cli --trials 3 --warmup-runs 2
uv run ollama-speedtest --cli --trials 3 --cold-start
uv run ollama-speedtest --cli --num-ctx 4096 --seed 0
```

The TUI has a `cold start` on/off field and fields for warm-up count and context
size. Click the on/off value or focus it and press Enter to toggle cold starts.
Warm-up progress is shown but excluded from scores. Model order rotates between
trial rounds to distribute order effects. Every model receives an explicit
context size (default 4096) and generation seed (default 0); model-specific
templates and other model defaults still apply. Choose a context large enough
for your prompt and intended output.

`--keep-loaded` now only leaves the **final successful model** resident after the
run. It does not bypass isolation or warm-up. This replaces the old behavior,
which could mix a cold first request with subsequent cached requests and leave
other models occupying memory.

For comparisons, use several trials and an otherwise idle Ollama instance:
benchmarking unloads its resident models. A sufficiently long prompt/response is
more useful for stable throughput than the default one-sentence smoke test.
`--num-predict` is a maximum; models may stop earlier. Compare output token counts
as well as tok/s, and check `ollama ps` for CPU/GPU placement when a model is much
slower than expected. Warm-up reduces startup effects but cannot guarantee
identical clocks, thermals, or memory placement across differently sized models.

JSON metadata records the mode, warm-up settings, context size, seed, and ordering
policy. CSV and JSON rows include the mode and loading time. Older saved runs
remain readable and are labeled `legacy` because they lack this methodology.

This follows Ollama's documented [model residency controls](https://docs.ollama.com/faq#how-do-i-keep-a-model-loaded-in-memory-or-make-it-unload-immediately),
[timing fields](https://docs.ollama.com/api/generate), and the general practice of
[warming up inference before timing](https://docs.pytorch.org/docs/stable/benchmark_utils.html).

## Metrics

- `ttft_ms`: wall-clock time from measured request start until the first nonempty
  response or thinking token. Empty stream messages are ignored.
- `total_ms`: wall-clock time from request start until Ollama reports the generation is done.
- `load_ms`: Ollama-reported loading duration for the measured request; normally
  small in warm mode and included in TTFT/total in cold mode.
- `tokens_per_second`: generated token throughput derived from Ollama's `eval_count`
  and `eval_duration`. Model loading time is not included in this rate.
- `prompt_eval_ms` and `eval_ms`: Ollama-reported durations
- `prompt_eval_cached_count`: cached prompt tokens, when reported by Ollama.

colorscheme heavily inspired by [Tuxedo TUI](https://github.com/webstonehq/tuxedo/tree/main)

## Development and releases

The project is licensed under the [MIT license](https://github.com/nsadras/ollama-speedtest/blob/main/LICENSE).
Run the checks locally with:

```bash
uv sync --locked
uv run python -m unittest discover -s tests -v
uv build --no-sources
uv run --no-project python scripts/check_dist.py
uvx --from 'twine>=6.1' twine check --strict dist/*
```

CI runs the tests on Linux, macOS, and Windows with Python 3.11–3.14. It also
checks package metadata and archive contents, tests clean installations of the
wheel and source distribution, and checks both command entry points. Tests use
mocked Ollama responses and do not require a running server or GPU.

The release workflow publishes the tested artifacts to PyPI when a version tag
is pushed. Before the first release:

1. Create a PyPI account, verify its email, and enable two-factor authentication.
2. Create a GitHub environment named `pypi` in this repository; configure any
   desired release approval rules there.
3. In PyPI account settings → Publishing, add a pending GitHub publisher with
   project `ollama-speedtest`, owner `nsadras`, repository `ollama-speedtest`,
   workflow `release.yml`, and environment `pypi`.
4. Commit the intended version in `pyproject.toml` and updated `uv.lock`, push it,
   and verify CI passes. For subsequent releases, increment the version first.
5. Tag that commit and push the tag (for example, `v0.1.0`). This triggers the
   publishing workflow; the tag must match the package version exactly.

```bash
git tag -a v0.1.0 -m "Release 0.1.0"
git push origin v0.1.0
```

The publish job uses PyPI Trusted Publishing; no stored PyPI token is needed.
It runs only after the compatibility tests and package checks succeed. Keep
`dist/` limited to artifacts for the intended version. `planning/`, results,
screenshots, and build outputs are excluded from the source archive.

See the [uv publishing guide](https://docs.astral.sh/uv/guides/integration/github/#publishing-to-pypi)
and [PyPI pending publisher setup](https://docs.pypi.org/trusted-publishers/creating-a-project-through-oidc/).
