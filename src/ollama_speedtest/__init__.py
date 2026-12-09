from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, replace
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Iterable, Iterator, TextIO

from platformdirs import user_data_path


DEFAULT_HOST = "http://127.0.0.1:11434"
DEFAULT_PROMPT = "Write one short sentence about measuring software performance."
DEFAULT_NUM_PREDICT = 512
DEFAULT_NUM_CTX = 4096
DEFAULT_WARMUP_RUNS = 1
WARMUP_PROMPT = "List the integers from one to one hundred, spelling out each number in words."


class BenchmarkCancelled(Exception):
    """A benchmark was stopped before its current request completed."""


def check_cancelled(cancel_event: threading.Event | None) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise BenchmarkCancelled("cancelled")


@dataclass(frozen=True)
class TrialResult:
    model: str
    trial: int
    prompt_eval_count: int | None
    eval_count: int | None
    ttft_ms: float | None
    total_ms: float
    prompt_eval_ms: float | None
    eval_ms: float | None
    tokens_per_second: float | None
    error: str | None = None
    load_ms: float | None = None
    benchmark_mode: str = "legacy"
    prompt_eval_cached_count: int | None = None


def request_json(
    host: str,
    path: str,
    payload: dict[str, Any] | None = None,
    timeout: float = 60.0,
) -> dict[str, Any]:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{host.rstrip('/')}{path}",
        data=data,
        headers={"Content-Type": "application/json"},
        method="GET" if payload is None else "POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as response:
        body = response.read().decode("utf-8")
    return json.loads(body) if body else {}


def stream_generate(
    host: str,
    payload: dict[str, Any],
    timeout: float,
) -> Iterable[tuple[float, dict[str, Any]]]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{host.rstrip('/')}/api/generate",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as response:
        while True:
            line = response.readline()
            if not line:
                break
            now = time.perf_counter()
            text = line.decode("utf-8").strip()
            if text:
                yield now, json.loads(text)


def list_models(host: str, timeout: float) -> list[str]:
    body = request_json(host, "/api/tags", timeout=timeout)
    names = []
    for model in body.get("models", []):
        name = model.get("name")
        if name and supports_completion(host, name, timeout, model.get("capabilities")):
            names.append(name)
    return sorted(names)


def supports_completion(
    host: str, model: str, timeout: float, capabilities: list[str] | None = None
) -> bool:
    if capabilities is None:
        # Older /api/tags responses omit capabilities; /api/show does not load
        # the model. If an older server omits them there too, preserve support.
        info = request_json(host, "/api/show", {"model": model}, timeout=timeout)
        capabilities = info.get("capabilities")
    return capabilities is None or "completion" in capabilities


def loaded_models(host: str, timeout: float) -> list[str]:
    body = request_json(host, "/api/ps", timeout=timeout)
    return sorted(model["name"] for model in body.get("models", []) if "name" in model)


def unload_model(host: str, model: str, timeout: float) -> None:
    request_json(
        host,
        "/api/generate",
        {
            "model": model,
            "prompt": "",
            "stream": False,
            "keep_alive": 0,
        },
        timeout=timeout,
    )


def unload_loaded_models(host: str, timeout: float, quiet: bool = False) -> None:
    for model in loaded_models(host, timeout):
        if not quiet:
            print(f"unloading already-loaded model: {model}", file=sys.stderr)
        unload_model(host, model, timeout)
    # Unloading can finish asynchronously. Do not start loading the next model
    # until Ollama confirms that the previous runners have gone away.
    deadline = time.monotonic() + timeout
    while loaded_models(host, max(0.001, deadline - time.monotonic())):
        if time.monotonic() >= deadline:
            raise TimeoutError("Timed out waiting for Ollama to unload models")
        time.sleep(0.1)


def benchmark_trial(
    host: str,
    model: str,
    trial: int,
    prompt: str,
    timeout: float,
    num_predict: int,
    temperature: float,
    num_ctx: int = DEFAULT_NUM_CTX,
    seed: int = 0,
    cancel_event: threading.Event | None = None,
) -> TrialResult:
    check_cancelled(cancel_event)
    payload: dict[str, Any] = {
        "model": model,
        "prompt": prompt,
        "stream": True,
        "keep_alive": -1,
        "options": {
            "num_predict": num_predict,
            "temperature": temperature,
            "num_ctx": num_ctx,
            "seed": seed,
        },
    }

    start = time.perf_counter()
    first_token_at: float | None = None
    final: dict[str, Any] = {}

    stream = stream_generate(host, payload, timeout)
    try:
        for received_at, chunk in stream:
            check_cancelled(cancel_event)
            if chunk.get("error"):
                raise RuntimeError(str(chunk["error"]))
            if first_token_at is None and (chunk.get("response") or chunk.get("thinking")):
                first_token_at = received_at
            if chunk.get("done"):
                final = chunk
                break
    finally:
        # Closing the generator closes the HTTP response on early cancellation.
        close = getattr(stream, "close", None)
        if close is not None:
            close()

    end = time.perf_counter()
    if not final:
        raise RuntimeError("Ollama stream ended without a final response")
    if first_token_at is None:
        raise RuntimeError("Ollama returned no generated tokens")
    total_ms = (end - start) * 1000.0
    ttft_ms = None if first_token_at is None else (first_token_at - start) * 1000.0

    eval_count = final.get("eval_count")
    eval_duration_ns = final.get("eval_duration")
    prompt_eval_duration_ns = final.get("prompt_eval_duration")
    tokens_per_second = None
    if isinstance(eval_count, int) and isinstance(eval_duration_ns, int) and eval_duration_ns > 0:
        tokens_per_second = eval_count / (eval_duration_ns / 1_000_000_000)

    return TrialResult(
        model=model,
        trial=trial,
        prompt_eval_count=final.get("prompt_eval_count"),
        eval_count=eval_count,
        ttft_ms=ttft_ms,
        total_ms=total_ms,
        prompt_eval_ms=ns_to_ms(prompt_eval_duration_ns),
        eval_ms=ns_to_ms(eval_duration_ns),
        tokens_per_second=tokens_per_second,
        load_ms=ns_to_ms(final.get("load_duration")),
        prompt_eval_cached_count=final.get("prompt_eval_cached_count"),
    )


def run_benchmarks(
    models: list[str],
    config: argparse.Namespace | SimpleNamespace,
    progress: Callable[[str], None] = lambda message: None,
    cancel_event: threading.Event | None = None,
) -> Iterable[TrialResult]:
    """Use the same isolation, warm-up and cleanup policy for CLI and TUI."""
    if not models:
        return
    mode = "cold" if config.cold_start else "warm"
    for trial in range(1, config.trials + 1):
        # Rotate which model goes first to distribute order effects across rounds.
        offset = (trial - 1) % len(models)
        ordered = models[offset:] + models[:offset]
        for index, model in enumerate(ordered):
            if cancel_event is not None and cancel_event.is_set():
                return
            phase = "unloading models"
            result = None
            try:
                progress(f"{model} trial {trial}/{config.trials}: {phase}")
                unload_loaded_models(config.host, config.timeout, quiet=True)
                check_cancelled(cancel_event)
                kwargs = dict(
                    host=config.host, model=model, trial=trial,
                    timeout=config.timeout, num_predict=config.num_predict,
                    temperature=config.temperature, num_ctx=config.num_ctx, seed=config.seed,
                )
                if cancel_event is not None:
                    kwargs["cancel_event"] = cancel_event
                if not config.cold_start:
                    for warmup in range(config.warmup_runs):
                        phase = f"warm-up {warmup + 1}/{config.warmup_runs} (not scored)"
                        progress(f"{model} trial {trial}/{config.trials}: {phase}")
                        check_cancelled(cancel_event)
                        # A separate prompt avoids priming the exact measured prompt.
                        # Reinitializing each trial avoids reusing a previous runner.
                        benchmark_trial(prompt=WARMUP_PROMPT, **kwargs)
                phase = f"measuring {mode} inference"
                progress(f"{model} trial {trial}/{config.trials}: {phase}")
                check_cancelled(cancel_event)
                result = benchmark_trial(prompt=config.prompt, **kwargs)
                result = replace(result, benchmark_mode=mode)
            except (BenchmarkCancelled, OSError, ValueError, RuntimeError) as exc:
                result = TrialResult(
                    model=model, trial=trial, prompt_eval_count=None, eval_count=None,
                    ttft_ms=None, total_ms=0, prompt_eval_ms=None, eval_ms=None,
                    tokens_per_second=None, error=f"{phase}: {exc}", benchmark_mode=mode,
                )
            finally:
                last = trial == config.trials and index == len(ordered) - 1
                cancelled = cancel_event is not None and cancel_event.is_set()
                if not (config.keep_loaded and last and not cancelled and result is not None and result.error is None):
                    try:
                        unload_loaded_models(config.host, config.timeout, quiet=True)
                    except (OSError, ValueError, RuntimeError) as exc:
                        if result is not None:
                            message = f"cleanup failed: {exc}"
                            result = replace(
                                result, error=f"{result.error}; {message}" if result.error else message
                            )
            yield result


def ns_to_ms(value: Any) -> float | None:
    return value / 1_000_000.0 if isinstance(value, int) else None


def fmt_ms(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.1f}"


def fmt_rate(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.2f}"


def clean_numbers(values: Iterable[float | int | None]) -> list[float]:
    return [float(value) for value in values if value is not None]


def stats(values: Iterable[float | int | None]) -> dict[str, float | int | None]:
    kept = clean_numbers(values)
    if not kept:
        return {
            "n": 0,
            "mean": None,
            "stddev": None,
            "min": None,
            "max": None,
        }
    return {
        "n": len(kept),
        "mean": statistics.fmean(kept),
        "stddev": statistics.stdev(kept) if len(kept) > 1 else 0.0,
        "min": min(kept),
        "max": max(kept),
    }


def summarize_results(results: list[TrialResult]) -> dict[str, dict[str, Any]]:
    by_model: dict[str, list[TrialResult]] = {}
    for result in results:
        by_model.setdefault(result.model, []).append(result)

    metric_names = [
        "ttft_ms",
        "total_ms",
        "tokens_per_second",
        "prompt_eval_ms",
        "eval_ms",
        "load_ms",
        "prompt_eval_cached_count",
        "prompt_eval_count",
        "eval_count",
    ]

    summary: dict[str, dict[str, Any]] = {}
    for model, model_results in by_model.items():
        successful = [result for result in model_results if result.error is None]
        summary[model] = {
            "ok": len(successful),
            "errors": len(model_results) - len(successful),
            "metrics": {
                metric: stats(getattr(result, metric) for result in successful)
                for metric in metric_names
            },
        }
    return summary


def print_summary(results: list[TrialResult]) -> None:
    rows = []
    for model, model_summary in summarize_results(results).items():
        ttft = model_summary["metrics"]["ttft_ms"]
        total = model_summary["metrics"]["total_ms"]
        tokens_per_second = model_summary["metrics"]["tokens_per_second"]
        rows.append(
            (
                model,
                model_summary["ok"],
                model_summary["errors"],
                ttft["n"],
                ttft["mean"],
                ttft["stddev"],
                ttft["min"],
                ttft["max"],
                total["mean"],
                tokens_per_second["mean"],
            )
        )

    rows.sort(key=lambda row: float("inf") if row[4] is None else row[4])

    print()
    print("Summary, sorted by average TTFT:")
    print(
        f"{'model':40} {'ok':>3} {'err':>3} {'n':>3} "
        f"{'ttft_avg':>10} {'ttft_sd':>10} {'ttft_min':>10} {'ttft_max':>10} "
        f"{'total_avg':>10} {'tok/s_avg':>10}"
    )
    print(
        f"{'-' * 40} {'-' * 3:>3} {'-' * 3:>3} {'-' * 3:>3} "
        f"{'-' * 10:>10} {'-' * 10:>10} {'-' * 10:>10} {'-' * 10:>10} "
        f"{'-' * 10:>10} {'-' * 10:>10}"
    )
    for row in rows:
        model, ok, err, n, ttft_mean, ttft_sd, ttft_min, ttft_max, total_mean, tps_mean = row
        print(
            f"{model[:40]:40} {ok:>3} {err:>3} {n:>3} "
            f"{fmt_ms(ttft_mean):>10} {fmt_ms(ttft_sd):>10} "
            f"{fmt_ms(ttft_min):>10} {fmt_ms(ttft_max):>10} "
            f"{fmt_ms(total_mean):>10} {fmt_rate(tps_mean):>10}"
        )


@contextmanager
def atomic_output(path: str, *, newline: str | None = None) -> Iterator[TextIO]:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", newline=newline, dir=target.parent,
        prefix=f".{target.name}.", suffix=".tmp", delete=False,
    ) as handle:
        temporary = Path(handle.name)
        try:
            yield handle
            handle.close()
            temporary.replace(target)
        finally:
            handle.close()
            temporary.unlink(missing_ok=True)


def write_csv(path: str, results: list[TrialResult]) -> None:
    fieldnames = [
        "model",
        "trial",
        "prompt_eval_count",
        "eval_count",
        "ttft_ms",
        "total_ms",
        "prompt_eval_ms",
        "eval_ms",
        "tokens_per_second",
        "load_ms",
        "benchmark_mode",
        "prompt_eval_cached_count",
        "error",
    ]
    with atomic_output(path, newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for result in results:
            writer.writerow({field: getattr(result, field) for field in fieldnames})


def write_json(
    path: str,
    args: argparse.Namespace,
    models: list[str],
    results: list[TrialResult],
    *,
    status: str = "completed",
) -> None:
    payload = {
        "meta": {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "status": status,
            "host": args.host,
            "models": models,
            "trials": args.trials,
            "prompt": args.prompt,
            "timeout": args.timeout,
            "num_predict": args.num_predict,
            "temperature": args.temperature,
            "keep_loaded": args.keep_loaded,
            "benchmark_mode": "cold" if args.cold_start else "warm",
            "warmup_runs": 0 if args.cold_start else args.warmup_runs,
            "warmup_prompt": None if args.cold_start else WARMUP_PROMPT,
            "num_ctx": args.num_ctx,
            "seed": args.seed,
            "model_order": "rotate each trial round",
            "isolation": "unload all models before each trial",
        },
        "summary": summarize_results(results),
        "results": [asdict(result) for result in results],
    }
    with atomic_output(path) as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")


def resolve_results_dir(directory: str | Path | None = None) -> Path:
    directory = directory or os.environ.get("OLLAMA_SPEEDTEST_RESULTS_DIR")
    if directory is None or directory == "":
        directory = user_data_path("ollama-speedtest", appauthor=False) / "results"
    return Path(directory).expanduser().resolve()


def default_result_paths(
    now: datetime | None = None, *, results_dir: str | Path | None = None
) -> tuple[str, str]:
    timestamp = (now or datetime.now()).strftime("%Y%m%d-%H%M%S")
    stem = resolve_results_dir(results_dir) / f"results-{timestamp}"
    return f"{stem}.csv", f"{stem}.json"


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark basic latency metrics for installed Ollama models."
    )
    parser.add_argument("--host", default=DEFAULT_HOST, help=f"Ollama host URL. Default: {DEFAULT_HOST}")
    parser.add_argument("--model", action="append", help="Model to benchmark. Repeat to test multiple models.")
    parser.add_argument("--trials", type=int, default=1, help="Trials per model. Default: 1")
    parser.add_argument("--prompt", default=DEFAULT_PROMPT, help="Prompt used for every benchmark trial.")
    parser.add_argument("--timeout", type=float, default=600.0, help="HTTP timeout in seconds. Default: 600")
    parser.add_argument(
        "--num-predict",
        type=int,
        default=DEFAULT_NUM_PREDICT,
        help=f"Generated tokens requested. Default: {DEFAULT_NUM_PREDICT}",
    )
    parser.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature. Default: 0")
    parser.add_argument(
        "--num-ctx", type=int, default=DEFAULT_NUM_CTX,
        help=f"Context window for every model. Default: {DEFAULT_NUM_CTX}",
    )
    parser.add_argument("--seed", type=int, default=0, help="Generation seed for every request. Default: 0")
    parser.add_argument(
        "--cold-start", action="store_true",
        help="Include model loading in timed requests; skip warm-up. Default: warmed inference.",
    )
    parser.add_argument(
        "--warmup-runs", type=int, default=DEFAULT_WARMUP_RUNS,
        help="Unscored generation requests before each warm trial. Default: 1; ignored for cold starts.",
    )
    parser.add_argument(
        "--results-dir",
        help="Directory for saved results and TUI history. Defaults to OLLAMA_SPEEDTEST_RESULTS_DIR "
        "or the platform's user data directory under ollama-speedtest/results.",
    )
    parser.add_argument(
        "--csv",
        type=os.path.expanduser,
        help="Explicit CSV output path (relative to the working directory). "
        "Default: results-[datetime].csv in the results directory.",
    )
    parser.add_argument(
        "--json",
        type=os.path.expanduser,
        help="Explicit JSON output path (relative to the working directory). "
        "Default: results-[datetime].json in the results directory.",
    )
    parser.add_argument(
        "--keep-loaded",
        action="store_true",
        help="Leave the final model loaded after the run. Models are still isolated before each trial.",
    )
    parser.add_argument(
        "--tui",
        action="store_true",
        help="Launch the interactive TUI. This is the default.",
    )
    parser.add_argument(
        "--cli",
        action="store_true",
        help="Run the non-interactive CLI benchmark instead of launching the TUI.",
    )
    args = parser.parse_args(argv)
    args.results_dir = resolve_results_dir(args.results_dir)
    return args


def validate_args(args: argparse.Namespace) -> None:
    if args.trials < 1:
        raise SystemExit("--trials must be at least 1")
    if args.num_predict < 1:
        raise SystemExit("--num-predict must be at least 1")
    if args.num_ctx < 1:
        raise SystemExit("--num-ctx must be at least 1")
    if not args.cold_start and args.warmup_runs < 1:
        raise SystemExit("--warmup-runs must be at least 1 (use --cold-start to skip warm-up)")
    if args.timeout <= 0:
        raise SystemExit("--timeout must be greater than 0")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    validate_args(args)

    if args.tui or not args.cli:
        from .tui import run_tui

        return run_tui(args)

    try:
        models = args.model or list_models(args.host, args.timeout)
        if args.model:
            unsupported = [model for model in models if not supports_completion(args.host, model, args.timeout)]
            if unsupported:
                print(f"Models do not support text generation: {', '.join(unsupported)}", file=sys.stderr)
                return 2
    except (OSError, ValueError) as exc:
        print(f"Could not inspect Ollama models at {args.host}: {exc}", file=sys.stderr)
        return 2

    if not models:
        print("No text-generation models found. Install one with `ollama pull <model>` first.", file=sys.stderr)
        return 1

    default_csv, default_json = default_result_paths(results_dir=args.results_dir)
    csv_path = args.csv or default_csv
    json_path = args.json or default_json

    mode = "cold (includes loading)" if args.cold_start else "warm (loading and warm-up excluded)"
    print(f"Benchmark mode: {mode}", file=sys.stderr)
    results: list[TrialResult] = []
    for result in run_benchmarks(models, args, lambda message: print(message, file=sys.stderr)):
        if result.error:
            print(f"{result.model} trial {result.trial} failed: {result.error}", file=sys.stderr)
        else:
            print(
                f"{result.model} trial {result.trial}: "
                f"ttft={fmt_ms(result.ttft_ms)} "
                f"load={fmt_ms(result.load_ms)} "
                f"total={fmt_ms(result.total_ms)} "
                f"tok/s={fmt_rate(result.tokens_per_second)}",
                file=sys.stderr,
            )
        results.append(result)

    print_summary(results)
    for path in {csv_path, json_path}:
        Path(path).parent.mkdir(parents=True, exist_ok=True)

    write_csv(csv_path, results)
    print(f"\nwrote CSV: {csv_path}")
    write_json(json_path, args, models, results)
    print(f"wrote JSON: {json_path}")
    return 0 if all(result.error is None for result in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
