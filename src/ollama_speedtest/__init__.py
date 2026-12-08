from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import sys
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from platformdirs import user_data_path


DEFAULT_HOST = "http://127.0.0.1:11434"
DEFAULT_PROMPT = "Write one short sentence about measuring software performance."
DEFAULT_NUM_PREDICT = 512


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
    names = [model["name"] for model in body.get("models", []) if "name" in model]
    return sorted(names)


def loaded_models(host: str, timeout: float) -> list[str]:
    try:
        body = request_json(host, "/api/ps", timeout=timeout)
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return []
        raise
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


def benchmark_trial(
    host: str,
    model: str,
    trial: int,
    prompt: str,
    timeout: float,
    num_predict: int,
    temperature: float,
) -> TrialResult:
    payload: dict[str, Any] = {
        "model": model,
        "prompt": prompt,
        "stream": True,
        "keep_alive": -1,
        "options": {
            "num_predict": num_predict,
            "temperature": temperature,
        },
    }

    start = time.perf_counter()
    first_token_at: float | None = None
    final: dict[str, Any] = {}

    for received_at, chunk in stream_generate(host, payload, timeout):
        if first_token_at is None and (
            chunk.get("response") or chunk.get("thinking") or not chunk.get("done")
        ):
            first_token_at = received_at
        if chunk.get("done"):
            final = chunk
            break

    end = time.perf_counter()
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
    )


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
        "error",
    ]
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for result in results:
            writer.writerow({field: getattr(result, field) for field in fieldnames})


def write_json(
    path: str,
    args: argparse.Namespace,
    models: list[str],
    results: list[TrialResult],
) -> None:
    payload = {
        "meta": {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "host": args.host,
            "models": models,
            "trials": args.trials,
            "prompt": args.prompt,
            "timeout": args.timeout,
            "num_predict": args.num_predict,
            "temperature": args.temperature,
            "keep_loaded": args.keep_loaded,
        },
        "summary": summarize_results(results),
        "results": [asdict(result) for result in results],
    }
    with open(path, "w", encoding="utf-8") as handle:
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
        help="Do not unload models before and after each trial.",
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


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    validate_args(args)

    if args.tui or not args.cli:
        from .tui import run_tui

        return run_tui(args)

    try:
        models = args.model or list_models(args.host, args.timeout)
    except urllib.error.URLError as exc:
        print(f"Could not reach Ollama at {args.host}: {exc}", file=sys.stderr)
        return 2

    if not models:
        print("No Ollama models found. Install one with `ollama pull <model>` first.", file=sys.stderr)
        return 1

    default_csv, default_json = default_result_paths(results_dir=args.results_dir)
    csv_path = args.csv or default_csv
    json_path = args.json or default_json

    results: list[TrialResult] = []
    for model in models:
        for trial in range(1, args.trials + 1):
            print(f"benchmarking {model} trial {trial}/{args.trials}", file=sys.stderr)
            try:
                if not args.keep_loaded:
                    unload_loaded_models(args.host, args.timeout, quiet=True)
                result = benchmark_trial(
                    host=args.host,
                    model=model,
                    trial=trial,
                    prompt=args.prompt,
                    timeout=args.timeout,
                    num_predict=args.num_predict,
                    temperature=args.temperature,
                )
                print(
                    f"{model} trial {trial}: "
                    f"ttft={fmt_ms(result.ttft_ms)} "
                    f"total={fmt_ms(result.total_ms)} "
                    f"tok/s={fmt_rate(result.tokens_per_second)}",
                    file=sys.stderr,
                )
                results.append(result)
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
                message = str(exc)
                print(f"{model} trial {trial} failed: {message}", file=sys.stderr)
                results.append(
                    TrialResult(
                        model=model,
                        trial=trial,
                        prompt_eval_count=None,
                        eval_count=None,
                        ttft_ms=None,
                        total_ms=0,
                        prompt_eval_ms=None,
                        eval_ms=None,
                        tokens_per_second=None,
                        error=message,
                    )
                )
            finally:
                if not args.keep_loaded:
                    try:
                        unload_model(args.host, model, args.timeout)
                    except urllib.error.URLError as exc:
                        print(f"warning: failed to unload {model}: {exc}", file=sys.stderr)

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
