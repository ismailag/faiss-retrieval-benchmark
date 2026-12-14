"""Command line entry point: ``vecbench <command>``."""

import argparse
import sys
import time
from collections.abc import Sequence
from pathlib import Path

from pydantic import ValidationError

from vecbench.bench import (
    PRESETS,
    BenchConfig,
    BenchmarkResult,
    load_result,
    run_benchmark,
    write_result,
)
from vecbench.report import render_report

DEFAULT_RESULT = Path("results/benchmark.json")
DEFAULT_CHARTS = Path("docs/charts")
DEFAULT_README = Path("README.md")


def _render(result: BenchmarkResult, args: argparse.Namespace) -> int:
    try:
        written = render_report(result, charts_dir=args.charts, readme=args.readme)
    except (FileNotFoundError, ValueError) as error:
        print(f"cannot update the report: {error}", file=sys.stderr)
        return 2
    for path in written:
        print(f"wrote {path}")
    return 0


def _bench(args: argparse.Namespace) -> int:
    config = PRESETS[args.preset]
    if args.runs is not None:
        try:
            config = BenchConfig.model_validate({**config.model_dump(), "runs": args.runs})
        except ValidationError as error:
            print(f"invalid configuration: {error}", file=sys.stderr)
            return 2

    def progress(message: str) -> None:
        print(f"[{time.strftime('%H:%M:%S')}] {message}", file=sys.stderr, flush=True)

    started = time.perf_counter()
    result = run_benchmark(config, progress=progress)
    write_result(result, args.out)
    cases = sum(len(index.searches) for index in result.indexes)
    print(
        f"wrote {args.out}: {len(result.indexes)} indexes, {cases} search cases, "
        f"{config.runs} runs, {time.perf_counter() - started:.0f} s"
    )
    return _render(result, args) if args.report else 0


def _report(args: argparse.Namespace) -> int:
    try:
        result = load_result(args.result)
    except FileNotFoundError:
        print(f"no result file at {args.result}; run `vecbench bench` first", file=sys.stderr)
        return 2
    return _render(result, args)


def _add_report_paths(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--charts", type=Path, default=DEFAULT_CHARTS, help="SVG output folder")
    parser.add_argument("--readme", type=Path, default=DEFAULT_README, help="README to update")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="vecbench", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    bench = commands.add_parser("bench", help="run the benchmark and write the result JSON")
    bench.add_argument("--preset", choices=sorted(PRESETS), default="full")
    bench.add_argument("--runs", type=int, help="override the preset's run count (>= 5)")
    bench.add_argument("--out", type=Path, default=DEFAULT_RESULT)
    bench.add_argument(
        "--report", action="store_true", help="also write the charts and the README results"
    )
    _add_report_paths(bench)
    bench.set_defaults(handler=_bench)

    report = commands.add_parser("report", help="write charts and README results from a result")
    report.add_argument("--result", type=Path, default=DEFAULT_RESULT)
    _add_report_paths(report)
    report.set_defaults(handler=_report)

    args = parser.parse_args(argv)
    code: int = args.handler(args)
    return code


if __name__ == "__main__":
    sys.exit(main())
