"""Command line entry point: ``vecbench <command>``."""

import argparse
import sys
import time
from collections.abc import Sequence
from pathlib import Path

from pydantic import ValidationError

from vecbench.bench import PRESETS, BenchConfig, run_benchmark, write_result

DEFAULT_RESULT = Path("results/benchmark.json")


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
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="vecbench", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    bench = commands.add_parser("bench", help="run the benchmark and write the result JSON")
    bench.add_argument("--preset", choices=sorted(PRESETS), default="full")
    bench.add_argument("--runs", type=int, help="override the preset's run count (>= 5)")
    bench.add_argument("--out", type=Path, default=DEFAULT_RESULT)
    bench.set_defaults(handler=_bench)

    args = parser.parse_args(argv)
    code: int = args.handler(args)
    return code


if __name__ == "__main__":
    sys.exit(main())
