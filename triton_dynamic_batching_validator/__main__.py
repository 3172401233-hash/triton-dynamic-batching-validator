"""Command-line entry point: ``python -m triton_dynamic_batching_validator``."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Optional, Sequence

from .benchmark import run_benchmark
from .validator import run_full_validation


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="triton_dynamic_batching_validator",
        description=(
            "Run deterministic Triton dynamic-batching safety scenarios and SLO benchmarks."
        ),
    )
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="run only the throughput/latency/memory benchmark",
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=120,
        help="primary workload size for the benchmark (default: 120)",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.jobs <= 0:
        print("--jobs must be positive", file=sys.stderr)
        return 2
    if args.benchmark:
        report = run_benchmark(jobs=args.jobs)
        payload = report
        ok = bool(report.get("ok"))
    else:
        validation = run_full_validation(jobs=args.jobs)
        payload = validation.to_dict()
        ok = validation.ok
    print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=False))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
