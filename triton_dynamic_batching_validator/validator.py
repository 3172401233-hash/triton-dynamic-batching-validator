"""Top-level validation entry point."""

from __future__ import annotations

from typing import Any, Dict

from .benchmark import run_benchmark
from .report import CheckResult, ValidationReport
from .scenarios import run_all_scenarios


def run_full_validation(jobs: int = 120) -> ValidationReport:
    checks = run_all_scenarios()
    metrics: Dict[str, Any] = {}
    try:
        benchmark = run_benchmark(jobs=jobs)
        metrics["benchmark"] = benchmark
        checks.append(
            CheckResult(
                name="performance_slo_and_memory_bounds",
                ok=bool(benchmark["ok"]),
                summary=(
                    "Queue P95, switch time, throughput ratio, fixed memory "
                    "caps and cross-request invariants pass"
                ),
                details=benchmark["slo"],
            )
        )
    except Exception as exc:  # keep the CLI report machine-readable
        checks.append(
            CheckResult(
                name="performance_slo_and_memory_bounds",
                ok=False,
                summary=f"benchmark execution failed: {exc}",
                details={"error_type": type(exc).__name__, "error": str(exc)},
            )
        )

    return ValidationReport(
        ok=all(check.ok for check in checks),
        checks=checks,
        metrics=metrics,
    )
