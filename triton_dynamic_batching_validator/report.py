"""Report structures shared by scenarios and the CLI."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List

@dataclass
class CheckResult:
    name: str
    ok: bool
    summary: str
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "ok": self.ok,
            "summary": self.summary,
            "details": self.details,
        }


@dataclass
class ValidationReport:
    ok: bool
    checks: List[CheckResult]
    metrics: Dict[str, Any] = field(default_factory=dict)
    version: str = "1.0.0"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ok": self.ok,
            "version": self.version,
            "checks": [check.to_dict() for check in self.checks],
            "metrics": self.metrics,
        }
