"""Deterministic validator for safe Triton-style dynamic batching.

The package implements a small reference orchestrator rather than talking to a
real Triton server.  It exercises identity scoping, homogeneous batches,
cancellation/timeouts, idempotent retries, backend fencing, bounded state and
the requested latency/throughput guardrails.
"""

from .errors import (
    CapacityExceeded,
    CompatibilityError,
    FencingError,
    UnknownModelError,
    ValidatorError,
)
from .limits import Limits, Usage
from .models import (
    BatchStatus,
    ClientIdentity,
    InputConfig,
    ModelVersion,
    RequestSpec,
    RequestState,
    FailureCode,
)
from .server import DynamicBatchingServer
from .benchmark import run_benchmark
from .validator import run_full_validation
from .report import CheckResult, ValidationReport

__version__ = "1.0.0"

__all__ = [
    "CapacityExceeded",
    "CheckResult",
    "CompatibilityError",
    "DynamicBatchingServer",
    "FailureCode",
    "FencingError",
    "InputConfig",
    "Limits",
    "ModelVersion",
    "RequestSpec",
    "RequestState",
    "BatchStatus",
    "ClientIdentity",
    "UnknownModelError",
    "Usage",
    "ValidationReport",
    "ValidatorError",
    "__version__",
    "run_benchmark",
    "run_full_validation",
]
