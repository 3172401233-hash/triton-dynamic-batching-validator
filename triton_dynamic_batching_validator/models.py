"""Domain objects and identity rules for dynamic batching."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


class RequestState:
    QUEUED = "queued"
    BATCHED = "batched"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELED = "canceled"
    TIMEOUT = "timeout"

    TERMINAL = frozenset(
        {SUCCEEDED, FAILED, CANCELED, TIMEOUT}
    )


class BatchStatus:
    PREPARED = "prepared"
    DISPATCHED = "dispatched"
    COMMITTED = "committed"
    ABORTED = "aborted"
    FENCED = "fenced"


class FailureCode:
    MODEL_NOT_FOUND = "model_not_found"
    INCOMPATIBLE_BATCH = "incompatible_batch"
    CANCELED = "client_canceled"
    TIMEOUT = "timeout"
    QUEUE_FULL = "queue_full"
    BACKEND_ERROR = "backend_error"
    FENCED = "stale_backend_attempt"
    CAPACITY_EXCEEDED = "capacity_exceeded"


@dataclass(frozen=True)
class InputConfig:
    """Explicit input contract.  Exact compatibility key is part of a batch."""

    name: str = "default"
    dtype: str = "fp32"
    shape: Tuple[int, ...] = (1, 8)

    def __post_init__(self) -> None:
        if not self.name or not self.dtype:
            raise ValueError("input config name and dtype are required")
        shape = tuple(int(dim) for dim in self.shape)
        if not shape or any(dim <= 0 for dim in shape):
            raise ValueError("input shape must contain positive dimensions")
        object.__setattr__(self, "shape", shape)

    @property
    def compatibility_key(self) -> str:
        return "|".join(
            [self.name, self.dtype, ",".join(str(dim) for dim in self.shape)]
        )

    @property
    def fingerprint(self) -> str:
        return hashlib.sha256(
            self.compatibility_key.encode("utf-8")
        ).hexdigest()[:16]

    @property
    def estimated_bytes(self) -> int:
        return len(self.compatibility_key.encode("utf-8")) + 32

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "dtype": self.dtype,
            "shape": list(self.shape),
            "compatibility_key": self.compatibility_key,
            "fingerprint": self.fingerprint,
        }


@dataclass(frozen=True)
class ModelVersion:
    model_name: str
    version: str
    supported_config_keys: Tuple[str, ...]
    latency_ms: float = 2.0
    per_request_ms: float = 0.20
    switch_cost_ms: float = 25.0

    def __post_init__(self) -> None:
        if not self.model_name or not self.version:
            raise ValueError("model name and version are required")
        if self.latency_ms < 0 or self.per_request_ms < 0:
            raise ValueError("model latency must be non-negative")
        if self.switch_cost_ms < 0 or self.switch_cost_ms > 3000.0:
            raise ValueError("switch cost must be within the 3 second SLO")

    @property
    def model_id(self) -> str:
        return f"{self.model_name}:{self.version}"

    def supports(self, config: InputConfig) -> bool:
        return config.compatibility_key in self.supported_config_keys

    def batch_duration_ms(self, member_count: int) -> float:
        return self.latency_ms + self.per_request_ms * max(0, member_count)

    @property
    def estimated_bytes(self) -> int:
        return len(self.model_id.encode("utf-8")) + sum(
            len(key.encode("utf-8")) for key in self.supported_config_keys
        ) + 64

    def to_dict(self) -> Dict[str, Any]:
        return {
            "model_id": self.model_id,
            "model_name": self.model_name,
            "version": self.version,
            "supported_config_keys": list(self.supported_config_keys),
            "latency_ms": self.latency_ms,
            "per_request_ms": self.per_request_ms,
            "switch_cost_ms": self.switch_cost_ms,
        }


@dataclass(frozen=True)
class ClientIdentity:
    tenant_id: str
    client_id: str
    request_id: str

    def __post_init__(self) -> None:
        if not all(
            isinstance(value, str) and value
            for value in (self.tenant_id, self.client_id, self.request_id)
        ):
            raise ValueError("tenant, client and request IDs must be non-empty")

    @property
    def routing_key(self) -> Tuple[str, str, str]:
        return self.tenant_id, self.client_id, self.request_id

    @property
    def estimated_bytes(self) -> int:
        return sum(len(value.encode("utf-8")) for value in self.routing_key) + 24

    def to_dict(self) -> Dict[str, Any]:
        return {
            "tenant_id": self.tenant_id,
            "client_id": self.client_id,
            "request_id": self.request_id,
        }


@dataclass(frozen=True)
class RequestSpec:
    request_id: str
    tenant_id: str = "tenant-a"
    client_id: str = "client-a"
    model_id: str = "alpha:v1"
    input_config: InputConfig = field(default_factory=InputConfig)
    payload: bytes = b"request"
    timeout_ms: float = 1000.0
    priority: int = 0

    def __post_init__(self) -> None:
        if not self.request_id:
            raise ValueError("request_id is required")
        if self.timeout_ms <= 0:
            raise ValueError("timeout_ms must be positive")
        if not isinstance(self.payload, (bytes, bytearray)):
            raise TypeError("payload must be bytes")
        object.__setattr__(self, "payload", bytes(self.payload))

    @property
    def identity(self) -> ClientIdentity:
        return ClientIdentity(self.tenant_id, self.client_id, self.request_id)

    @property
    def payload_digest(self) -> str:
        return hashlib.sha256(self.payload).hexdigest()

    def deadline_at(self, enqueued_at_ms: float) -> float:
        return enqueued_at_ms + self.timeout_ms

    @property
    def estimated_bytes(self) -> int:
        return (
            len(self.request_id.encode("utf-8"))
            + len(self.tenant_id.encode("utf-8"))
            + len(self.client_id.encode("utf-8"))
            + len(self.model_id.encode("utf-8"))
            + self.input_config.estimated_bytes
            + len(self.payload)
            + 48
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "request_id": self.request_id,
            "tenant_id": self.tenant_id,
            "client_id": self.client_id,
            "model_id": self.model_id,
            "input_config": self.input_config.to_dict(),
            "payload_hex": self.payload.hex(),
            "payload_digest": self.payload_digest,
            "timeout_ms": self.timeout_ms,
            "priority": self.priority,
        }


@dataclass
class RequestHandle:
    request_uid: str
    identity: ClientIdentity
    request_id: str

    @property
    def estimated_bytes(self) -> int:
        return len(self.request_uid.encode("utf-8")) + self.identity.estimated_bytes


@dataclass
class RequestRecord:
    request_uid: str
    spec: RequestSpec
    identity: ClientIdentity
    created_at_ms: float
    enqueued_at_ms: float
    deadline_ms: float
    state: str = RequestState.QUEUED
    batch_id: Optional[str] = None
    attempts: int = 0
    dispatch_at_ms: Optional[float] = None
    completed_at_ms: Optional[float] = None
    queue_wait_ms: Optional[float] = None
    result: Optional[bytes] = None
    failure_code: Optional[str] = None
    billed_units: int = 0
    cancel_requested: bool = False

    @property
    def is_terminal(self) -> bool:
        return self.state in RequestState.TERMINAL

    @property
    def estimated_bytes(self) -> int:
        return (
            len(self.request_uid.encode("utf-8"))
            + self.spec.estimated_bytes
            + self.identity.estimated_bytes
            + (len(self.result) if self.result else 0)
            + 96
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "request_uid": self.request_uid,
            "spec": self.spec.to_dict(),
            "identity": self.identity.to_dict(),
            "created_at_ms": self.created_at_ms,
            "enqueued_at_ms": self.enqueued_at_ms,
            "deadline_ms": self.deadline_ms,
            "state": self.state,
            "batch_id": self.batch_id,
            "attempts": self.attempts,
            "dispatch_at_ms": self.dispatch_at_ms,
            "completed_at_ms": self.completed_at_ms,
            "queue_wait_ms": self.queue_wait_ms,
            "result_hex": self.result.hex() if self.result else None,
            "failure_code": self.failure_code,
            "billed_units": self.billed_units,
            "cancel_requested": self.cancel_requested,
        }


@dataclass(frozen=True)
class CancellationRecord:
    cancellation_id: str
    request_uid: str
    identity: ClientIdentity
    reason: str
    requested_at_ms: float
    applied_at_ms: Optional[float] = None
    state: str = "recorded"

    @property
    def estimated_bytes(self) -> int:
        return (
            len(self.cancellation_id.encode("utf-8"))
            + len(self.request_uid.encode("utf-8"))
            + self.identity.estimated_bytes
            + len(self.reason.encode("utf-8"))
            + 48
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "cancellation_id": self.cancellation_id,
            "request_uid": self.request_uid,
            "identity": self.identity.to_dict(),
            "reason": self.reason,
            "requested_at_ms": self.requested_at_ms,
            "applied_at_ms": self.applied_at_ms,
            "state": self.state,
        }


@dataclass(frozen=True)
class BatchMember:
    request_uid: str
    tenant_id: str
    client_id: str
    request_id: str
    payload: bytes
    payload_digest: str

    @property
    def identity(self) -> ClientIdentity:
        return ClientIdentity(self.tenant_id, self.client_id, self.request_id)

    @property
    def estimated_bytes(self) -> int:
        return (
            len(self.request_uid.encode("utf-8"))
            + len(self.tenant_id.encode("utf-8"))
            + len(self.client_id.encode("utf-8"))
            + len(self.request_id.encode("utf-8"))
            + len(self.payload)
            + len(self.payload_digest)
            + 48
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "request_uid": self.request_uid,
            "tenant_id": self.tenant_id,
            "client_id": self.client_id,
            "request_id": self.request_id,
            "payload_digest": self.payload_digest,
        }


@dataclass
class BatchRecord:
    batch_id: str
    idempotency_key: str
    model_id: str
    input_config: InputConfig
    members: List[BatchMember]
    created_at_ms: float
    status: str = BatchStatus.PREPARED
    attempt: int = 1
    backend_epoch: int = 0
    dispatched_at_ms: Optional[float] = None
    committed_at_ms: Optional[float] = None
    duration_ms: float = 0.0
    retry_count: int = 0
    failure_code: Optional[str] = None
    result_by_uid: Dict[str, bytes] = field(default_factory=dict)

    @property
    def member_uids(self) -> List[str]:
        return [member.request_uid for member in self.members]

    @property
    def estimated_bytes(self) -> int:
        return (
            len(self.batch_id.encode("utf-8"))
            + len(self.idempotency_key.encode("utf-8"))
            + len(self.model_id.encode("utf-8"))
            + self.input_config.estimated_bytes
            + sum(member.estimated_bytes for member in self.members)
            + sum(len(output) for output in self.result_by_uid.values())
            + 128
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "batch_id": self.batch_id,
            "idempotency_key": self.idempotency_key,
            "model_id": self.model_id,
            "input_config": self.input_config.to_dict(),
            "members": [member.to_dict() for member in self.members],
            "created_at_ms": self.created_at_ms,
            "status": self.status,
            "attempt": self.attempt,
            "backend_epoch": self.backend_epoch,
            "dispatched_at_ms": self.dispatched_at_ms,
            "committed_at_ms": self.committed_at_ms,
            "duration_ms": self.duration_ms,
            "retry_count": self.retry_count,
            "failure_code": self.failure_code,
            "result_uids": list(self.result_by_uid.keys()),
        }


@dataclass
class ResponseEnvelope:
    request_uid: str
    request_id: str
    tenant_id: str
    client_id: str
    batch_id: Optional[str]
    model_id: str
    status: str
    created_at_ms: float
    output: Optional[bytes] = None
    error_code: Optional[str] = None
    delivered: bool = False

    @property
    def routing_identity(self) -> ClientIdentity:
        return ClientIdentity(self.tenant_id, self.client_id, self.request_id)

    @property
    def estimated_bytes(self) -> int:
        return (
            len(self.request_uid.encode("utf-8"))
            + len(self.request_id.encode("utf-8"))
            + len(self.tenant_id.encode("utf-8"))
            + len(self.client_id.encode("utf-8"))
            + len(self.model_id.encode("utf-8"))
            + (len(self.batch_id) if self.batch_id else 0)
            + (len(self.output) if self.output else 0)
            + (len(self.error_code) if self.error_code else 0)
            + 80
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "request_uid": self.request_uid,
            "request_id": self.request_id,
            "tenant_id": self.tenant_id,
            "client_id": self.client_id,
            "batch_id": self.batch_id,
            "model_id": self.model_id,
            "status": self.status,
            "created_at_ms": self.created_at_ms,
            "output_hex": self.output.hex() if self.output else None,
            "error_code": self.error_code,
            "delivered": self.delivered,
        }


def group_key_for_spec(spec: RequestSpec) -> Tuple[str, str]:
    return spec.model_id, spec.input_config.compatibility_key


def ensure_same_batch(specs: List[RequestSpec]) -> None:
    """Raise CompatibilityError unless every spec shares one model/input."""
    from .errors import CompatibilityError

    if not specs:
        raise CompatibilityError("cannot build an empty batch")
    first_key = group_key_for_spec(specs[0])
    for spec in specs[1:]:
        key = group_key_for_spec(spec)
        if key != first_key:
            raise CompatibilityError(
                f"batch mixes {first_key!r} and {key!r}; "
                "split by explicit model version and input configuration"
            )
