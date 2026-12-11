"""Deterministic model backend with generation fencing and append side effects."""

from __future__ import annotations

import hashlib
from collections import deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from .clock import VirtualClock
from .errors import UnknownModelError
from .limits import BoundedEventLog, BoundedRegistry, Limits
from .models import BatchRecord, InputConfig, ModelVersion


def default_catalog() -> Dict[str, ModelVersion]:
    """Registered model versions.  Version IDs are always explicit in batches."""

    alpha_default = InputConfig(name="default", dtype="fp32", shape=(1, 8))
    beta_vision = InputConfig(name="vision", dtype="fp16", shape=(1, 16))
    gamma_small = InputConfig(name="default", dtype="fp32", shape=(1, 4))
    stable_config = InputConfig(name="stable", dtype="fp32", shape=(1, 32))
    models = [
        ModelVersion(
            model_name="alpha",
            version="v1",
            supported_config_keys=(alpha_default.compatibility_key,),
            latency_ms=1.2,
            per_request_ms=0.12,
            switch_cost_ms=20.0,
        ),
        ModelVersion(
            model_name="alpha",
            version="v2",
            supported_config_keys=(alpha_default.compatibility_key,),
            latency_ms=1.0,
            per_request_ms=0.10,
            switch_cost_ms=25.0,
        ),
        ModelVersion(
            model_name="beta",
            version="v1",
            supported_config_keys=(beta_vision.compatibility_key,),
            latency_ms=1.8,
            per_request_ms=0.18,
            switch_cost_ms=30.0,
        ),
        ModelVersion(
            model_name="gamma",
            version="v1",
            supported_config_keys=(gamma_small.compatibility_key,),
            latency_ms=0.8,
            per_request_ms=0.08,
            switch_cost_ms=15.0,
        ),
        ModelVersion(
            model_name="stable",
            version="v1",
            supported_config_keys=(stable_config.compatibility_key,),
            latency_ms=1.0,
            per_request_ms=0.10,
            switch_cost_ms=10.0,
        ),
    ]
    return {model.model_id: model for model in models}


@dataclass
class BackendExecution:
    batch_id: str
    attempt: int
    backend_epoch: int
    duration_ms: float
    outputs: Dict[str, bytes]


@dataclass
class BackendRuntimeState:
    model_id: str
    epoch: int
    executions: int = 0
    appended_outputs: int = 0
    recent_outputs: deque = field(
        default_factory=lambda: deque(maxlen=64)
    )

    @property
    def estimated_bytes(self) -> int:
        output_bytes = sum(len(output) for output in self.recent_outputs)
        return (
            len(self.model_id.encode("utf-8"))
            + output_bytes
            + len(self.recent_outputs) * 32
            + 64
        )


class InferenceBackend:
    """Simulated Triton-like backend.

    The backend is intentionally deterministic.  ``execute`` performs the
    simulated inference and returns outputs; ``commit_appends`` models the
    external output append side effect and is called only after the
    orchestrator's fence/idempotency checks pass.
    """

    def __init__(
        self,
        limits: Limits,
        clock: VirtualClock,
        catalog: Optional[Dict[str, ModelVersion]] = None,
    ):
        self.limits = limits
        self.clock = clock
        self.catalog = dict(catalog if catalog is not None else default_catalog())
        self.epoch = 1
        self.current_model_id: Optional[str] = None
        self.states = BoundedRegistry(
            "backend-state",
            limits.max_backend_states,
            limits.max_backend_state_bytes,
        )
        self.append_events = BoundedEventLog(limits.max_events)
        self.execution_count = 0
        self.append_count = 0
        for model in self.catalog.values():
            self._register_state(model.model_id)

    def _register_state(self, model_id: str) -> BackendRuntimeState:
        state = BackendRuntimeState(model_id=model_id, epoch=self.epoch)
        self.states.put(model_id, state, size=state.estimated_bytes)
        return state

    def register_model(self, model: ModelVersion) -> None:
        self.catalog[model.model_id] = model
        if model.model_id not in self.states:
            self._register_state(model.model_id)

    def get_state(self, model_id: str) -> BackendRuntimeState:
        state = self.states.get(model_id)
        if state is None:
            raise UnknownModelError(f"backend has no state for {model_id!r}")
        return state

    def restart(self, advance_ms: float = 0.0) -> int:
        """Simulate a backend process restart with a new fencing epoch."""
        self.epoch += 1
        self.states.clear()
        for model_id in self.catalog:
            self._register_state(model_id)
        self.current_model_id = None
        if advance_ms:
            self.clock.advance(advance_ms)
        return self.epoch

    def switch_model(self, model_id: str) -> float:
        model = self.catalog.get(model_id)
        if model is None:
            raise UnknownModelError(f"unknown model version {model_id!r}")
        duration_ms = model.switch_cost_ms
        self.clock.advance(duration_ms)
        self.current_model_id = model_id
        return duration_ms

    def render_output(
        self,
        batch: BatchRecord,
        request_uid: str,
        tenant_id: str,
        client_id: str,
        request_id: str,
        payload_digest: str,
    ) -> bytes:
        digest = hashlib.sha256()
        digest.update(b"triton-validator-output-v1\n")
        digest.update(batch.model_id.encode("utf-8"))
        digest.update(b"\n")
        digest.update(batch.input_config.fingerprint.encode("utf-8"))
        digest.update(b"\n")
        digest.update(tenant_id.encode("utf-8"))
        digest.update(b"\n")
        digest.update(client_id.encode("utf-8"))
        digest.update(b"\n")
        digest.update(request_id.encode("utf-8"))
        digest.update(b"\n")
        digest.update(payload_digest.encode("utf-8"))
        return b"OUT-" + digest.hexdigest().encode("ascii")[:32]

    def execute(self, batch: BatchRecord) -> BackendExecution:
        model = self.catalog.get(batch.model_id)
        if model is None:
            raise UnknownModelError(f"unknown model version {batch.model_id!r}")
        if not model.supports(batch.input_config):
            from .errors import CompatibilityError

            raise CompatibilityError(
                f"{batch.model_id} does not support {batch.input_config.compatibility_key!r}"
            )
        state = self.get_state(batch.model_id)
        duration_ms = model.batch_duration_ms(len(batch.members))
        outputs: Dict[str, bytes] = {}
        for member in batch.members:
            outputs[member.request_uid] = self.render_output(
                batch,
                member.request_uid,
                member.tenant_id,
                member.client_id,
                member.request_id,
                member.payload_digest,
            )
        self.execution_count += 1
        state.executions += 1
        return BackendExecution(
            batch_id=batch.batch_id,
            attempt=batch.attempt,
            backend_epoch=self.epoch,
            duration_ms=duration_ms,
            outputs=outputs,
        )

    def commit_appends(
        self, batch: BatchRecord, execution: BackendExecution
    ) -> None:
        """Apply the output-append side effect for a committed execution."""
        state = self.get_state(batch.model_id)
        for member in batch.members:
            output = execution.outputs[member.request_uid]
            self.append_count += 1
            state.appended_outputs += 1
            state.recent_outputs.append(output)
            self.append_events.append(
                {
                    "batch_id": batch.batch_id,
                    "request_uid": member.request_uid,
                    "model_id": batch.model_id,
                    "backend_epoch": execution.backend_epoch,
                    "output_hex": output.hex(),
                }
            )
