"""Safe dynamic-batching orchestrator used by the validator scenarios."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from .backend import BackendExecution, InferenceBackend
from .clock import VirtualClock
from .errors import CapacityExceeded, CompatibilityError, FencingError, UnknownModelError
from .limits import BoundedEventLog, BoundedQueue, BoundedRegistry, Limits
from .models import (
    BatchMember,
    BatchRecord,
    BatchStatus,
    CancellationRecord,
    ClientIdentity,
    FailureCode,
    RequestHandle,
    RequestRecord,
    RequestSpec,
    RequestState,
    ResponseEnvelope,
    ensure_same_batch,
    group_key_for_spec,
)
from .routing import ResponseRegistry


@dataclass
class BatchRetryOutcome:
    batch_id: str
    executed: bool
    cached: bool
    status: str
    outputs: Dict[str, bytes]
    attempt: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "batch_id": self.batch_id,
            "executed": self.executed,
            "cached": self.cached,
            "status": self.status,
            "attempt": self.attempt,
            "output_count": len(self.outputs),
        }


class DynamicBatchingServer:
    """Reference server enforcing batch and delivery invariants."""

    def __init__(
        self,
        limits: Optional[Limits] = None,
        clock: Optional[VirtualClock] = None,
        backend: Optional[InferenceBackend] = None,
    ):
        self.limits = limits or Limits()
        self.clock = clock or VirtualClock()
        self.backend = backend or InferenceBackend(self.limits, self.clock)
        self.queue = BoundedQueue(
            "request-queue",
            self.limits.max_queue_requests,
            self.limits.max_queue_bytes,
        )
        self.requests = BoundedRegistry(
            "request-records",
            self.limits.max_request_records,
            8 * 1024 * 1024,
        )
        self.batches = BoundedRegistry(
            "batch-records",
            self.limits.max_batch_records,
            8 * 1024 * 1024,
        )
        self.cancellations = BoundedRegistry(
            "cancellation-records",
            self.limits.max_cancellation_records,
            2 * 1024 * 1024,
        )
        self.responses = ResponseRegistry(self.limits)
        self.events = BoundedEventLog(self.limits.max_events)

        self._sequence = 0
        self._batch_sequence = 0
        self._cancellation_sequence = 0
        self._identity_active: Dict[ClientIdentity, str] = {}

        self.queue_wait_samples: List[float] = []
        self.switch_durations_ms: List[float] = []
        self.submitted_count = 0
        self.succeeded_count = 0
        self.failed_count = 0
        self.canceled_count = 0
        self.timeout_count = 0
        self.duplicate_batch_replays = 0
        self.stale_callbacks_rejected = 0
        self.stale_settlements_rejected = 0
        self.backend_restarts = 0
        self.mixed_batch_rejections = 0
        self.failure_counts: Dict[str, int] = {}

    @property
    def queue_size(self) -> int:
        return len(self.queue)

    def record(self, event_type: str, **details: Any) -> None:
        event = {"at_ms": self.clock.now(), "type": event_type}
        event.update(details)
        self.events.append(event)

    def usage(self) -> Dict[str, Dict[str, Any]]:
        return {
            "request_queue": self.queue.usage().to_dict(),
            "request_records": self.requests.usage().to_dict(),
            "batch_records": self.batches.usage().to_dict(),
            "cancellation_records": self.cancellations.usage().to_dict(),
            "response_mappings": self.responses.usage().to_dict(),
            "backend_state": self.backend.states.usage().to_dict(),
            "events": {
                "name": "event-ring",
                "entries": len(self.events),
                "bytes": 0,
                "max_entries": self.limits.max_events,
                "max_bytes": 0,
                "within_limits": len(self.events) <= self.limits.max_events,
            },
        }

    def memory_within_limits(self) -> bool:
        return all(
            item.get("within_limits", True) for item in self.usage().values()
        )

    def submit(self, spec: RequestSpec) -> RequestHandle:
        model = self.backend.catalog.get(spec.model_id)
        if model is None:
            raise UnknownModelError(f"unknown model version {spec.model_id!r}")
        if not model.supports(spec.input_config):
            raise CompatibilityError(
                f"{spec.model_id!r} cannot use input config "
                f"{spec.input_config.compatibility_key!r}"
            )

        now = self.clock.now()
        self._sequence += 1
        request_uid = f"req-{self._sequence:06d}"
        identity = spec.identity
        record = RequestRecord(
            request_uid=request_uid,
            spec=spec,
            identity=identity,
            created_at_ms=now,
            enqueued_at_ms=now,
            deadline_ms=spec.deadline_at(now),
        )
        self.requests.put(request_uid, record)
        try:
            self.queue.enqueue(record)
        except CapacityExceeded:
            self.requests.discard(request_uid)
            raise
        self._identity_active[identity] = request_uid
        self.submitted_count += 1
        self.record(
            "request.submitted",
            request_uid=request_uid,
            request_id=spec.request_id,
            tenant_id=spec.tenant_id,
            client_id=spec.client_id,
            model_id=spec.model_id,
        )
        return RequestHandle(request_uid, identity, spec.request_id)

    def reorder_queue(self, key=None) -> None:
        if key is None:
            def sort_key(record: RequestRecord):
                return (
                    record.deadline_ms,
                    -record.spec.priority,
                    record.enqueued_at_ms,
                    record.request_uid,
                )
            key = sort_key
        self.queue.reorder(key)
        self.record("queue.reordered", entries=len(self.queue))

    def cancel(
        self,
        handle: Optional[RequestHandle] = None,
        *,
        request_uid: Optional[str] = None,
        identity: Optional[ClientIdentity] = None,
        reason: str = "client_cancel",
    ) -> bool:
        if handle is not None:
            uid = handle.request_uid
        elif request_uid is not None:
            uid = request_uid
        elif identity is not None:
            uid = self._identity_active.get(identity)
        else:
            raise ValueError("a handle, request_uid or identity is required")
        if not uid:
            return False
        record = self.requests.get(uid)
        if record is None or record.is_terminal:
            return False

        now = self.clock.now()
        is_timeout = reason == "timeout"
        code = FailureCode.TIMEOUT if is_timeout else FailureCode.CANCELED
        self._cancellation_sequence += 1
        cancellation_id = f"cancel-{self._cancellation_sequence:06d}"
        cancellation = CancellationRecord(
            cancellation_id=cancellation_id,
            request_uid=uid,
            identity=record.identity,
            reason=reason,
            requested_at_ms=now,
            applied_at_ms=now,
            state="applied",
        )
        self.cancellations.put(cancellation_id, cancellation)
        record.cancel_requested = True

        if record.state == RequestState.QUEUED:
            self.queue.remove(record)
            self._settle_failure(record, code, reason, now)
        elif record.state == RequestState.BATCHED and record.batch_id:
            batch = self.batches.get(record.batch_id)
            if batch is not None:
                self._remove_batch_member(batch, uid)
                if not batch.members:
                    batch.status = BatchStatus.ABORTED
                    batch.failure_code = code
                    self.batches.put(
                        batch.batch_id, batch, size=batch.estimated_bytes
                    )
            self._settle_failure(record, code, reason, now)
        else:
            self._settle_failure(record, code, reason, now)

        if is_timeout:
            self.timeout_count += 1
        else:
            self.canceled_count += 1
        self.record(
            "request.canceled",
            request_uid=uid,
            reason=reason,
            code=code,
            state=record.state,
            cancellation_id=cancellation_id,
        )
        return True

    def expire_timeouts(self) -> int:
        expired = [
            record
            for record in self.queue.items()
            if self.clock.now() >= record.deadline_ms
        ]
        for record in expired:
            self.cancel(request_uid=record.request_uid, reason="timeout")
        return len(expired)

    def tick(self, force: bool = False) -> List[str]:
        self.expire_timeouts()
        batch_ids: List[str] = []
        while True:
            batch = self._form_batch(force=force)
            if batch is None:
                break
            self._dispatch_batch(batch)
            batch_ids.append(batch.batch_id)
        return batch_ids

    def _form_batch(self, force: bool = False) -> Optional[BatchRecord]:
        queued = self.queue.items()
        if not queued:
            return None
        head = queued[0]
        now = self.clock.now()
        oldest_wait = now - head.enqueued_at_ms
        due = (
            force
            or len(queued) >= self.limits.max_batch_size
            or oldest_wait >= self.limits.batch_window_ms
        )
        if not due:
            return None

        head_key = group_key_for_spec(head.spec)
        candidates: List[RequestRecord] = []
        for record in queued:
            if len(candidates) >= self.limits.max_batch_size:
                break
            if group_key_for_spec(record.spec) == head_key:
                candidates.append(record)

        ensure_same_batch([record.spec for record in candidates])
        self._batch_sequence += 1
        batch_id = f"batch-{self._batch_sequence:06d}"
        members = [
            BatchMember(
                request_uid=record.request_uid,
                tenant_id=record.spec.tenant_id,
                client_id=record.spec.client_id,
                request_id=record.spec.request_id,
                payload=record.spec.payload,
                payload_digest=record.spec.payload_digest,
            )
            for record in candidates
        ]
        id_material = sorted(
            (member.request_uid, member.payload_digest) for member in members
        )
        digest = hashlib.sha256()
        digest.update(head_key[0].encode("utf-8"))
        digest.update(b"|")
        digest.update(head_key[1].encode("utf-8"))
        for request_uid, payload_digest in id_material:
            digest.update(b"\n")
            digest.update(request_uid.encode("utf-8"))
            digest.update(b":")
            digest.update(payload_digest.encode("utf-8"))
        idempotency_key = digest.hexdigest()
        batch = BatchRecord(
            batch_id=batch_id,
            idempotency_key=idempotency_key,
            model_id=head.spec.model_id,
            input_config=head.spec.input_config,
            members=members,
            created_at_ms=now,
        )
        self.batches.put(batch_id, batch, size=batch.estimated_bytes)
        self.queue.remove_many(candidates)
        for record in candidates:
            record.state = RequestState.BATCHED
            record.batch_id = batch_id
            record.attempts += 1
        self.record(
            "batch.formed",
            batch_id=batch_id,
            idempotency_key=idempotency_key,
            model_id=batch.model_id,
            input_config=batch.input_config.compatibility_key,
            member_count=len(members),
        )
        return batch

    def _remove_batch_member(self, batch: BatchRecord, request_uid: str) -> None:
        batch.members = [
            member
            for member in batch.members
            if member.request_uid != request_uid
        ]
        self.batches.put(batch.batch_id, batch, size=batch.estimated_bytes)

    def _dispatch_batch(self, batch: BatchRecord) -> None:
        now = self.clock.now()
        batch.status = BatchStatus.DISPATCHED
        batch.dispatched_at_ms = now
        batch.backend_epoch = self.backend.epoch
        self.batches.put(batch.batch_id, batch, size=batch.estimated_bytes)

        active_members: List[BatchMember] = []
        for member in batch.members:
            record = self.requests.get(member.request_uid)
            if record is None:
                continue
            if record.is_terminal or record.cancel_requested:
                if not record.is_terminal:
                    self._settle_failure(
                        record, FailureCode.CANCELED, "client_cancel", now
                    )
                continue
            active_members.append(member)

        if not active_members:
            batch.status = BatchStatus.ABORTED
            batch.failure_code = FailureCode.CANCELED
            self.batches.put(
                batch.batch_id, batch, size=batch.estimated_bytes
            )
            self.record(
                "batch.aborted",
                batch_id=batch.batch_id,
                reason="all_canceled",
            )
            return

        if len(active_members) != len(batch.members):
            batch.members = active_members
            self.batches.put(
                batch.batch_id, batch, size=batch.estimated_bytes
            )

        for member in batch.members:
            record = self.requests.get(member.request_uid)
            if record is None:
                continue
            record.state = RequestState.RUNNING
            record.dispatch_at_ms = now
            record.queue_wait_ms = now - record.enqueued_at_ms
            self.queue_wait_samples.append(record.queue_wait_ms)

        execution = self.backend.execute(batch)
        self.clock.advance(execution.duration_ms)
        batch.duration_ms = execution.duration_ms
        self._commit_execution(batch, execution)

    def _commit_execution(
        self, batch: BatchRecord, execution: BackendExecution
    ) -> None:
        if (
            execution.batch_id != batch.batch_id
            or execution.attempt != batch.attempt
        ):
            raise FencingError(
                f"execution {execution.batch_id}:{execution.attempt} does not "
                f"match batch {batch.batch_id}:{batch.attempt}"
            )
        if execution.backend_epoch != self.backend.epoch:
            batch.status = BatchStatus.FENCED
            batch.failure_code = FailureCode.FENCED
            self.batches.put(
                batch.batch_id, batch, size=batch.estimated_bytes
            )
            self.stale_callbacks_rejected += 1
            self.record(
                "batch.fenced",
                batch_id=batch.batch_id,
                stale_epoch=execution.backend_epoch,
                current_epoch=self.backend.epoch,
            )
            raise FencingError(
                f"stale backend epoch {execution.backend_epoch} cannot commit "
                f"to current epoch {self.backend.epoch}"
            )
        if batch.status == BatchStatus.COMMITTED:
            self.duplicate_batch_replays += 1
            return

        self.backend.commit_appends(batch, execution)
        batch.result_by_uid = dict(execution.outputs)
        batch.status = BatchStatus.COMMITTED
        batch.committed_at_ms = self.clock.now()
        self.batches.put(
            batch.batch_id, batch, size=batch.estimated_bytes
        )

        for member in batch.members:
            record = self.requests.get(member.request_uid)
            if record is None:
                continue
            output = execution.outputs[member.request_uid]
            self._settle_success(record, output)
        self.record(
            "batch.committed",
            batch_id=batch.batch_id,
            model_id=batch.model_id,
            member_count=len(batch.members),
            backend_epoch=execution.backend_epoch,
            duration_ms=execution.duration_ms,
        )

    def accept_backend_callback(
        self, execution: BackendExecution
    ) -> bool:
        batch = self.batches.get(execution.batch_id)
        if batch is None:
            raise KeyError(f"unknown batch {execution.batch_id}")
        if batch.status == BatchStatus.COMMITTED:
            self.stale_callbacks_rejected += 1
            self.record(
                "callback.rejected_duplicate",
                batch_id=execution.batch_id,
                backend_epoch=execution.backend_epoch,
            )
            return False
        self._commit_execution(batch, execution)
        return True

    def retry_batch(self, batch_id: str) -> BatchRetryOutcome:
        batch = self.batches.get(batch_id)
        if batch is None:
            raise KeyError(f"unknown batch {batch_id}")
        if batch.status == BatchStatus.COMMITTED:
            self.duplicate_batch_replays += 1
            self.record("batch.replay_cached", batch_id=batch_id)
            return BatchRetryOutcome(
                batch_id=batch_id,
                executed=False,
                cached=True,
                status=batch.status,
                outputs=dict(batch.result_by_uid),
                attempt=batch.attempt,
            )

        batch.retry_count += 1
        batch.attempt += 1
        batch.status = BatchStatus.PREPARED
        batch.failure_code = None
        for member in batch.members:
            record = self.requests.get(member.request_uid)
            if record is not None and not record.is_terminal:
                record.state = RequestState.BATCHED
                record.batch_id = batch_id
                record.attempts += 1
        self.batches.put(batch.batch_id, batch, size=batch.estimated_bytes)
        self.record(
            "batch.retry",
            batch_id=batch_id,
            attempt=batch.attempt,
            retry_count=batch.retry_count,
        )
        self._dispatch_batch(batch)
        return BatchRetryOutcome(
            batch_id=batch_id,
            executed=True,
            cached=False,
            status=batch.status,
            outputs=dict(batch.result_by_uid),
            attempt=batch.attempt,
        )

    def restart_backend(self, advance_ms: float = 5.0) -> int:
        old_epoch = self.backend.epoch
        new_epoch = self.backend.restart(advance_ms=advance_ms)
        self.backend_restarts += 1
        self.record(
            "backend.restarted",
            old_epoch=old_epoch,
            new_epoch=new_epoch,
            advance_ms=advance_ms,
        )
        return new_epoch

    def recover_after_restart(self) -> Dict[str, List[str]]:
        retried: List[str] = []
        cached: List[str] = []
        for batch in list(self.batches.values()):
            outcome = self.retry_batch(batch.batch_id)
            if outcome.cached:
                cached.append(batch.batch_id)
            else:
                retried.append(batch.batch_id)
        self.record(
            "recovery.complete", retried=len(retried), cached=len(cached)
        )
        return {"retried": retried, "cached": cached}

    def switch_model(self, model_id: str) -> Dict[str, Any]:
        duration_ms = self.backend.switch_model(model_id)
        self.switch_durations_ms.append(duration_ms)
        ok = duration_ms <= self.limits.switch_limit_ms
        self.record(
            "model.switched",
            model_id=model_id,
            duration_ms=duration_ms,
            ok=ok,
        )
        return {
            "model_id": model_id,
            "duration_ms": duration_ms,
            "limit_ms": self.limits.switch_limit_ms,
            "ok": ok,
        }

    def peek_client(self, client_id: str) -> List[ResponseEnvelope]:
        return self.responses.peek_client(client_id)

    def receive_client(self, client_id: str) -> List[ResponseEnvelope]:
        return self.responses.receive_client(client_id)

    def drain_client(self, client_id: str) -> List[ResponseEnvelope]:
        return self.responses.drain_client(client_id)

    def drain_all_responses(self) -> List[ResponseEnvelope]:
        return self.responses.drain_all()

    def _settle_failure(
        self,
        record: RequestRecord,
        code: str,
        reason: str,
        now: float,
    ) -> Optional[ResponseEnvelope]:
        if record.is_terminal:
            self.stale_settlements_rejected += 1
            return self.responses.get(record.request_uid)
        if code == FailureCode.TIMEOUT:
            record.state = RequestState.TIMEOUT
        elif code == FailureCode.CANCELED:
            record.state = RequestState.CANCELED
        else:
            record.state = RequestState.FAILED
        record.failure_code = code
        record.completed_at_ms = now
        record.billed_units = 0
        envelope = ResponseEnvelope(
            request_uid=record.request_uid,
            request_id=record.spec.request_id,
            tenant_id=record.spec.tenant_id,
            client_id=record.spec.client_id,
            batch_id=record.batch_id,
            model_id=record.spec.model_id,
            status=record.state,
            created_at_ms=now,
            output=None,
            error_code=code,
        )
        self.responses.put(envelope)
        self.failed_count += 1
        self.failure_counts[code] = self.failure_counts.get(code, 0) + 1
        return envelope

    def _settle_success(
        self, record: RequestRecord, output: bytes
    ) -> bool:
        if record.is_terminal:
            self.stale_settlements_rejected += 1
            return False
        now = self.clock.now()
        record.state = RequestState.SUCCEEDED
        record.result = output
        record.completed_at_ms = now
        record.failure_code = None
        record.billed_units = 1
        envelope = ResponseEnvelope(
            request_uid=record.request_uid,
            request_id=record.spec.request_id,
            tenant_id=record.spec.tenant_id,
            client_id=record.spec.client_id,
            batch_id=record.batch_id,
            model_id=record.spec.model_id,
            status=RequestState.SUCCEEDED,
            created_at_ms=now,
            output=output,
            error_code=None,
        )
        self.responses.put(envelope)
        self.succeeded_count += 1
        return True

    def verify_invariants(self) -> Dict[str, Any]:
        violations: List[str] = []
        for batch in self.batches.values():
            if batch.status == BatchStatus.COMMITTED:
                if len({batch.model_id}) != 1:
                    violations.append(f"{batch.batch_id} has mixed model")
                if len({batch.input_config.compatibility_key}) != 1:
                    violations.append(f"{batch.batch_id} has mixed input config")
                for member in batch.members:
                    record = self.requests.get(member.request_uid)
                    if record is None:
                        violations.append(
                            f"{batch.batch_id}: missing {member.request_uid}"
                        )
                        continue
                    if record.spec.model_id != batch.model_id:
                        violations.append(f"{member.request_uid}: model mismatch")
                    if (
                        record.spec.input_config.compatibility_key
                        != batch.input_config.compatibility_key
                    ):
                        violations.append(
                            f"{member.request_uid}: config mismatch"
                        )
                    envelope = self.responses.get(member.request_uid)
                    if (
                        envelope is None
                        or envelope.status != RequestState.SUCCEEDED
                    ):
                        violations.append(
                            f"{member.request_uid}: missing success response"
                        )
                    if record.billed_units != 1:
                        violations.append(
                            f"{member.request_uid}: success not billed once"
                        )

        for uid, record in self.requests.items():
            envelope = self.responses.get(uid)
            if record.is_terminal and envelope is None:
                violations.append(f"{uid}: terminal request without response mapping")
            if record.state == RequestState.SUCCEEDED and record.billed_units != 1:
                violations.append(f"{uid}: invalid billing count")
            if record.state in (
                RequestState.CANCELED,
                RequestState.TIMEOUT,
            ) and record.billed_units != 0:
                violations.append(f"{uid}: canceled/timed-out request was billed")
            if envelope is not None:
                if envelope.tenant_id != record.spec.tenant_id:
                    violations.append(f"{uid}: tenant routing mismatch")
                if envelope.client_id != record.spec.client_id:
                    violations.append(f"{uid}: client routing mismatch")
                if envelope.request_id != record.spec.request_id:
                    violations.append(f"{uid}: request id routing mismatch")

        usage = self.usage()
        over_limit = [
            name
            for name, item in usage.items()
            if not item.get("within_limits", True)
        ]
        if over_limit:
            violations.append(
                "state over fixed limits: " + ", ".join(over_limit)
            )

        return {
            "ok": not violations,
            "violations": violations,
            "usage": usage,
        }
