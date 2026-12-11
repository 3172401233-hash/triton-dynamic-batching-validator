"""Scripted chaos scenarios that exercise the safety guarantees."""

from __future__ import annotations

from typing import Any, Callable, Dict, List

from .clock import VirtualClock
from .errors import CompatibilityError, FencingError
from .limits import Limits
from .models import (
    BatchStatus,
    InputConfig,
    RequestSpec,
    RequestState,
)
from .report import CheckResult
from .server import DynamicBatchingServer


def _check(name: str, summary: str, function: Callable[[], Dict[str, Any]]) -> CheckResult:
    try:
        details = function()
        return CheckResult(name=name, ok=True, summary=summary, details=details)
    except Exception as exc:  # report every scenario failure in the CLI JSON
        return CheckResult(
            name=name,
            ok=False,
            summary=f"{summary} failed: {exc}",
            details={"error_type": type(exc).__name__, "error": str(exc)},
        )


def check_request_id_reuse() -> Dict[str, Any]:
    clock = VirtualClock(0.0)
    server = DynamicBatchingServer(Limits(), clock)
    old_spec = RequestSpec(
        request_id="shared-request-id",
        tenant_id="tenant-old",
        client_id="client-old",
        model_id="alpha:v1",
        payload=b"old-tenant-payload",
    )
    old_handle = server.submit(old_spec)
    server.tick(force=True)
    old_envelopes = server.peek_client("client-old")
    assert len(old_envelopes) == 1, "old client must receive one response"
    old_envelope = old_envelopes[0]
    assert old_envelope.request_uid == old_handle.request_uid
    assert old_envelope.status == RequestState.SUCCEEDED
    assert old_envelope.output is not None

    new_spec = RequestSpec(
        request_id="shared-request-id",
        tenant_id="tenant-new",
        client_id="client-new",
        model_id="alpha:v2",
        payload=b"new-tenant-payload",
    )
    new_handle = server.submit(new_spec)
    server.tick(force=True)
    new_envelopes = server.peek_client("client-new")
    assert len(new_envelopes) == 1, "new client must receive its own response"
    new_envelope = new_envelopes[0]
    assert new_envelope.request_uid == new_handle.request_uid
    assert new_envelope.tenant_id == "tenant-new"
    assert new_envelope.client_id == "client-new"

    shared_id_envelopes = [
        envelope
        for envelope in server.responses.all()
        if envelope.request_id == "shared-request-id"
    ]
    assert len(shared_id_envelopes) == 2
    assert len({envelope.request_uid for envelope in shared_id_envelopes}) == 2
    assert server.peek_client("client-new")[0].request_uid != old_handle.request_uid
    assert server.peek_client("client-old")[0].request_uid == old_handle.request_uid

    # Redelivery of the old envelope must still be addressed to the old client.
    server.responses.put(old_envelope)
    assert all(
        envelope.request_uid != old_handle.request_uid
        for envelope in server.peek_client("client-new")
    )

    invariant = server.verify_invariants()
    assert invariant["ok"], invariant["violations"]
    server.drain_client("client-old")
    server.drain_client("client-new")
    return {
        "shared_request_id": "shared-request-id",
        "old_request_uid": old_handle.request_uid,
        "new_request_uid": new_handle.request_uid,
        "cross_tenant_delivery": False,
        "invariant_violations": invariant["violations"],
    }


def check_batch_model_compatibility() -> Dict[str, Any]:
    server = DynamicBatchingServer(Limits(), VirtualClock(0.0))
    default_config = InputConfig(name="default", dtype="fp32", shape=(1, 8))
    vision_config = InputConfig(name="vision", dtype="fp16", shape=(1, 16))
    specs = [
        RequestSpec(
            request_id="alpha-v1", model_id="alpha:v1", input_config=default_config
        ),
        RequestSpec(
            request_id="alpha-v2", model_id="alpha:v2", input_config=default_config
        ),
        RequestSpec(
            request_id="beta-vision", model_id="beta:v1", input_config=vision_config
        ),
    ]
    handles = [server.submit(spec) for spec in specs]
    batch_ids = server.tick(force=True)
    assert len(batch_ids) == 3, batch_ids

    batches = [server.batches.get(batch_id) for batch_id in batch_ids]
    assert all(batch is not None for batch in batches)
    for batch in batches:
        assert batch.status == BatchStatus.COMMITTED
        assert len({batch.model_id}) == 1
        assert len({batch.input_config.compatibility_key}) == 1
        for member in batch.members:
            record = server.requests.get(member.request_uid)
            assert record.spec.model_id == batch.model_id
            assert (
                record.spec.input_config.compatibility_key
                == batch.input_config.compatibility_key
            )

    try:
        from .models import ensure_same_batch

        ensure_same_batch([specs[0], specs[1]])
    except CompatibilityError:
        pass
    else:
        raise AssertionError("mixed model versions were accepted")

    try:
        from .models import ensure_same_batch

        ensure_same_batch([specs[0], specs[2]])
    except CompatibilityError:
        pass
    else:
        raise AssertionError("mixed input configurations were accepted")

    invariant = server.verify_invariants()
    assert invariant["ok"], invariant["violations"]
    return {
        "batch_count": len(batches),
        "batch_models": [batch.model_id for batch in batches],
        "mixed_version_rejected": True,
        "mixed_config_rejected": True,
        "invariant_violations": invariant["violations"],
    }


def check_cancellation_and_timeout() -> Dict[str, Any]:
    queued_server = DynamicBatchingServer(Limits(), VirtualClock(0.0))
    canceled_handle = queued_server.submit(
        RequestSpec(request_id="cancel-queued", timeout_ms=1000.0)
    )
    assert queued_server.cancel(canceled_handle)
    canceled_record = queued_server.requests.get(canceled_handle.request_uid)
    assert canceled_record.state == RequestState.CANCELED
    assert canceled_record.billed_units == 0
    assert queued_server.queue_size == 0
    canceled_envelope = queued_server.peek_client("client-a")[0]
    assert canceled_envelope.error_code == "client_canceled"
    assert queued_server.backend.execution_count == 0
    assert queued_server.backend.append_count == 0
    assert len(queued_server.cancellations) == 1

    timeout_clock = VirtualClock(0.0)
    timeout_server = DynamicBatchingServer(Limits(), timeout_clock)
    timeout_handle = timeout_server.submit(
        RequestSpec(request_id="timeout-queued", timeout_ms=5.0)
    )
    timeout_clock.advance(10.0)
    formed = timeout_server.tick()
    assert formed == []
    timeout_record = timeout_server.requests.get(timeout_handle.request_uid)
    assert timeout_record.state == RequestState.TIMEOUT
    assert timeout_record.billed_units == 0
    timeout_envelope = timeout_server.peek_client("client-a")[0]
    assert timeout_envelope.error_code == "timeout"
    assert timeout_server.backend.execution_count == 0

    race_server = DynamicBatchingServer(Limits(), VirtualClock(0.0))
    first = race_server.submit(
        RequestSpec(request_id="race-first", payload=b"first")
    )
    second = race_server.submit(
        RequestSpec(request_id="race-second", payload=b"second")
    )
    batch = race_server._form_batch(force=True)
    assert batch is not None and len(batch.members) == 2
    assert race_server.cancel(first)
    assert len(batch.members) == 1
    race_server._dispatch_batch(batch)
    first_record = race_server.requests.get(first.request_uid)
    second_record = race_server.requests.get(second.request_uid)
    assert first_record.state == RequestState.CANCELED
    assert first_record.billed_units == 0
    assert second_record.state == RequestState.SUCCEEDED
    assert second_record.billed_units == 1
    assert race_server.backend.execution_count == 1
    assert race_server.backend.append_count == 1
    invariant = race_server.verify_invariants()
    assert invariant["ok"], invariant["violations"]

    return {
        "queued_cancel_executions": 0,
        "timeout_executions": 0,
        "batched_cancel_removed": True,
        "remaining_member_succeeded": True,
        "canceled_billed": 0,
        "invariant_violations": invariant["violations"],
    }


def check_retry_and_restart_idempotency() -> Dict[str, Any]:
    server = DynamicBatchingServer(Limits(), VirtualClock(0.0))
    handle = server.submit(
        RequestSpec(request_id="retry-stable", payload=b"same-batch")
    )
    batch_ids = server.tick(force=True)
    batch_id = batch_ids[0]
    batch = server.batches.get(batch_id)
    before_executions = server.backend.execution_count
    before_appends = server.backend.append_count
    before_output = dict(batch.result_by_uid)

    retry_outcome = server.retry_batch(batch_id)
    assert retry_outcome.cached is True
    assert retry_outcome.executed is False
    assert server.backend.execution_count == before_executions
    assert server.backend.append_count == before_appends

    epoch = server.restart_backend(advance_ms=2.0)
    assert epoch == 2
    recovery = server.recover_after_restart()
    assert recovery["cached"] == [batch_id]
    assert recovery["retried"] == []
    assert server.backend.execution_count == before_executions
    assert server.backend.append_count == before_appends

    server.retry_batch(batch_id)
    assert server.backend.execution_count == before_executions
    assert server.backend.append_count == before_appends
    envelope = server.responses.get(handle.request_uid)
    assert envelope is not None and envelope.output == before_output[handle.request_uid]
    assert len(server.responses) == 1
    invariant = server.verify_invariants()
    assert invariant["ok"], invariant["violations"]
    return {
        "batch_id": batch_id,
        "backend_executions_after_replay": server.backend.execution_count,
        "append_count_after_replay": server.backend.append_count,
        "duplicate_replays": server.duplicate_batch_replays,
        "restart_epoch": epoch,
        "invariant_violations": invariant["violations"],
    }


def check_restart_fencing() -> Dict[str, Any]:
    clock = VirtualClock(0.0)
    server = DynamicBatchingServer(Limits(), clock)
    spec = RequestSpec(
        request_id="fence-request",
        tenant_id="tenant-fence",
        client_id="client-fence",
        payload=b"fence-payload",
    )
    handle = server.submit(spec)
    batch = server._form_batch(force=True)
    assert batch is not None
    old_execution = server.backend.execute(batch)
    assert old_execution.backend_epoch == 1
    old_execution.outputs[handle.request_uid] = b"STALE-OVERWRITE-ATTEMPT"

    new_epoch = server.restart_backend(advance_ms=10.0)
    assert new_epoch == 2
    fenced = False
    try:
        server.accept_backend_callback(old_execution)
    except FencingError:
        fenced = True
    assert fenced, "stale epoch result was committed"
    fenced_batch = server.batches.get(batch.batch_id)
    assert fenced_batch.status == BatchStatus.FENCED

    retry = server.retry_batch(batch.batch_id)
    assert retry.executed is True
    assert retry.status == BatchStatus.COMMITTED
    envelope = server.responses.get(handle.request_uid)
    assert envelope is not None
    assert envelope.status == RequestState.SUCCEEDED
    assert envelope.output != b"STALE-OVERWRITE-ATTEMPT"
    assert server.accept_backend_callback(old_execution) is False
    assert server.stale_callbacks_rejected >= 2
    invariant = server.verify_invariants()
    assert invariant["ok"], invariant["violations"]
    return {
        "old_epoch": 1,
        "new_epoch": new_epoch,
        "stale_callback_fenced": True,
        "new_attempt_committed": True,
        "stale_overwrite_prevented": True,
        "stale_callbacks_rejected": server.stale_callbacks_rejected,
        "invariant_violations": invariant["violations"],
    }


def check_model_switch_and_stable_output() -> Dict[str, Any]:
    server = DynamicBatchingServer(Limits(), VirtualClock(0.0))
    stable_config = InputConfig(
        name="stable", dtype="fp32", shape=(1, 32)
    )
    spec = RequestSpec(
        request_id="stable-request",
        model_id="stable:v1",
        input_config=stable_config,
        payload=b"stable-input",
    )
    first = server.submit(spec)
    server.tick(force=True)
    before_switch = server.responses.get(first.request_uid).output

    switch_to_v2 = server.switch_model("alpha:v2")
    switch_back = server.switch_model("alpha:v1")
    assert switch_to_v2["ok"] and switch_back["ok"]
    assert max(server.switch_durations_ms) <= Limits().switch_limit_ms

    after_switch = server.submit(spec)
    server.tick(force=True)
    after_switch_output = server.responses.get(after_switch.request_uid).output
    assert after_switch_output == before_switch

    server.restart_backend(advance_ms=1.0)
    after_restart = server.submit(spec)
    server.tick(force=True)
    after_restart_output = server.responses.get(after_restart.request_uid).output
    assert after_restart_output == before_switch

    invariant = server.verify_invariants()
    assert invariant["ok"], invariant["violations"]
    return {
        "switch_durations_ms": server.switch_durations_ms,
        "switch_limit_ms": Limits().switch_limit_ms,
        "unaffected_model_output_stable": True,
        "restart_output_stable": True,
        "invariant_violations": invariant["violations"],
    }


def run_all_scenarios() -> List[CheckResult]:
    return [
        _check(
            "request_id_tenant_isolation",
            "Reused request IDs stay scoped by tenant and client",
            check_request_id_reuse,
        ),
        _check(
            "single_model_version_per_batch",
            "Every batch has one explicit model version and input config",
            check_batch_model_compatibility,
        ),
        _check(
            "cancellation_timeout_no_delivery_or_billing",
            "Canceled and timed-out requests settle explicitly without inference billing",
            check_cancellation_and_timeout,
        ),
        _check(
            "batch_retry_idempotency",
            "Committed batch retries and post-restart recovery use cached output",
            check_retry_and_restart_idempotency,
        ),
        _check(
            "backend_restart_fencing",
            "Stale backend results cannot overwrite a new generation",
            check_restart_fencing,
        ),
        _check(
            "switch_slo_and_unaffected_models",
            "Model switches stay below 3 seconds and stable model output is unchanged",
            check_model_switch_and_stable_output,
        ),
    ]
