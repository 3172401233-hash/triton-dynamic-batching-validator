"""Deterministic benchmark for queue latency, switch time and throughput."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

from .clock import VirtualClock
from .errors import CompatibilityError
from .limits import Limits
from .models import InputConfig, RequestSpec, RequestState, ensure_same_batch
from .server import DynamicBatchingServer


def percentile(values: List[float], percent: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(float(value) for value in values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * percent / 100.0
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def _build_specs(jobs: int) -> List[RequestSpec]:
    default_config = InputConfig(name="default", dtype="fp32", shape=(1, 8))
    vision_config = InputConfig(name="vision", dtype="fp16", shape=(1, 16))
    small_config = InputConfig(name="default", dtype="fp32", shape=(1, 4))
    pattern = [
        ("alpha:v1", default_config),
        ("alpha:v2", default_config),
        ("beta:v1", vision_config),
        ("gamma:v1", small_config),
    ]
    specs: List[RequestSpec] = []
    for index in range(jobs):
        model_id, config = pattern[index % len(pattern)]
        specs.append(
            RequestSpec(
                request_id=f"bench-{index:05d}",
                tenant_id=f"tenant-{index % 6}",
                client_id=f"client-{index % 9}",
                model_id=model_id,
                input_config=config,
                payload=f"payload-{index:06d}".encode("ascii"),
                timeout_ms=500.0,
            )
        )
    return specs


def run_workload(
    jobs: int = 120,
    chaos: bool = False,
    limits: Optional[Limits] = None,
    clock: Optional[VirtualClock] = None,
) -> Dict[str, Any]:
    limits = limits or Limits()
    clock = clock or VirtualClock(0.0)
    server = DynamicBatchingServer(limits=limits, clock=clock)
    specs = _build_specs(jobs)
    cancel_indices = {3, 17, 41}
    reorder_index = min(25, max(0, jobs // 3))
    mixed_index = min(35, max(0, jobs // 2))
    restart_index = min(70, max(1, jobs // 2))
    switch_index = min(100, max(1, jobs - 5))
    primary_handles = []
    first_arrival = clock.now()

    for index, spec in enumerate(specs):
        if index > 0:
            clock.advance(1.0)
        handle = server.submit(spec)
        primary_handles.append(handle)

        if chaos and index in cancel_indices:
            server.cancel(handle, reason="client_cancel")

        if chaos and index == reorder_index:
            server.reorder_queue()

        if chaos and index == mixed_index:
            mixed_a = RequestSpec(
                request_id="mixed-a", model_id="alpha:v1"
            )
            mixed_b = RequestSpec(
                request_id="mixed-b", model_id="alpha:v2"
            )
            try:
                ensure_same_batch([mixed_a, mixed_b])
            except CompatibilityError:
                server.mixed_batch_rejections += 1
            else:
                raise AssertionError("benchmark mixed-version check failed")

        server.tick()

        if chaos and index == restart_index:
            committed = [
                batch
                for batch in server.batches.values()
                if batch.status == "committed"
            ]
            if committed:
                server.restart_backend(advance_ms=1.0)
                server.recover_after_restart()

        if chaos and index == switch_index:
            server.switch_model("stable:v1")

    if chaos:
        timeout_handle = server.submit(
            RequestSpec(
                request_id="bench-timeout",
                tenant_id="tenant-timeout",
                client_id="client-timeout",
                model_id="gamma:v1",
                input_config=InputConfig(
                    name="default", dtype="fp32", shape=(1, 4)
                ),
                payload=b"timeout-payload",
                timeout_ms=2.0,
            )
        )
        clock.advance(3.0)
        server.tick()
        assert (
            server.requests.get(timeout_handle.request_uid).state
            == RequestState.TIMEOUT
        )

        for pair_index in range(2):
            reused_id = f"reused-request-{pair_index}"
            old_handle = server.submit(
                RequestSpec(
                    request_id=reused_id,
                    tenant_id="tenant-reuse-old",
                    client_id="client-reuse-old",
                    model_id="alpha:v1",
                    payload=b"reuse-old",
                )
            )
            server.tick(force=True)
            new_handle = server.submit(
                RequestSpec(
                    request_id=reused_id,
                    tenant_id="tenant-reuse-new",
                    client_id="client-reuse-new",
                    model_id="alpha:v2",
                    payload=b"reuse-new",
                )
            )
            server.tick(force=True)
            old_envelope = server.responses.get(old_handle.request_uid)
            new_envelope = server.responses.get(new_handle.request_uid)
            assert old_envelope.client_id == "client-reuse-old"
            assert new_envelope.client_id == "client-reuse-new"

    while server.queue_size:
        clock.advance(limits.batch_window_ms)
        server.tick()

    end_ms = clock.now()
    invariant = server.verify_invariants()
    server.drain_all_responses()

    primary_states = [
        server.requests.get(handle.request_uid).state
        for handle in primary_handles
    ]
    successful_primary = sum(
        state == RequestState.SUCCEEDED for state in primary_states
    )
    canceled_primary = sum(
        state == RequestState.CANCELED for state in primary_states
    )
    elapsed_ms = max(end_ms - first_arrival, 0.001)
    queue_samples = server.queue_wait_samples
    p95 = percentile(queue_samples, 95)

    return {
        "jobs": jobs,
        "chaos": chaos,
        "primary_submitted": len(primary_handles),
        "successful_primary": successful_primary,
        "canceled_primary": canceled_primary,
        "timeout_requests": server.timeout_count,
        "elapsed_ms": round(elapsed_ms, 3),
        "throughput_rps": round(successful_primary / (elapsed_ms / 1000.0), 3),
        "queue_wait_p50_ms": round(percentile(queue_samples, 50), 3),
        "queue_wait_p95_ms": round(p95, 3),
        "queue_wait_max_ms": round(max(queue_samples, default=0.0), 3),
        "queue_sample_count": len(queue_samples),
        "backend_executions": server.backend.execution_count,
        "output_appends": server.backend.append_count,
        "batch_replays_cached": server.duplicate_batch_replays,
        "backend_restarts": server.backend_restarts,
        "stale_callbacks_rejected": server.stale_callbacks_rejected,
        "mixed_version_attempts_rejected": server.mixed_batch_rejections,
        "switch_max_ms": round(
            max(server.switch_durations_ms, default=0.0), 3
        ),
        "memory_usage": invariant["usage"],
        "invariants_ok": invariant["ok"],
        "violations": invariant["violations"],
        "cancellation_records": len(server.cancellations),
        "batch_records": len(server.batches),
        "response_mappings_after_drain": len(server.responses),
    }


def run_benchmark(jobs: int = 120, limits: Optional[Limits] = None) -> Dict[str, Any]:
    limits = limits or Limits()
    baseline = run_workload(jobs=jobs, chaos=False, limits=limits)
    resilient = run_workload(jobs=jobs, chaos=True, limits=limits)
    baseline_rps = float(baseline["throughput_rps"])
    resilient_rps = float(resilient["throughput_rps"])
    throughput_ratio = (
        resilient_rps / baseline_rps if baseline_rps > 0 else 0.0
    )

    queue_p95_ok = (
        baseline["queue_wait_p95_ms"] <= limits.queue_p95_limit_ms
        and resilient["queue_wait_p95_ms"] <= limits.queue_p95_limit_ms
    )
    switch_ok = resilient["switch_max_ms"] <= limits.switch_limit_ms
    throughput_ok = throughput_ratio >= limits.throughput_ratio_limit
    memory_ok = all(
        item.get("within_limits", True)
        for item in resilient["memory_usage"].values()
    )
    invariants_ok = baseline["invariants_ok"] and resilient["invariants_ok"]
    ok = bool(
        queue_p95_ok
        and switch_ok
        and throughput_ok
        and memory_ok
        and invariants_ok
    )

    return {
        "ok": ok,
        "jobs": jobs,
        "limits": limits.to_dict(),
        "baseline": baseline,
        "resilient": resilient,
        "throughput_ratio": round(throughput_ratio, 4),
        "slo": {
            "queue_p95_limit_ms": limits.queue_p95_limit_ms,
            "baseline_queue_p95_ms": baseline["queue_wait_p95_ms"],
            "resilient_queue_p95_ms": resilient["queue_wait_p95_ms"],
            "queue_p95_ok": queue_p95_ok,
            "switch_limit_ms": limits.switch_limit_ms,
            "resilient_switch_max_ms": resilient["switch_max_ms"],
            "switch_ok": switch_ok,
            "throughput_ratio_limit": limits.throughput_ratio_limit,
            "throughput_ratio": round(throughput_ratio, 4),
            "throughput_ratio_ok": throughput_ok,
            "memory_limits_ok": memory_ok,
            "invariants_ok": invariants_ok,
        },
    }
