"""Fixed memory and performance limits for all orchestration state."""

from __future__ import annotations

from dataclasses import dataclass
from collections import deque
from typing import Any, Dict, Iterator, Optional, Tuple

from .errors import CapacityExceeded


def estimate_bytes(value: Any) -> int:
    """Best-effort deterministic byte estimate for a stored object."""
    if value is None:
        return 0
    if isinstance(value, (bytes, bytearray, memoryview)):
        return len(value)
    if isinstance(value, str):
        return len(value.encode("utf-8"))
    if isinstance(value, bool):
        return 8
    if isinstance(value, (int, float)):
        return 16
    estimated = getattr(value, "estimated_bytes", None)
    if isinstance(estimated, int):
        return max(0, estimated)
    if isinstance(value, dict):
        total = 64 * len(value)
        for key, item in value.items():
            total += estimate_bytes(key) + estimate_bytes(item)
        return total
    if isinstance(value, (list, tuple, set, frozenset, deque)):
        total = 64 * len(value)
        for item in value:
            total += estimate_bytes(item)
        return total
    return len(repr(value).encode("utf-8"))


@dataclass(frozen=True)
class Limits:
    """Hard caps.  The defaults are deliberately small for a deterministic
    validator workload while remaining large enough for the benchmark."""

    max_queue_requests: int = 256
    max_queue_bytes: int = 2 * 1024 * 1024
    max_request_records: int = 1024
    max_batch_records: int = 128
    max_cancellation_records: int = 512
    max_response_mappings: int = 512
    max_backend_states: int = 32
    max_backend_state_bytes: int = 4 * 1024 * 1024
    max_events: int = 1000
    max_client_mailbox_entries: int = 512

    batch_window_ms: float = 5.0
    max_batch_size: int = 16
    queue_p95_limit_ms: float = 25.0
    switch_limit_ms: float = 3000.0
    throughput_ratio_limit: float = 0.75

    def to_dict(self) -> Dict[str, Any]:
        return dict(self.__dict__)

    @classmethod
    def tiny(cls, **overrides: Any) -> "Limits":
        values = dict(
            max_queue_requests=4,
            max_queue_bytes=4096,
            max_request_records=8,
            max_batch_records=4,
            max_cancellation_records=4,
            max_response_mappings=8,
            max_backend_states=8,
            max_backend_state_bytes=65536,
            max_events=16,
            max_client_mailbox_entries=8,
        )
        values.update(overrides)
        return cls(**values)


@dataclass(frozen=True)
class Usage:
    name: str
    entries: int
    bytes: int
    max_entries: int
    max_bytes: int

    @property
    def within_limits(self) -> bool:
        return self.entries <= self.max_entries and self.bytes <= self.max_bytes

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "entries": self.entries,
            "bytes": self.bytes,
            "max_entries": self.max_entries,
            "max_bytes": self.max_bytes,
            "within_limits": self.within_limits,
        }


class BoundedRegistry:
    """Key/value store with both entry-count and estimated-byte caps."""

    def __init__(self, name: str, max_entries: int, max_bytes: int):
        if max_entries <= 0 or max_bytes <= 0:
            raise ValueError("bounded registry limits must be positive")
        self.name = name
        self.max_entries = int(max_entries)
        self.max_bytes = int(max_bytes)
        self._items: Dict[Any, Any] = {}
        self._sizes: Dict[Any, int] = {}
        self._total_bytes = 0

    def __len__(self) -> int:
        return len(self._items)

    def __contains__(self, key: Any) -> bool:
        return key in self._items

    def get(self, key: Any, default: Any = None) -> Any:
        return self._items.get(key, default)

    def keys(self) -> Iterator[Any]:
        return iter(self._items.keys())

    def values(self) -> Iterator[Any]:
        return iter(self._items.values())

    def items(self) -> Iterator[Tuple[Any, Any]]:
        return iter(self._items.items())

    def put(self, key: Any, value: Any, size: Optional[int] = None) -> None:
        item_size = estimate_bytes(value) if size is None else int(size)
        if item_size > self.max_bytes:
            raise CapacityExceeded(
                f"{self.name}: single record needs {item_size} bytes, "
                f"limit is {self.max_bytes}"
            )
        if key in self._items:
            self._total_bytes -= self._sizes[key]
            self._items[key] = value
            self._sizes[key] = item_size
            self._total_bytes += item_size
            return
        if len(self._items) >= self.max_entries:
            raise CapacityExceeded(
                f"{self.name}: entry limit {self.max_entries} reached"
            )
        if self._total_bytes + item_size > self.max_bytes:
            raise CapacityExceeded(
                f"{self.name}: byte limit {self.max_bytes} reached "
                f"(used {self._total_bytes}, requested {item_size})"
            )
        self._items[key] = value
        self._sizes[key] = item_size
        self._total_bytes += item_size

    def discard(self, key: Any) -> bool:
        if key not in self._items:
            return False
        self._total_bytes -= self._sizes.pop(key)
        del self._items[key]
        return True

    def clear(self) -> None:
        self._items.clear()
        self._sizes.clear()
        self._total_bytes = 0

    def usage(self) -> Usage:
        return Usage(
            name=self.name,
            entries=len(self._items),
            bytes=self._total_bytes,
            max_entries=self.max_entries,
            max_bytes=self.max_bytes,
        )


class BoundedQueue:
    """Ordered request queue with count and byte caps and stable reorder."""

    def __init__(self, name: str, max_items: int, max_bytes: int):
        self.name = name
        self.max_items = int(max_items)
        self.max_bytes = int(max_bytes)
        self._items = []
        self._sizes = []
        self._total_bytes = 0

    def __len__(self) -> int:
        return len(self._items)

    def items(self):
        return list(self._items)

    def enqueue(self, item: Any, size: Optional[int] = None) -> None:
        item_size = estimate_bytes(item) if size is None else int(size)
        if item_size > self.max_bytes:
            raise CapacityExceeded(
                f"{self.name}: queue item needs {item_size} bytes"
            )
        if len(self._items) >= self.max_items:
            raise CapacityExceeded(
                f"{self.name}: queue entry limit {self.max_items} reached"
            )
        if self._total_bytes + item_size > self.max_bytes:
            raise CapacityExceeded(
                f"{self.name}: queue byte limit {self.max_bytes} reached"
            )
        self._items.append(item)
        self._sizes.append(item_size)
        self._total_bytes += item_size

    def remove(self, item: Any) -> bool:
        try:
            index = self._items.index(item)
        except ValueError:
            return False
        self._total_bytes -= self._sizes.pop(index)
        self._items.pop(index)
        return True

    def remove_many(self, items) -> int:
        removed = 0
        for item in items:
            if self.remove(item):
                removed += 1
        return removed

    def remove_if(self, predicate) -> list:
        removed = []
        kept_items = []
        kept_sizes = []
        for item, size in zip(self._items, self._sizes):
            if predicate(item):
                removed.append(item)
                self._total_bytes -= size
            else:
                kept_items.append(item)
                kept_sizes.append(size)
        self._items = kept_items
        self._sizes = kept_sizes
        return removed

    def reorder(self, key) -> None:
        ordered = sorted(
            zip(self._items, self._sizes), key=lambda pair: key(pair[0])
        )
        self._items = [item for item, _ in ordered]
        self._sizes = [size for _, size in ordered]

    def usage(self) -> Usage:
        return Usage(
            name=self.name,
            entries=len(self._items),
            bytes=self._total_bytes,
            max_entries=self.max_items,
            max_bytes=self.max_bytes,
        )


class BoundedEventLog:
    """Ring buffer so audit events cannot grow without a fixed bound."""

    def __init__(self, max_events: int):
        self._events = deque(maxlen=int(max_events))

    def append(self, event: Dict[str, Any]) -> None:
        self._events.append(event)

    def events(self) -> list:
        return list(self._events)

    def __len__(self) -> int:
        return len(self._events)
