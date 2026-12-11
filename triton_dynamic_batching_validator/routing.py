"""Client-scoped response mapping and mailboxes."""

from __future__ import annotations

from typing import Dict, List, Optional

from .limits import BoundedRegistry, Limits, Usage
from .models import ResponseEnvelope


class ResponseRegistry:
    """Maps server correlation IDs to envelopes.

    The key is the server-assigned request UID, never the bare user-supplied
    request ID.  Consequently, a request ID reused by another tenant cannot
    address an old response.
    """

    def __init__(self, limits: Limits):
        self._store = BoundedRegistry(
            "response-mapping",
            limits.max_response_mappings,
            4 * 1024 * 1024,
        )
        self._mailbox_counts: Dict[str, int] = {}
        self.max_client_mailbox_entries = limits.max_client_mailbox_entries

    def put(self, envelope: ResponseEnvelope) -> None:
        self._store.put(
            envelope.request_uid,
            envelope,
            size=envelope.estimated_bytes,
        )

    def get(self, request_uid: str) -> Optional[ResponseEnvelope]:
        return self._store.get(request_uid)

    def all(self) -> List[ResponseEnvelope]:
        return list(self._store.values())

    def pending_for_client(self, client_id: str) -> List[ResponseEnvelope]:
        return [
            envelope
            for envelope in self._store.values()
            if envelope.client_id == client_id and not envelope.delivered
        ]

    def peek_client(self, client_id: str) -> List[ResponseEnvelope]:
        return self.pending_for_client(client_id)

    def mark_delivered(self, request_uid: str) -> bool:
        envelope = self._store.get(request_uid)
        if envelope is None:
            return False
        envelope.delivered = True
        return True

    def acknowledge(self, request_uid: str) -> bool:
        return self._store.discard(request_uid)

    def receive_client(self, client_id: str) -> List[ResponseEnvelope]:
        envelopes = self.pending_for_client(client_id)
        for envelope in envelopes:
            envelope.delivered = True
        return envelopes

    def drain_client(self, client_id: str) -> List[ResponseEnvelope]:
        envelopes = self.pending_for_client(client_id)
        for envelope in envelopes:
            self._store.discard(envelope.request_uid)
        return envelopes

    def drain_all(self) -> List[ResponseEnvelope]:
        envelopes = list(self._store.values())
        self._store.clear()
        return envelopes

    def usage(self) -> Usage:
        return self._store.usage()

    def __len__(self) -> int:
        return len(self._store)
