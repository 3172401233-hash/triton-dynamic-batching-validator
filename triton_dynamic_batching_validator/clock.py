"""Deterministic clock used by the simulated serving timeline."""


class VirtualClock:
    """A monotonic millisecond clock that tests and benchmarks can advance."""

    __slots__ = ("now_ms",)

    def __init__(self, start_ms=0.0):
        self.now_ms = float(start_ms)

    def now(self):
        return self.now_ms

    def advance(self, milliseconds):
        milliseconds = float(milliseconds)
        if milliseconds < 0:
            raise ValueError("clock cannot move backwards")
        self.now_ms += milliseconds
        return self.now_ms

    def advance_to(self, milliseconds):
        milliseconds = float(milliseconds)
        if milliseconds < self.now_ms:
            return self.now_ms
        self.now_ms = milliseconds
        return self.now_ms
