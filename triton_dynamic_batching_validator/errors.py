"""Exception types used by the deterministic validator."""


class ValidatorError(Exception):
    """Base class for validator and orchestration errors."""


class CapacityExceeded(ValidatorError):
    """A bounded registry or queue has reached its hard limit."""


class CompatibilityError(ValidatorError):
    """A batch contains different model versions or input configurations."""


class UnknownModelError(ValidatorError):
    """The requested model version is not registered with the backend."""


class FencingError(ValidatorError):
    """A delayed or stale backend attempt cannot commit."""
