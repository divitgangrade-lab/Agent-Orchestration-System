"""Small exception set shared by the core service and its adapters."""


class ApplicationError(Exception):
    """Base class for expected, user-visible errors."""


class NotFoundError(ApplicationError):
    pass


class ConflictError(ApplicationError):
    pass


class DispatchError(ApplicationError):
    """The background worker could not be given new work."""


class ServiceUnavailableError(ApplicationError):
    """A dependency needed for this request is not reachable."""


class ConfigurationError(ApplicationError):
    pass


class TransientRunError(ApplicationError):
    """A run step failed in a way that a Celery retry may fix."""


class RunStateError(ApplicationError):
    """The run is not in a state that allows the requested action."""
