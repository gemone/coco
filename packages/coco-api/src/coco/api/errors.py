"""Error types.

All startup and resolution failures descend from ``CocoError``, so a driver can
report them in one place. A plugin can hit ``CapabilityNotFound``,
``ContractViolation``, ``ConfigError``, ``BusOverflow`` and ``BusClosed`` at
runtime; the rest surface while assembling -- ``PluginSetupError`` during a
plugin's own setup, the others before any setup runs.

Messages are English; localized text is a plugin concern, not something the core
carries.
"""


class CocoError(Exception):
    """Base class for every coco error."""


class ConfigError(CocoError):
    """Config syntax problem or a value that failed validation."""


class DiscoveryError(CocoError):
    """Discovery or profile resolution failed.

    Covers: a plugin that could not be loaded, two distributions claiming one
    name, a profile naming a plugin that was not discovered, and a profile that
    does not exist. The first two happen at discovery time; the last two when a
    profile is solved.
    """


class DependencyMissing(CocoError):
    """A hard requirement has no provider in this profile."""


class DependencyCycle(CocoError):
    """Requirements form a cycle, so no setup order exists."""


class CapabilityNotFound(CocoError):
    """A named implementation does not exist, or none was selected."""


class ContractViolation(CocoError):
    """A registration broke the plugin contract: an undeclared implementation, a
    duplicate name, a hook nobody declared, or the same plugin listed twice."""


class PluginSetupError(CocoError):
    """A plugin failed during setup. Names the plugin and the cause.

    The original exception is chained, so ``__cause__`` is where to look when the
    failure is one this class does not distinguish.
    """


class ResourceNotFound(CocoError):
    """A resource instance does not exist in the addressed kind/namespace."""


class ResourceConflict(CocoError):
    """An optimistic-concurrency check failed: the resource version moved."""


class ResourceValidationError(CocoError):
    """A resource spec, status, action argument or declaration is invalid."""


class ResourceCursorExpired(CocoError):
    """A watch cursor predates the retained resource history.

    Events after the cursor can no longer be replayed exactly (deletions in
    particular are not recoverable from live rows), so the caller must re-list
    the resource snapshot and resume watching from its version.
    """


class ActionRejected(CocoError):
    """A controller refused an action; the message becomes IntentReply.error."""


class MigrationError(CocoError):
    """A resource migration could not be applied or validated."""


class BusOverflow(CocoError):
    """A bus bound was hit: a mailbox filled, the intake filled, or a cascade ran on.

    The bus stays poisoned afterwards: every later ``emit`` raises again. It is
    not recoverable in place.
    """


class BusClosed(CocoError):
    """The bus is not running; start it with ``async with``."""

    def __init__(self, msg: str = "the bus is not running; use `async with EventBus()`") -> None:
        super().__init__(msg)


#: Normalized reasons a provider failure carries. The adapter maps the
#: provider's HTTP status onto these; the core and the event bus match the
#: contract, never the message text.
RATE_LIMITED = "rate_limited"  # HTTP 429: quota spent or rate limited
BILLING = "billing"            # HTTP 402: payment required / no balance
AUTH = "auth"                  # HTTP 401/403
SERVER = "server"              # HTTP 5xx
CONTEXT_OVERFLOW = "context_overflow"  # the prompt exceeds the model's context limit


class ProviderError(CocoError):
    """A provider call failed: missing credentials, an HTTP error, or a
    response that does not match the contract. Names the provider -- the
    message starts with the implementation name.

    ``status`` is the provider's HTTP status code when the SDK exposed one,
    and ``reason`` is its normalized category (``rate_limited``, ``auth``,
    ``server``, ``context_overflow``, or ``None``). A ``rate_limited`` failure
    cannot be retried into succeeding: the loop aborts the turn on it. A
    ``context_overflow`` failure is the prompt exceeding the model's context
    limit: the loop may fold the conversation once and retry the call.
    """

    def __init__(
        self, message: str, *, status: int | None = None, reason: str | None = None
    ) -> None:
        super().__init__(message)
        self.status = status
        self.reason = reason

