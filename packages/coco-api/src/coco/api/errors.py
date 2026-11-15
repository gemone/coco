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


class BusOverflow(CocoError):
    """A bus bound was hit: a mailbox filled, the intake filled, or a cascade ran on.

    The bus stays poisoned afterwards: every later ``emit`` raises again. It is
    not recoverable in place.
    """


class BusClosed(CocoError):
    """The bus is not running; start it with ``async with``."""

    def __init__(self, msg: str = "the bus is not running; use `async with EventBus()`") -> None:
        super().__init__(msg)


class ProviderError(CocoError):
    """A provider call failed: missing credentials, an HTTP error, or a
    response that does not match the contract. Names the provider -- the
    message starts with the implementation name."""


class QuotaExceeded(ProviderError):
    """The provider refused the call for quota or rate limiting (HTTP 429).

    A distinct type because a turn cannot recover from it: there is nothing to
    retry and no corrective call that would pass. Adapters raise it instead of
    the generic ``ProviderError`` so the loop can abort the turn and name the
    failure's category. Unchanged from its parent: it stays a
    ``ProviderError`` for every caller that only handles the broader type.
    """

