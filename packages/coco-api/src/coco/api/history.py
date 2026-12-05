"""The prompt-history contract.

History is its own plugin: it manages each session's input ring -- the lines
``ctrl+p``/``ctrl+n`` walk -- while the sessions store manages the conversation
itself. The front is only a consumer: the drive probes ``PromptHistory`` with
``try_select`` and hands the front adapters over the protocol's two calls. With
no history plugin in the assembly, the front keeps the ring for its own process
and nothing persists.
"""

from typing import Protocol


class PromptHistory(Protocol):
    """One session's input ring, keyed by the active session's id.

    The active session is the one whose lifecycle the plugin saw on the bus
    most recently; with no session events at all (no sessions plugin, an
    ephemeral run) the ring stays process-local and never persists.
    """

    def current(self) -> list[str]:
        """The active session's ring, oldest first; empty when none is stored."""
        ...

    def append(self, line: str) -> None:
        """Add one submitted line to the active session's ring.

        Adjacent duplicates collapse; persistence is best-effort -- a write
        that cannot land never disturbs the submission.
        """
        ...
