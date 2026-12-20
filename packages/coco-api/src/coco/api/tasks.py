"""Structured background-task contract.

Background commands started by tools are execution resources, not chat
messages.  A plugin that owns them provides :class:`BackgroundTasks`; the
runtime snapshots the current tasks and forwards lifecycle events to fronts.
The front never parses a ``task`` tool's text output to build the Tasks pane or
the attention inbox.
"""

from typing import Literal, Protocol

import msgspec

TaskId = str
TaskState = Literal["running", "exited", "failed", "stopped"]

#: Event kinds emitted by the task-providing plugin (the ``tools`` entry point
#: today).  Event.detail carries ``{"task": <TaskInfo as a mapping>}``; a
#: finished event additionally carries the final ``state`` through TaskInfo.
TASK_STARTED = "tools.task.started"
TASK_UPDATED = "tools.task.updated"
TASK_FINISHED = "tools.task.finished"
TASK_EVENT_KINDS = (TASK_STARTED, TASK_UPDATED, TASK_FINISHED)


class TaskInfo(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    """One background task visible to the runtime and its fronts."""

    id: TaskId
    command: str
    cwd: str = ""
    state: TaskState = "running"
    exit_code: int | None = None
    started_at: float = 0.0
    finished_at: float | None = None
    #: The session that started the task when the runtime can attribute it;
    #: empty for assembly-scoped jobs.
    session: str = ""


class BackgroundTasks(Protocol):
    """Capability provided by the plugin that owns background tasks.

    The runtime selects one implementation per assembly; a profile with no
    task provider reports no tasks.  All methods are synchronous and called on
    the runtime's loop thread.  ``logs`` returns the current output (full text
    when ``tail`` is ``None``, or at most the last ``tail`` lines), and
    ``stop`` asks the task to end, returning whether a live task was signalled.
    """

    def list(self) -> tuple[TaskInfo, ...]: ...

    def get(self, task_id: str) -> TaskInfo | None: ...

    def logs(self, task_id: str, tail: int | None = None) -> str: ...

    def stop(self, task_id: str) -> bool: ...
