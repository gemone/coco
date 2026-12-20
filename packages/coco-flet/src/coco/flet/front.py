"""The Flet UI plugin: Gate / Console / PanelFront over the shared kernel."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import ClassVar

from coco.agent.front import FrontHost, FrontMode, event_actions
from coco.agent.uiconfig import status_layout
from coco.api import PromptHistory
from coco.api.context import Context
from coco.api.models import Event
from coco.flet import keys as gui_keys
from coco.flet.session import FletSession, current_session


class FletUI(FrontHost):
    """The ``coco gui`` front: a Flet desktop host on the shared front kernel."""

    front: ClassVar[FrontMode] = "gui"
    interactive = True

    def __init__(self) -> None:
        super().__init__()
        self._session: FletSession = current_session()
        self._session_id = ""
        self._status: tuple[tuple[str, ...], tuple[str, ...]] = (("model", "review"), ("ctx", "tok", "state"))

    def _always_session(self) -> str:
        return self._session_id

    async def _start(self, ctx: Context) -> None:
        session = self._session
        bridge = session.bridge
        app = session.app
        self._bridge = bridge
        self._app = app
        await bridge.start()
        bridge.ask_ui = self._ask_ui
        front = self._front(ctx)
        plugin = ctx.try_select(PromptHistory)
        left, right, status_problems = status_layout()
        chords, key_problems = gui_keys.load()
        action_keys = gui_keys.key_hints(chords)
        self._status = (left, right)
        notices = (*status_problems, *key_problems)
        configure = partial(
            app.configure,
            labels=front.labels,
            selection=front.selection,
            open_panel=front.open_panel,
            commands=self._commands(ctx),
            notice=front.notice or front.error,
            history_of=plugin.current if plugin is not None else None,
            on_history=plugin.append if plugin is not None else None,
            status=self._status,
            action_keys=action_keys,
            notices=notices,
        )
        self._post_to_app(configure)
        self._on_app_ready()
        ctx.task(self._serve(ctx, bridge, app))
        ctx.on_shutdown(self._stop)

    def _post_to_app(self, method: Callable[..., None], *args: object) -> None:
        self._session.schedule(method, *args)

    def _stop(self) -> None:
        session = self._session
        if self._bridge is not None and not self._bridge.closed():
            self._bridge.close()
        if self._app is not None:
            session.schedule(self._app.request_close)

    async def _on_event(self, event: Event) -> None:
        candidate = (event.detail or {}).get("session")
        if isinstance(candidate, str) and candidate:
            self._session_id = candidate
        # Flet shares the TUI's event-to-view mapping; the host methods have
        # the same names.
        for name, args in event_actions(event, self._tool_view_of):
            self._to_app(getattr(self._app, name), *args)


__all__ = ["FletUI"]
