"""The display contracts: an extension point, not a capability.

A front's tool rail and its panels are many-contributors: any number of
plugins contribute views for the rail and panels for the front, and the host
resolves and renders them. That is an extension point (pluggy hookspec), not
a capability (``select`` picks one of many) -- the distinction
``coco.api.hooks`` documents. The contracts are data, the host renders, and
the display is never authoritative: the result text -- not the view -- is
what the model reads, what the ledger keeps and what an export carries.
"""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any, Literal, Protocol

from coco.api.context import Context
from coco.api.hooks import hookspec
from coco.api.plugin import Plugin


@dataclass(frozen=True, slots=True)
class ToolView:
    """One tool call as a front's rail shows it.

    Frozen and slotted, plain strings and numbers only, so a view crosses
    ``call_from_thread`` safely and the host keeps every color and formatting
    decision. Views are display-only and never authoritative: the result text
    -- not the view -- is what the model reads, what the ledger keeps and what
    an export carries.
    """

    #: The rail row's title: a path, a command line, a pattern.
    headline: str

    #: The right-aligned status -- ``exit 0``, ``created (3 lines, 13
    #: bytes)``; the host colors it by ``failed`` and appends the duration it
    #: formats once, from ``duration``.
    meta: str = ""

    #: The folded body; ``None`` folds the call's raw result.
    body: str | None = None

    #: The ✕ rail: the call did not succeed, whatever its result says.
    failed: bool = False

    #: The collapsed summary line; empty, the host falls back to counting the
    #: folded text's lines.
    detail: str = ""

    #: The call's wall time in seconds; ``None`` while it runs. The host
    #: formats it and appends it to ``meta``.
    duration: float | None = None

    #: The pygments lexer the folded body reads best in -- ``diff`` for a
    #: write's patch, ``text`` for command output. Empty lets the host infer
    #: from the tool or the body.
    syntax: str = ""


class UiSpec:
    """Extension point: how one tool call looks on a front's rail.

    The contract is composition, not any one renderer: implementations return
    one :class:`ToolView` or decline with ``None``. The relay -- first
    non-``None`` wins -- is the caller's loop: the front walks the
    implementations in the order pluggy delivers them, the same walk the drive
    runs over ``commands``. ``None`` declines: the call falls through to the
    next implementation and, when every implementation declines or none is
    registered, to the front's generic rail. An implementation that raises is
    fail-open by the caller's hand, not the hook's: the display layer must
    never stop a front, so the caller reports once and renders the generic
    rail. Views are display-only and never authoritative: the result text --
    not the view -- is what the model reads, what the ledger keeps and what an
    export carries.

    ``result=None`` is a call that is still running: a contributor may sketch
    the running row, and the hook fires again once the call settles.
    ``arguments`` is the call's parsed mapping, empty when the subscriber's
    clipped JSON does not parse. ``duration`` is the call's wall time in
    seconds, ``None`` while it runs.
    """

    @hookspec
    def tool_view(
        self,
        tool: str,
        arguments: Mapping[str, Any],
        result: str | None,
        duration: float | None,
    ) -> ToolView | None:
        # Return this plugin's view of the call, or None to decline.
        ...


@dataclass(frozen=True, slots=True)
class PanelOption:
    """One row of an options panel."""

    #: The text the row shows.
    label: str

    #: What ``submit`` receives when the row is chosen.
    value: str

    #: A second, dimmer line of context; empty hides it.
    hint: str = ""

    #: Marks the row as the active selection.
    current: bool = False


@dataclass(frozen=True, slots=True)
class PanelField:
    """One input row of a form panel."""

    #: The key this field's value reports under.
    name: str

    #: The text beside the input.
    label: str

    #: The input's prefilled value.
    value: str = ""

    #: The input's placeholder; empty hides it.
    placeholder: str = ""

    #: Masks the input, for a credential row.
    secret: bool = False


@dataclass(frozen=True, slots=True)
class PanelAction:
    """One button of a bar panel."""

    #: What ``submit`` receives when the button is pressed.
    value: str

    #: The button's text.
    label: str

    #: The key that presses it -- ``y`` for approve, ``n`` for refuse.
    key: str = ""

    #: How the host tints the button -- ``"success"`` or ``"error"``; empty
    #: renders the default.
    tone: str = ""


@dataclass(frozen=True, slots=True)
class PanelView:
    """One panel as a front renders it.

    Frozen and slotted like :class:`ToolView`, so a view crosses
    ``call_from_thread`` safely. ``kind`` decides which surface the host
    mounts; the host knows no panel semantics -- it renders what the view
    carries, nothing more. A ``bar`` stays visible while other panels mount;
    mounting ``options`` or ``form`` over a pending ``bar`` is the front's
    call to refuse and report.
    """

    #: Which surface the host mounts: ``"options"`` -- a picker;
    #: ``"form"`` -- a modal input sheet; ``"bar"`` -- the docked approval
    #: row; ``"info"`` -- a read-only notice body.
    kind: Literal["options", "form", "bar", "info"]

    #: The panel's heading.
    title: str

    #: The rows of an ``options`` view.
    options: tuple[PanelOption, ...] = ()

    #: The input rows of a ``form`` view.
    fields: tuple[PanelField, ...] = ()

    #: The question a ``bar`` asks; ``info`` may carry it too.
    question: str = ""

    #: The buttons of a ``bar`` view.
    actions: tuple[PanelAction, ...] = ()

    #: Free text: an ``info`` view's lines, or a form's preamble.
    body: str = ""

    #: A form's validation message, re-rendered with the form.
    error: str = ""


class Panel(Protocol):
    """One panel a plugin contributes to a front.

    ``name`` is the panel's address -- the bare ``/model``, the picker's
    ``/sessions``: a front resolves a panel by it. ``open`` renders the first
    view, ``submit`` answers a selection or a form. Both run on the front's
    thread -- a store is only touched there -- with ``ctx`` for registry
    reads.

    ``submit``'s return decides what happens next: a string reports -- the
    front closes the panel and shows the text as a notice; a
    :class:`PanelView` re-renders the panel in place (a rejected form);
    ``None`` closes the panel silently. A failure closes the panel and is
    reported: the display layer fails open, and a broken panel never stops
    the front.
    """

    name: str

    def open(self, ctx: Context, payload: str | None = None) -> PanelView:
        """Render the panel's first view. ``payload`` is the opener's context
        for the panel: the gate's question when the approval panel is asked
        for, the active selection when the model menu is."""
        ...

    async def submit(
        self, ctx: Context, value: str | Mapping[str, str], host: PanelHost
    ) -> str | PanelView | None:
        """Answer a selection (a string) or a form (a mapping) the way
        :class:`Panel` documents."""
        ...


class PanelHost(Protocol):
    """The facade a front hands a panel's ``submit``.

    ``send`` delivers a driver input line -- ``/sessions <id>`` and
    ``/model p/m`` ride the existing command path; ``answer`` adjudicates a
    pending approval; ``always`` approves it and allows the same tool for the
    rest of the run.
    """

    def send(self, line: str) -> None: ...

    def answer(self, ok: bool) -> None: ...

    def always(self) -> None: ...


class PanelSpec:
    """Extension point: aggregate every panel a front offers.

    The front calls the hook when it needs the registry -- per open and per
    submit, not once at setup: a registry read fresh each time makes setup
    order nobody's problem. Two panels delivered under one ``name``: the
    first delivered wins, and the front reports the clash once. A hook with
    no implementations means the front has no panels: a bare ``/model``
    reports that it has none, instead of failing.
    """

    @hookspec
    def panels(self) -> Iterable[Panel]:
        # Return this plugin's panels. Synchronous; the front calls it per intent.
        ...


class UiPlugin(Plugin):
    """Base for plugins that contribute tool views through the extension point.

    ``setup`` registers the spec and this plugin's implementations, in that
    order: the core refuses an implementation whose spec was never declared
    (``ContractViolation``). Registering the same spec class from several
    plugins is safe (pluggy's ``add_hookspecs`` is re-entrant), so setup
    order stays irrelevant.
    """

    async def setup(self, ctx: Context) -> None:
        ctx.register_hookspecs(UiSpec)
        ctx.register_hooks(self)


class PanelPlugin(Plugin):
    """Base for plugins that contribute panels through the extension point.

    ``setup`` registers the spec and this plugin's implementations, in that
    order: the core refuses an implementation whose spec was never declared
    (``ContractViolation``). Registering the same spec class from several
    plugins is safe (pluggy's ``add_hookspecs`` is re-entrant), so setup
    order stays irrelevant.
    """

    async def setup(self, ctx: Context) -> None:
        ctx.register_hookspecs(PanelSpec)
        ctx.register_hooks(self)
