"""The instruction plugin: the shipped guidance collector.

Two extension points serve one body of files. ``SystemSpec.system_context``
carries the standing guidance -- the operator's and the project's
``AGENTS.md`` / ``CLAUDE.md``, the instruction directories' ``*.md`` files and
every triggered instruction already armed for the session -- as the turn's
system fragment, re-read every turn so an edit between turns takes effect at
once. ``TurnNotesSpec.turn_notes`` matches the previous round's calls against
the triggers a ``*.md`` file declares in its frontmatter: a plain trigger arms
the instruction for the rest of the session, a ``once: true`` trigger hands its
text to the loop as a one-shot note and never again in that session.

Armed and spent state live in the plugin's memory, keyed by session id, and
reset with the process. The notes hook is pure memory: it serves the files the
turn's ``system_context`` collected, as the loop orders those two calls. A file
that cannot be read is skipped; a file whose frontmatter is invalid is skipped
and reported once as an ``ERROR`` event -- guidance is context, never a reason
the turn cannot run.
"""

from __future__ import annotations

import fnmatch
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any

import anyio
import msgspec

from coco.api.config import Section
from coco.api.context import Context
from coco.api.hooks import RoundCall, SystemSpec, TurnNotesSpec, hookimpl
from coco.api.models import Event, EventKind, Session
from coco.api.plugin import Plugin
from coco.api.provider import ModelSpec
from coco.api.resources import ResourceIntent
from coco.api.yaml import YAMLTextError, loads

#: What precedes the files, so the model knows how to read them.
_PREAMBLE = (
    "The files below are the session's guidance: the operator's standing "
    "instructions and the project's instruction files, each headed by the file "
    "it came from. Where they conflict with your defaults, they win. The human "
    "may change them at any time."
)

#: The note appended to the section that spends the character budget.
_CLIPPED = "\n…(clipped)"

#: The ``max_chars`` default: the fragment's total, not the preamble; ``0``
#: removes the cap.
_DEFAULT_MAX_CHARS = 20_000

#: The ``max_notes`` default: how many one-shot instructions ride one call.
_DEFAULT_MAX_NOTES = 3

#: The keys an ``on:`` block may carry.
_TRIGGER_KEYS = frozenset({"tool", "path", "command", "error", "model"})

#: The keys a frontmatter block may carry at the top level.
_META_KEYS = frozenset({"on", "target", "once"})


class InstructionConfig(Section, frozen=True):
    """The ``instruction`` section: where guidance is read from, and how much.

    ``project_files`` names the files looked for at each directory from the
    working directory up to the filesystem root (default ``AGENTS.md`` and
    ``CLAUDE.md``): outer directories come first, and the list's order holds
    within a directory. ``project_dir`` is the directory under the working
    directory whose ``*.md`` files are instruction files (default
    ``.agents/instruction``), read in file-name order. ``global_files`` and
    ``global_dir`` name the same two shapes under the user's configuration home
    (defaults ``AGENTS.md`` and ``instruction``). An empty list or string
    closes its source: ``project_files: []`` reads no project file,
    ``project_dir: ""`` scans no directory, and likewise for the global pair.

    ``ignore`` is a file-name blacklist (fnmatch patterns) subtracted from
    every source, the named files included. ``include`` is a file-name
    whitelist (fnmatch patterns) for the two directories' scan alone; empty
    means every file. The named files are an explicit list, so ``include``
    does not apply to them.

    ``max_chars`` caps the fragment's total (at least 0; default 20000): the
    section that crosses it is cut with a clipped note and the rest are
    dropped; ``0`` keeps everything. ``max_notes`` bounds how many one-shot
    instructions ride one model call (at least 1; default 3); the rest wait
    for the next call.
    """

    project_files: tuple[str, ...] = ("AGENTS.md", "CLAUDE.md")
    project_dir: str = ".agents/instruction"
    global_files: tuple[str, ...] = ("AGENTS.md",)
    global_dir: str = "instruction"
    include: tuple[str, ...] = ()
    ignore: tuple[str, ...] = ()
    max_chars: Annotated[int, msgspec.Meta(ge=0)] = _DEFAULT_MAX_CHARS
    max_notes: Annotated[int, msgspec.Meta(ge=1)] = _DEFAULT_MAX_NOTES


class _Invalid(Exception):
    """A frontmatter block the plugin refuses; the message names the reason."""


@dataclass(frozen=True)
class _Triggers:
    """A compiled ``on:`` block.

    Every key present must match (AND); within a key, any entry may (OR).
    ``tool`` is exact names; ``path`` is fnmatch patterns against the call's
    ``path`` argument; ``command`` and ``error`` are regular expressions
    against the call's ``command`` argument and result text; ``model`` is a
    regular expression against the spec's id.
    """

    tool: tuple[str, ...] = ()
    path: tuple[str, ...] = ()
    command: tuple[re.Pattern[str], ...] = ()
    error: tuple[re.Pattern[str], ...] = ()
    model: tuple[re.Pattern[str], ...] = ()

    @property
    def model_only(self) -> bool:
        """Whether ``model`` is the only key.

        Such a trigger needs nothing from a round: the turn's model is known
        when the fragment is assembled, so it is answered there, from the
        first call onward, instead of per round like the other keys."""
        return bool(self.model) and not (
            self.tool or self.path or self.command or self.error
        )

    def matches(self, spec: ModelSpec, calls: Sequence[RoundCall]) -> bool:
        """Whether this block fires for the spec and the previous round."""
        if self.tool and not any(call.call.name in self.tool for call in calls):
            return False
        if self.path and not any(_path_matches(call, self.path) for call in calls):
            return False
        if self.command and not any(_command_matches(call, self.command) for call in calls):
            return False
        if self.error and not any(p.search(call.result) for call in calls for p in self.error):
            return False
        return not self.model or any(p.search(spec.id) for p in self.model)


@dataclass(frozen=True)
class _Instruction:
    """One ``*.md`` file as the plugin serves it.

    ``triggers`` is ``None`` for standing guidance; ``once`` asks for the
    one-shot channel; ``target`` names the plugin the guidance belongs to, an
    annotation only.
    """

    stem: str
    path: Path
    text: str
    triggers: _Triggers | None
    target: str = ""
    once: bool = False


@dataclass(frozen=True)
class _Section:
    """One entry of the system fragment: where it came from and its text."""

    path: Path
    text: str
    target: str = ""


@dataclass(frozen=True)
class _Parsed:
    """A file's parse: an instruction, or the reason it was refused."""

    instruction: _Instruction | None = None
    problem: str = ""


@dataclass(frozen=True)
class _Entry:
    """A cached parse under the file's ``(mtime_ns, size)`` at parse time."""

    stat: tuple[int, int]
    parsed: _Parsed


def _arguments(call: RoundCall) -> dict[str, Any] | None:
    """The call's arguments as a JSON object; ``None`` when they are not one."""
    try:
        parsed = json.loads(call.call.arguments)
    except ValueError:
        return None
    return parsed if isinstance(parsed, dict) else None


def _path_matches(call: RoundCall, patterns: Sequence[str]) -> bool:
    """Whether the call's string ``path`` argument fnmatches any pattern."""
    arguments = _arguments(call)
    path = arguments.get("path") if arguments is not None else None
    return isinstance(path, str) and any(fnmatch.fnmatch(path, pattern) for pattern in patterns)


def _command_matches(call: RoundCall, patterns: Sequence[re.Pattern[str]]) -> bool:
    """Whether the call's string ``command`` argument matches any pattern."""
    arguments = _arguments(call)
    command = arguments.get("command") if arguments is not None else None
    return isinstance(command, str) and any(pattern.search(command) for pattern in patterns)


def _split(text: str) -> tuple[str | None, str]:
    """The frontmatter block and the body.

    A file that does not open with a ``---`` line is all body. One that does
    must close the block with another ``---`` line; the body is what follows,
    stripped.
    """
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return None, text.strip()
    for index in range(1, len(lines)):
        if lines[index].strip() == "---":
            return "\n".join(lines[1:index]), "\n".join(lines[index + 1 :]).strip()
    raise _Invalid("frontmatter is not closed")


def _strings(fields: Mapping[str, object], key: str) -> tuple[str, ...]:
    """One trigger's value: a string, or a list of strings; absent is empty."""
    if key not in fields:
        return ()
    value = fields[key]
    if isinstance(value, str):
        return (value,)
    if isinstance(value, list) and all(isinstance(item, str) for item in value):
        return tuple(value)
    raise _Invalid(f"on.{key} must be a string or a list of strings")


def _patterns(fields: Mapping[str, object], key: str) -> tuple[re.Pattern[str], ...]:
    """One regular-expression trigger: every entry compiled, or refused."""
    compiled: list[re.Pattern[str]] = []
    for text in _strings(fields, key):
        try:
            compiled.append(re.compile(text))
        except re.error as exc:
            raise _Invalid(f"on.{key} {text!r} is not a valid regular expression") from exc
    return tuple(compiled)


def _triggers(value: object) -> _Triggers:
    """The ``on:`` block: only known keys, each of the right shape."""
    if not isinstance(value, dict):
        raise _Invalid("on must be a mapping")
    for key in value:
        if key not in _TRIGGER_KEYS:
            raise _Invalid(f"unknown trigger {key!r}")
    return _Triggers(
        tool=_strings(value, "tool"),
        path=_strings(value, "path"),
        command=_patterns(value, "command"),
        error=_patterns(value, "error"),
        model=_patterns(value, "model"),
    )


def _frontmatter(block: str) -> tuple[_Triggers | None, str, bool]:
    """The validated block: ``(triggers, target, once)``.

    Only ``on``, ``target`` and ``once`` are allowed at the top level. The
    shared reader's YAML 1.2 rules keep a bare ``on`` key a string, so the
    block's keys arrive as written.
    """
    try:
        data = loads(block)
    except YAMLTextError as exc:
        raise _Invalid(f"frontmatter is not YAML: {exc}") from exc
    if not isinstance(data, dict):
        raise _Invalid("frontmatter must be a mapping")
    for key in data:
        if key not in _META_KEYS:
            raise _Invalid(f"unknown frontmatter key {key!r}")
    triggers = _triggers(data["on"]) if "on" in data else None
    target = data.get("target", "")
    if not isinstance(target, str):
        raise _Invalid("target must be a string")
    once = data.get("once", False)
    if not isinstance(once, bool):
        raise _Invalid("once must be a boolean")
    return triggers, target, once


def _parse(path: Path, text: str) -> _Instruction | None:
    """An instruction file: its frontmatter validated, its body as the text.

    ``None`` for an empty body -- nothing to say. ``_Invalid`` for a block the
    plugin refuses, naming the reason.
    """
    block, body = _split(text)
    triggers, target, once = (None, "", False) if block is None else _frontmatter(block)
    if not body:
        return None
    return _Instruction(
        stem=path.stem, path=path, text=body, triggers=triggers, target=target, once=once
    )


def _wrap(section: _Section) -> str:
    """One entry as a section: its source, then its text."""
    suffix = f" → {section.target}" if section.target else ""
    return f"# from {section.path}{suffix}\n\n{section.text}"


def _note(instruction: _Instruction) -> str:
    """One one-shot instruction as the model reads it: its head, then its text."""
    suffix = f" → {instruction.target}" if instruction.target else ""
    return f"[instruction {instruction.stem}{suffix}]\n\n{instruction.text}"


def _any(name: str, patterns: Sequence[str]) -> bool:
    """Whether any fnmatch pattern matches the file name."""
    return any(fnmatch.fnmatch(name, pattern) for pattern in patterns)


#: The generic status item this plugin contributes.
_STATUS_ID = "instruction"


async def _settle(ctx: Context, kind: str, name: str) -> None:
    """Wait for the builtin controller's status write to land before setup ends.

    An assembly with a task group reconciles asynchronously; settling here
    keeps status-item writes from racing a subscriber registered right after
    setup.
    """
    api = getattr(ctx, "resources", None)
    if api is None:
        return
    for _ in range(100):
        resource = api.get(kind, "", name)
        if resource is not None and dict(resource.status) == dict(resource.spec):
            # Let the bus dispatch the resource events with no subscriber yet
            # attached, so setup leaves no stray event for the first subscriber.
            await anyio.sleep(0.01)
            return
        await anyio.sleep(0.005)


async def _publish_status(ctx: Context) -> None:
    """Contribute this plugin's status item through the resource API."""
    apply = getattr(ctx, "apply_resource_intent", None)
    if apply is None:
        return
    spec = {
        "id": _STATUS_ID,
        "value": "on",
        "active": True,
    }
    reply = await apply(
        ResourceIntent(
            op="create", kind="core/StatusItem", name=_STATUS_ID, spec=spec
        )
    )
    if not reply.ok:
        api = getattr(ctx, "resources", None)
        current = api.get("core/StatusItem", "", _STATUS_ID) if api is not None else None
        if current is not None and dict(current.spec) != spec:
            await apply(
                ResourceIntent(
                    op="patch",
                    kind="core/StatusItem",
                    name=_STATUS_ID,
                    spec=spec,
                    resource_version=current.metadata.resource_version,
                )
            )
    await _settle(ctx, "core/StatusItem", _STATUS_ID)


class Instructions(Plugin):
    """Collects the guidance files and injects them: standing, armed or once.

    Provides no capability: it contributes two ``@hookimpl``. Its
    ``instruction`` config section is ``InstructionConfig``, whose docstring
    says what each field does. The plugin keeps per-session state -- the
    armed and the spent file paths, and the files the turn's
    ``system_context`` last collected -- in memory only; a restart re-arms
    everything.
    """

    provides = ()
    config_spec = InstructionConfig

    def __init__(self) -> None:
        self._cfg = InstructionConfig()
        self._ctx: Context | None = None
        self._config_dir: Path | None = None
        self._cache: dict[Path, _Entry] = {}
        self._armed: dict[str, set[str]] = {}
        self._spent: dict[str, set[str]] = {}
        self._turn: dict[str, tuple[_Instruction, ...]] = {}

    async def setup(self, ctx: Context) -> None:
        """Register the two extension points and this implementation, then
        read the section and the configuration home. The specs come first, or
        the core refuses the implementation; the loop registers the same
        specs, and a repeated declaration is one declaration."""
        ctx.register_hookspecs(SystemSpec)
        ctx.register_hookspecs(TurnNotesSpec)
        ctx.register_hooks(self)
        self._cfg = ctx.config(InstructionConfig)
        self._ctx = ctx
        self._config_dir = ctx.config_home()
        await _publish_status(ctx)

    @hookimpl
    def system_context(self, root: Path, session: Session, spec: ModelSpec) -> str | None:
        """The turn's fragment: every source found this turn, in reading
        order -- global files, project files (outer directories first), the
        instruction directories' standing files, the instructions armed for
        this session, then the model-scoped ones the turn's model matches.

        ``spec`` is the model the turn will run with; an instruction whose
        only trigger is ``model`` is answered here, so model-scoped guidance
        is in force from the first call -- re-checked every turn, so a model
        switch drops it. A ``once`` one is spent only when its section
        actually appears in the rendered fragment; a section the budget drops
        or leaves unrendered stays unspent for a later turn.

        ``None`` when nothing was found -- or when the budget leaves nothing
        to render: the plugin declines rather than contributing a preamble
        alone. The round-trigger files found are kept for the session's next
        ``turn_notes``.
        """
        sections, pending = self._collect(root, session, spec)
        if not sections:
            return None
        rendered, shown = self._render(sections)
        if not rendered:
            return None
        now = pending & shown
        if now:
            self._spent.setdefault(session.id, set()).update(str(path) for path in now)
        return f"{_PREAMBLE}\n\n{rendered}"

    @hookimpl
    def turn_notes(self, session: Session, spec: ModelSpec, calls: Sequence[RoundCall]) -> str | None:
        """The one-shot guidance for the call about to be made, or ``None``.

        Every round-trigger file the turn's ``system_context`` collected is
        matched against the previous round: a plain trigger that hits arms its
        file for the session's later fragments and says nothing here; a
        ``once`` trigger that hits and was never spent hands its text over, at
        most ``max_notes`` per call, and is spent -- never again in this
        session. A pure-``model`` trigger was already answered at assembly,
        where the turn's model was known.
        """
        spent = self._spent.get(session.id, ())
        notes: list[_Instruction] = []
        for instruction in self._turn.get(session.id, ()):
            triggers = instruction.triggers
            if triggers is None or not triggers.matches(spec, calls):
                continue
            if not instruction.once:
                self._armed.setdefault(session.id, set()).add(str(instruction.path))
            elif str(instruction.path) not in spent:
                notes.append(instruction)
        notes = notes[: self._cfg.max_notes]
        if not notes:
            return None
        self._spent.setdefault(session.id, set()).update(str(item.path) for item in notes)
        return "\n\n".join(_note(item) for item in notes)

    def _collect(
        self, root: Path, session: Session, spec: ModelSpec
    ) -> tuple[list[_Section], set[Path]]:
        """Every entry of this turn's fragment, in reading order, with the
        round-trigger files recorded for the session's ``turn_notes`` and the
        paths of the matched model-scoped ``once`` instructions.

        Global files first, then the project files from the outermost
        directory down to ``root``, then the instruction directories -- the
        global one, the project's -- then the instructions armed for the
        session, and last the model-scoped ones ``spec`` matches, so what
        became relevant most recently sits nearest the conversation. A path
        already read is never read twice. Model-scoped ``once`` instructions
        are not marked spent here: the caller spends the ones whose section
        the render keeps, so a dropped or unrendered one stays unspent.
        """
        sections: list[_Section] = []
        seen: set[Path] = set()
        for name in self._cfg.global_files:
            if not _any(name, self._cfg.ignore):
                self._append(sections, seen, self._plain(self._home() / name))
        for directory in reversed([root, *root.parents]):
            for name in self._cfg.project_files:
                if not _any(name, self._cfg.ignore):
                    self._append(sections, seen, self._plain(directory / name))
        instructions: list[_Instruction] = []
        if self._cfg.global_dir:
            instructions.extend(self._scan(self._home() / self._cfg.global_dir))
        if self._cfg.project_dir:
            instructions.extend(self._scan(root / self._cfg.project_dir))
        self._turn[session.id] = tuple(
            item
            for item in instructions
            if item.triggers is not None and not item.triggers.model_only
        )

        def add(item: _Instruction) -> None:
            # The same file can be reached twice -- a named file that also
            # sits inside a scanned directory -- and renders once.
            if item.path in seen:
                return
            seen.add(item.path)
            sections.append(_Section(item.path, item.text, item.target))

        for item in instructions:
            if item.triggers is None:
                add(item)
        armed = self._armed.get(session.id, ())
        for item in instructions:
            if item.triggers is not None and str(item.path) in armed:
                add(item)
        # A pure-model trigger is answered here, where the turn's model is
        # known: in force from the first call and re-checked every turn. A
        # ``once`` one is spent after rendering, only when its section shows.
        spent = self._spent.get(session.id, set())
        scoped = [
            item
            for item in instructions
            if item.triggers is not None
            and item.triggers.model_only
            and item.triggers.matches(spec, ())
            and not (item.once and str(item.path) in spent)
        ]
        pending: set[Path] = set()
        for item in scoped:
            add(item)
            if item.once:
                pending.add(item.path)
        return sections, pending

    @staticmethod
    def _append(sections: list[_Section], seen: set[Path], section: _Section | None) -> None:
        """Add a named file's section unless it is missing or already read."""
        if section is not None and section.path not in seen:
            seen.add(section.path)
            sections.append(section)

    def _plain(self, path: Path) -> _Section | None:
        """A named file's text as a section; ``None`` when it is missing,
        unreadable or empty."""
        try:
            resolved = path.resolve()
            if not resolved.is_file():
                return None
            text = resolved.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return None
        return _Section(resolved, text.strip()) if text.strip() else None

    def _scan(self, directory: Path) -> list[_Instruction]:
        """The instruction files under one directory, in file-name order.

        Only ``*.md`` regular files; ``include`` whitelists and ``ignore``
        subtracts by file name. A file whose parse was refused contributes
        nothing -- its ``ERROR`` event was emitted when it was first parsed.
        """
        try:
            paths = sorted(directory.glob("*.md"), key=lambda item: item.name)
        except OSError:
            return []
        found: list[_Instruction] = []
        for path in paths:
            if self._cfg.include and not _any(path.name, self._cfg.include):
                continue
            if _any(path.name, self._cfg.ignore):
                continue
            if not path.is_file():
                continue
            instruction = self._load(path)
            if instruction is not None:
                found.append(instruction)
        return found

    def _load(self, path: Path) -> _Instruction | None:
        """One instruction file, parsed once per ``(path, mtime_ns, size)``.

        The stat precedes the read: an unchanged file serves its cached parse,
        so a refused file is reported once per content, not once per turn.
        ``None`` when the file cannot be read or has nothing to say.
        """
        try:
            resolved = path.resolve()
            info = resolved.stat()
        except OSError:
            return None
        stat = (info.st_mtime_ns, info.st_size)
        entry = self._cache.get(resolved)
        if entry is None or entry.stat != stat:
            try:
                text = resolved.read_text(encoding="utf-8", errors="replace")
            except OSError:
                return None
            entry = _Entry(stat=stat, parsed=self._parsed(resolved, text))
            self._cache[resolved] = entry
        return entry.parsed.instruction

    def _parsed(self, path: Path, text: str) -> _Parsed:
        """The parse of one read: the instruction, or the refusal reported."""
        try:
            return _Parsed(instruction=_parse(path, text))
        except _Invalid as exc:
            self._report(path.name, str(exc))
            return _Parsed(problem=str(exc))

    def _report(self, name: str, problem: str) -> None:
        """One ``ERROR`` event for a refused file, as it is first found."""
        if self._ctx is not None:
            self._ctx.try_emit(
                Event(
                    kind=EventKind.ERROR,
                    detail={"category": "instruction", "text": f"instruction '{name}': {problem}"},
                )
            )

    def _render(self, sections: list[_Section]) -> tuple[str, set[Path]]:
        """The sections joined, clipped to the configured budget, with the
        paths of the sections that appear -- the clipped one included.

        The budget is spent in order -- the blank-line separators count as
        spent -- and the section that crosses it is cut, its clip note inside
        the remaining budget, and the sections after it are dropped. An empty
        budget keeps everything; a budget smaller than the clip note leaves
        nothing to contribute.
        """
        rendered: list[str] = []
        shown: set[Path] = set()
        used = 0
        for section in sections:
            text = _wrap(section)
            if self._cfg.max_chars:
                lead = 2 if rendered else 0
                room = self._cfg.max_chars - used - lead
                if room <= 0:
                    break
                if len(text) > room:
                    if room >= len(_CLIPPED):
                        rendered.append(text[: room - len(_CLIPPED)] + _CLIPPED)
                        shown.add(section.path)
                    break
                used += lead + len(text)
            rendered.append(text)
            shown.add(section.path)
        return "\n\n".join(rendered), shown

    def _home(self) -> Path:
        """The configuration home read in setup."""
        assert self._config_dir is not None, "the hooks run after setup held the home"
        return self._config_dir
