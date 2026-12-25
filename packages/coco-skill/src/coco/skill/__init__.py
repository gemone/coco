"""The skill plugin: on-demand instructions, disclosed progressively.

A skill is a directory holding a ``SKILL.md``: a name and a one-line
description that ride the system prompt as a catalogue, and a body that enters
the context only when the skill is called. The catalogue is the model's index
-- it names each skill and when it applies -- and the ``skill`` tool loads one
body on demand. The operator has the same two doors: ``/skills`` lists the
catalogue, and ``/skill <name> [arguments]`` puts a body into the next turn's
system fragment for the session that issued it, where it stays for that turn's
calls and is gone after it; the body never reaches the ledger or the session
store.

Discovery rescans the configured roots every turn, so a skill added or edited
between turns takes effect at once. A file that cannot be read or parsed is
skipped and reported once, per its content, as an ``ERROR`` event: a broken
skill is context, never a reason the turn cannot run. Every body is headed by
the skill's base directory, and relative paths in it resolve against that
directory.

Every load leaves a ``skill.loaded`` event naming the skill and its file, and
the session when a turn's tool made the call; ``/skills check`` reports the
advisory rubric's missing dimensions without refusing a skill or changing the
catalogue.
"""

from __future__ import annotations

import fnmatch
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any

import msgspec

from coco.api.commands import CommandsSpec
from coco.api.config import Section
from coco.api.context import Context
from coco.api.errors import ActionRejected
from coco.api.hooks import SystemSpec, hookimpl
from coco.api.models import Event, EventKind, Session
from coco.api.plugin import Plugin
from coco.api.resources import ActionResult, CommandResult, ReconcileApi, Resource, ResourceIntent, ResourceRef
from coco.api.text import clip
from coco.api.tools import ToolsSpec
from coco.api.yaml import YAMLTextError, loads

#: The catalogue's heading.
_HEADING = "# skills"

#: What follows the heading, so the model knows the lines are an index.
_PREAMBLE = (
    "The skills below are available on demand. Each line is a skill's name and "
    "when it applies; when a task matches one, call the skill tool with that "
    "name before starting, and follow the instructions it returns. Choose the "
    "single skill whose description fits best; load another only if the first "
    "names it. The result also names the skill's base directory, which relative "
    "paths in its instructions resolve against."
)

#: The note appended to a catalogue line that spends the character budget.
_CLIPPED = "…(clipped)"

#: The note appended to a body the body cap shortens.
_BODY_CLIPPED = "\n…(clipped)"

#: A skill name is one token: no whitespace, colon or slash, so a name can
#: never inject an extra catalogue line.
_NAME = re.compile(r"[^\s/:]+")

#: Bodies shorter than this are not judged by the advisory rubric: a short
#: skill cannot carry every dimension, and the absence says nothing.
_RUBRIC_MIN_CHARS = 200

#: Failure-mechanism cues: the body says where the task goes wrong. Bare
#: ``if``/``when`` are not cues -- they appear in ordinary instructions.
_FAILURE_CUES = re.compile(
    r"\b(?:fails?|failed|failure|error|errors|breaks?|broken|otherwise|"
    r"edge case|mistake|wrong)\b",
    re.IGNORECASE,
)

#: Executable-remedy cues: a fenced block, a numbered step, or a command head
#: the operator can run.
_REMEDY_FENCE = re.compile(r"```")
_REMEDY_STEP = re.compile(r"(?m)^\s*\d+[.)]\s+\S")
_REMEDY_COMMAND = re.compile(
    r"\b(?:pytest|uv|pip|npm|pnpm|yarn|cargo|git|docker|curl|"
    r"python3?|node|ruff|pyright|mypy|sed|grep|jq)\b",
    re.IGNORECASE,
)

#: High-risk actions and the words that name their alternative.
_RISK = re.compile(
    r"\brm\s+-rf\b|--force\b|\bforce[- ]push\b|\bdelete\b|\bdrop table\b|"
    r"\btruncate\b|\boverwrite\b|\breset --hard\b|\bchmod\s+777\b",
    re.IGNORECASE,
)
_ALTERNATIVE = re.compile(
    r"\binstead\b|\bavoid\b|\bdo not\b|\bdon't\b|\bnever\b|\brather than\b|"
    r"\bonly if\b|\bback up\b|\bprefer\b|\bsafe(?:ly)?\b",
    re.IGNORECASE,
)

#: The advisory warnings ``/skills check`` shows, one per missing dimension:
#: what is missing, then what to add.
_MISSING_FAILURE = (
    "does not say where the task fails; name the step that breaks and what it looks like"
)
_MISSING_REMEDY = (
    "gives no executable remedy; add the command, code block or numbered step that fixes it"
)
_MISSING_RISK = (
    "names no high-risk action; name the dangerous action and the safe alternative"
)


class SkillConfig(Section, frozen=True):
    """The ``skill`` section: where skills are found, and how much is shown.

    ``global_dirs`` names the directories under the user's configuration home
    searched for skills (default ``skills``); ``project_dirs`` names the same
    under the working directory (default ``.agents/skills``). Lists are read in
    order, an absolute path stands as written, and each root holds one skill
    per subdirectory -- ``<root>/<name>/SKILL.md`` -- scanned in
    directory-name order. Global roots come first, so a project skill shadows
    the operator's namesake; a name found later replaces one found earlier, and
    a later root replaces an earlier one. An empty tuple closes its source.

    ``include`` is a directory-name whitelist (fnmatch patterns); empty means
    every skill. ``ignore`` is the same-shaped blacklist, applied after
    ``include``.

    ``max_chars`` caps the catalogue's entry lines, the heading and preamble
    aside (at least 0; default 4000): the line that crosses it is cut with a
    clipped note and the rest are dropped; ``0`` keeps everything.
    ``description_chars`` caps one entry's description after whitespace is
    folded onto one line (at least 0; default 200); ``0`` keeps it whole.
    ``max_body_chars`` caps one loaded body (at least 0; default 40000); ``0``
    keeps it whole.
    """

    project_dirs: tuple[str, ...] = (".agents/skills",)
    global_dirs: tuple[str, ...] = ("skills",)
    include: tuple[str, ...] = ()
    ignore: tuple[str, ...] = ()
    max_chars: Annotated[int, msgspec.Meta(ge=0)] = 4_000
    description_chars: Annotated[int, msgspec.Meta(ge=0)] = 200
    max_body_chars: Annotated[int, msgspec.Meta(ge=0)] = 40_000


class _Invalid(Exception):
    """A skill file the plugin refuses; the message names the reason."""


@dataclass(frozen=True)
class _Skill:
    """One ``SKILL.md`` as the plugin serves it.

    ``path`` is the file, resolved; ``base`` is its directory, the anchor for
    relative paths in the body.
    """

    name: str
    description: str
    path: Path
    base: Path


@dataclass(frozen=True)
class _Parsed:
    """A file's parse: the skill and its body, or the reason it was refused.

    ``warnings`` is the advisory rubric's answer for a body long enough to
    judge; an empty tuple means every dimension is present, or the body is
    too short to judge.
    """

    skill: _Skill | None = None
    body: str = ""
    problem: str = ""
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class _Entry:
    """A cached parse under the file's ``(mtime_ns, size)`` at parse time."""

    stat: tuple[int, int]
    parsed: _Parsed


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


def _any(name: str, patterns: Iterable[str]) -> bool:
    """Whether any fnmatch pattern matches the name."""
    return any(fnmatch.fnmatch(name, pattern) for pattern in patterns)


def _warnings(body: str) -> tuple[str, ...]:
    """The advisory rubric's missing dimensions for one body.

    Three checks, each a shape rather than a wording: a failure mechanism
    (where the task goes wrong), an executable remedy (a command, code block
    or numbered step), and a high-risk action named together with its
    alternative. A body under :data:`_RUBRIC_MIN_CHARS` is not judged -- a
    short skill cannot carry every dimension, and the absences say nothing.
    The result is advice for ``/skills check``; it never refuses a file or
    changes the catalogue.
    """
    if len(body.strip()) < _RUBRIC_MIN_CHARS:
        return ()
    missing: list[str] = []
    if _FAILURE_CUES.search(body) is None:
        missing.append(_MISSING_FAILURE)
    if not (
        _REMEDY_FENCE.search(body)
        or _REMEDY_STEP.search(body)
        or _REMEDY_COMMAND.search(body)
    ):
        missing.append(_MISSING_REMEDY)
    if not (_RISK.search(body) and _ALTERNATIVE.search(body)):
        missing.append(_MISSING_RISK)
    return tuple(missing)


def _parse(path: Path, text: str) -> _Parsed:
    """A skill file: its frontmatter read leniently, its body kept as written.

    Only ``name`` and ``description`` are read; every other top-level key is
    ignored, so a Claude Code skill's ``license``, ``allowed-tools`` and
    ``metadata`` pass through. ``name`` defaults to the directory name and must
    be a non-empty string without ``/``; ``description`` is required and is
    folded onto one line. ``_Invalid`` names a block the plugin refuses.
    """
    block, body = _split(text)
    if block is None:
        raise _Invalid("frontmatter is missing")
    try:
        data = loads(block)
    except YAMLTextError as exc:
        raise _Invalid(f"frontmatter is not YAML: {exc}") from exc
    if not isinstance(data, dict):
        raise _Invalid("frontmatter must be a mapping")
    name = data.get("name", path.parent.name)
    if not isinstance(name, str) or _NAME.fullmatch(name) is None:
        raise _Invalid("name must be a non-empty string without whitespace, ':' or '/'")
    description = data.get("description")
    if not isinstance(description, str) or not description.strip():
        raise _Invalid("description is required")
    return _Parsed(
        skill=_Skill(
            name=name,
            description=" ".join(description.split()),
            path=path,
            base=path.parent,
        ),
        body=body,
        warnings=_warnings(body),
    )


def _note(skill: _Skill, body: str) -> str:
    """One skill as the turn's fragment carries it: its head, then the body."""
    return f"[skill {skill.name}]\nbase: {skill.base}\n\n{body}"


class _SkillTool:
    """``skill``: one skill's body, with the base directory its paths use."""

    name = "skill"
    description = (
        "Load a skill's instructions by name. The system prompt lists the "
        "available skills and when each applies; before starting a task that "
        "matches one, call this tool and follow the returned instructions. "
        "The result also names the skill's base directory, which relative "
        "paths in the instructions resolve against. `arguments` fills the "
        "skill's $ARGUMENTS placeholders."
    )
    parameters: Mapping[str, Any] = {
        "type": "object",
        "properties": {
            "name": {
                "type": "string",
                "description": "skill name from the catalogue",
            },
            "arguments": {
                "type": "string",
                "description": "optional; substitutes $ARGUMENTS",
            },
        },
        "required": ["name"],
    }
    read_only = True

    def __init__(self, plugin: Skills, session: Session) -> None:
        self._plugin = plugin
        self._session = session

    async def run(self, arguments: Mapping[str, Any]) -> str:
        """The named skill's body, or a ``ValueError`` naming what is available."""
        skills = self._plugin._discover(self._plugin._action_root())
        await self._plugin._project(skills)
        name = arguments.get("name")
        skill = skills.get(name) if isinstance(name, str) else None
        if skill is None:
            available = ", ".join(sorted(skills)) or "(none)"
            raise ValueError(f"unknown skill {name!r}; available skills: {available}")
        extra = arguments.get("arguments")
        body = self._plugin._body(skill, extra if isinstance(extra, str) else "")
        self._plugin._announce(skill, self._session)
        return f"# skill: {skill.name}\nbase: {skill.base}\n\n{body}"


class _SkillsCommand:
    """``/skills [check]``: the catalogue, or the rubric's advice per skill."""

    name = "skills"
    summary = "list the available skills, or check them with `check`"

    def __init__(self, plugin: Skills) -> None:
        self._plugin = plugin

    async def run(self, ctx: Context, arguments: str) -> str | None:
        skills = self._plugin._discover(ctx.root)
        await self._plugin._project(skills)
        if not skills:
            return "no skills found"
        parts = arguments.strip().split(maxsplit=1)
        if parts and parts[0] == "check":
            if len(parts) > 1:
                return "usage: /skills [check]"
            return self._plugin._check(skills)
        return "\n".join(
            f"- {skill.name}: {skill.description} ({skill.path})"
            for skill in sorted(skills.values(), key=lambda item: item.name)
        )


class _SkillCommand:
    """``/skill <name> [arguments]``: queue a body for the next model call."""

    name = "skill"
    summary = "load a skill's instructions with your next message"

    def __init__(self, plugin: Skills) -> None:
        self._plugin = plugin

    async def run(self, ctx: Context, arguments: str) -> str | None:
        parts = arguments.strip().split(maxsplit=1)
        name = parts[0] if parts else ""
        extra = parts[1] if len(parts) > 1 else ""
        skills = self._plugin._discover(ctx.root)
        await self._plugin._project(skills)
        skill = skills.get(name)
        if skill is None:
            return f"unknown skill {name!r}; run /skills to list the available skills"
        self._plugin._queue_load(skill, extra, ctx)
        return f"skill {skill.name} queued; it loads with your next message"


class _SkillController:
    """Controller for ``Skill`` resources: mirror the catalogue and serve its actions.

    The plugin projects each discovered skill into one assembly-scoped
    ephemeral ``Skill`` resource. ``reconcile`` mirrors the spec into status;
    ``load`` queues the selected skill's body for the next turn exactly as
    ``/skill`` does, and the kind-level ``check`` runs the advisory rubric.
    """

    def __init__(self, plugin: Skills) -> None:
        self._plugin = plugin

    async def reconcile(self, resource: Resource, api: ReconcileApi) -> None:
        """Mirror the projected skill fields into status."""
        await api.status(dict(resource.spec))

    async def on_action(
        self,
        resource: Resource | None,
        action: str,
        args: Mapping[str, Any],
        api: ReconcileApi,
    ) -> ActionResult | None:
        del api
        plugin = self._plugin
        if action == "load":
            if resource is None:
                raise ActionRejected("load needs a Skill target")
            root = plugin._action_root()
            skills = plugin._discover(root)
            await plugin._project(skills)
            name = resource.spec.get("name")
            chosen = skills.get(name) if isinstance(name, str) else None
            if chosen is None:
                raise ActionRejected(
                    f"unknown skill {name!r}; run check to refresh the catalogue"
                )
            arguments = args.get("arguments", "")
            if not isinstance(arguments, str):
                arguments = ""
            text = plugin._queue_load(chosen, arguments, plugin._ctx)
            return ActionResult(
                result=CommandResult(level="info", text=text),
                resources=(
                    ResourceRef(
                        kind=resource.kind,
                        namespace=resource.metadata.namespace,
                        name=resource.metadata.name,
                    ),
                ),
            )
        if action == "check":
            root = plugin._action_root()
            skills = plugin._discover(root)
            await plugin._project(skills)
            text = "no skills found" if not skills else plugin._check(skills)
            return ActionResult(result=CommandResult(level="info", text=text))
        raise ActionRejected(f"unknown action {action!r} for a Skill")

    async def on_deleted(self, resource: Resource) -> None:
        del resource


class Skills(Plugin):
    """Serves skill files: the catalogue, the tool, the commands and the body.

    Provides no capability: it contributes three ``@hookimpl``. Its ``skill``
    config section is ``SkillConfig``, whose docstring says what each field
    does. Parses are cached in memory by file stat, so a refused file is
    reported once per content; a body queued by ``/skill`` is rendered once,
    carried by its own session's next system fragment, and lost with the
    process.
    """

    provides = ()
    config_spec = SkillConfig
    resource_files = ("resources/*.yaml",)

    def __init__(self) -> None:
        self._cfg = SkillConfig()
        self._ctx: Context | None = None
        self._config_dir: Path | None = None
        self._cache: dict[Path, _Entry] = {}
        self._loaded: dict[str, str] = {}
        self._kind: str | None = None
        self._root: Path | None = None
        self._last_root: Path | None = None
        self._signature: tuple[Any, ...] = ()

    async def setup(self, ctx: Context) -> None:
        """Register the three extension points and this implementation, then
        read the section and the configuration home. The specs come first, or
        the core refuses the implementation; a repeated declaration is one
        declaration."""
        ctx.register_hookspecs(SystemSpec)
        ctx.register_hookspecs(ToolsSpec)
        ctx.register_hookspecs(CommandsSpec)
        ctx.register_hooks(self)
        self._cfg = ctx.config(SkillConfig)
        self._ctx = ctx
        self._config_dir = ctx.config_home()
        self._root = ctx.root
        self._last_root = ctx.root
        ctx.register_resource_controller("Skill", _SkillController(self))
        owner = ctx.plugin
        definitions = ctx.resource_definitions()
        for definition in definitions:
            if definition.kind == "Skill" and (not owner or definition.owner == owner):
                self._kind = definition.type
                break
        if self._kind is not None:
            await self._refresh_resources(ctx.root)

    @hookimpl
    def system_context(self, root: Path, session: Session) -> str | None:
        """The turn's fragment: the catalogue, then the body ``/skill`` queued.

        The catalogue is the heading, the preamble, then one line per skill,
        sorted by name. The budget applies to the entry lines alone, the
        newlines between them included; the line that crosses it is cut with a
        clipped note and the lines after it are dropped. A queued body follows,
        rendered once from the turn's own session and cleared, so it rides
        every call of that turn -- retries included -- and no later one; a body
        queued for another session is never delivered here. ``None`` when there
        is neither a catalogue nor a queued body -- the plugin declines rather
        than contributing a preamble alone.
        """
        self._last_root = root
        skills = self._discover(root)
        parts: list[str] = []
        rendered = self._catalogue(skills.values())
        if rendered is not None:
            parts.append(f"{_HEADING}\n\n{_PREAMBLE}\n\n{rendered}")
        loaded = self._loaded.pop(session.id, None)
        if loaded is not None:
            parts.append(loaded)
        return "\n\n".join(parts) if parts else None

    @hookimpl
    def tools(self, session: Session) -> tuple[_SkillTool]:
        """The on-demand loader, bound to the turn's session; discovery runs
        again on every call. The session rides the load's ``skill.loaded``
        event, so a consumer can join it to the turn's close."""
        return (_SkillTool(self, session),)

    @hookimpl
    def commands(self) -> tuple[_SkillsCommand, _SkillCommand]:
        """The operator's two doors: list the catalogue, load one body."""
        return (_SkillsCommand(self), _SkillCommand(self))

    def _action_root(self) -> Path:
        """The root actions read skills from: the last turn's root, else setup's."""
        root = self._last_root or self._root
        assert root is not None, "the action root is read after setup held the assembly root"
        return root

    def _queue_load(self, skill: _Skill, arguments: str, ctx: Context | None) -> str:
        """Queue one skill's body for its session's next turn, as ``/skill`` does.

        The body is keyed by the active session namespace. Without one it is
        queued under the empty namespace, which no named session consumes --
        never under a slot shared across sessions.
        """
        session = (ctx.active_session if ctx is not None else None) or ""
        self._loaded[session] = _note(skill, self._body(skill, arguments))
        self._announce(skill, None)
        return f"skill {skill.name} queued; it loads with your next message"

    def _entries_for(self, skills: Mapping[str, _Skill]) -> dict[str, tuple[_Skill, _Parsed]]:
        """The resource projection source for already-discovered skills.

        Parses come from the plugin's stat cache and never report: a refused
        file is not in ``skills`` -- discovery already reported it.
        """
        entries: dict[str, tuple[_Skill, _Parsed]] = {}
        for name, skill in skills.items():
            parsed = self._load(skill.path)
            if parsed is None or parsed.skill is None:
                continue
            entries[name] = (skill, parsed)
        return entries

    def _resource_entries(self, root: Path) -> dict[str, tuple[_Skill, _Parsed]]:
        """Discover valid skills for the resource projection without side effects.

        Unlike the turn hooks, this scan neither reports refused files nor
        populates the stat cache: an invalid file stays a hook-time ``ERROR``
        report and is left out of the resource catalog.
        """
        entries: dict[str, tuple[_Skill, _Parsed]] = {}
        for scan_root in self._roots(root):
            try:
                children = sorted(scan_root.iterdir(), key=lambda item: item.name)
            except OSError:
                continue
            for child in children:
                if not child.is_dir():
                    continue
                if self._cfg.include and not _any(child.name, self._cfg.include):
                    continue
                if _any(child.name, self._cfg.ignore):
                    continue
                path = child / "SKILL.md"
                if not path.is_file():
                    continue
                try:
                    resolved = path.resolve()
                    info = resolved.stat()
                    stat = (info.st_mtime_ns, info.st_size)
                    cached = self._cache.get(path)
                    if cached is not None and cached.stat == stat:
                        parsed = cached.parsed
                    else:
                        raw = resolved.read_text(encoding="utf-8", errors="replace")
                        parsed = _parse(path, raw)
                        if parsed.skill is not None:
                            self._cache[path] = _Entry(stat=stat, parsed=parsed)
                except (OSError, _Invalid):
                    continue
                if parsed.skill is None:
                    continue
                entries[parsed.skill.name] = (parsed.skill, parsed)
        return entries

    def _spec_for(self, skill: _Skill, parsed: _Parsed) -> dict[str, Any]:
        """The ``Skill`` spec for one parsed skill."""
        return {
            "name": skill.name,
            "description": skill.description,
            "path": str(skill.path),
            "source_dir": str(skill.base),
            "warnings": list(parsed.warnings),
            "unchecked": len(parsed.body.strip()) < _RUBRIC_MIN_CHARS,
        }

    def _signature_of(
        self, entries: Mapping[str, tuple[_Skill, _Parsed]]
    ) -> tuple[Any, ...]:
        """A deterministic fingerprint of the projected catalog."""
        return tuple(
            sorted(
                (
                    name,
                    skill.description,
                    str(skill.path),
                    str(skill.base),
                    parsed.warnings,
                    len(parsed.body.strip()) < _RUBRIC_MIN_CHARS,
                )
                for name, (skill, parsed) in entries.items()
            )
        )

    async def _refresh_resources(self, root: Path) -> None:
        """Rebuild the ``Skill`` projection for ``root`` from disk."""
        entries = self._resource_entries(root)
        self._signature = self._signature_of(entries)
        await self._sync_entries(entries)

    async def _sync_entries(
        self, entries: Mapping[str, tuple[_Skill, _Parsed]]
    ) -> None:
        """Apply the catalog diff to the resource runtime through intents."""
        ctx = self._ctx
        kind = self._kind
        if ctx is None or kind is None:
            return
        listed, _ = ctx.list_resources(kind=kind)
        existing = {item.metadata.name: item for item in listed}
        for name in sorted(entries):
            skill, parsed = entries[name]
            spec = self._spec_for(skill, parsed)
            current = existing.get(name)
            if current is None:
                await ctx.apply_resource_intent(
                    ResourceIntent(op="create", kind=kind, name=name, spec=spec)
                )
            elif dict(current.spec) != spec:
                await ctx.apply_resource_intent(
                    ResourceIntent(
                        op="update",
                        kind=kind,
                        name=name,
                        spec=spec,
                        resource_version=current.metadata.resource_version,
                    )
                )
        for name, current in existing.items():
            if name in entries:
                continue
            await ctx.apply_resource_intent(
                ResourceIntent(
                    op="delete",
                    kind=kind,
                    name=name,
                    resource_version=current.metadata.resource_version,
                )
            )

    async def _project(self, skills: Mapping[str, _Skill]) -> None:
        """Refresh the resource projection from one discovery result."""
        entries = self._entries_for(skills)
        signature = self._signature_of(entries)
        if signature == self._signature:
            return
        self._signature = signature
        await self._sync_entries(entries)

    def _discover(self, root: Path) -> dict[str, _Skill]:
        """Every skill found this call, by name.

        Global roots are scanned first, then the project's, each root's
        subdirectories in name order. Filters read the directory name; a later
        skill of the same name replaces the earlier one, so the project wins
        over the operator and a later root over an earlier one.
        """
        found: dict[str, _Skill] = {}
        for scan_root in self._roots(root):
            try:
                entries = sorted(scan_root.iterdir(), key=lambda item: item.name)
            except OSError:
                continue
            for entry in entries:
                if not entry.is_dir():
                    continue
                if self._cfg.include and not _any(entry.name, self._cfg.include):
                    continue
                if _any(entry.name, self._cfg.ignore):
                    continue
                path = entry / "SKILL.md"
                if not path.is_file():
                    continue
                parsed = self._load(path)
                if parsed is not None and parsed.skill is not None:
                    found[parsed.skill.name] = parsed.skill
        return found

    def _roots(self, root: Path) -> list[Path]:
        """The configured roots in discovery order: global, then project.

        A relative global root sits under the configuration home, a relative
        project root under ``root`` -- the turn's stated working directory --
        and an absolute root stands as written.
        """
        roots: list[Path] = []
        home = self._home()
        for raw in self._cfg.global_dirs:
            path = Path(raw).expanduser()
            roots.append(path if path.is_absolute() else home / path)
        for raw in self._cfg.project_dirs:
            path = Path(raw).expanduser()
            roots.append(path if path.is_absolute() else root / path)
        return roots

    def _check(self, skills: Mapping[str, _Skill]) -> str:
        """``/skills check``: the advisory rubric's answer, one skill per block.

        A clean skill is one line; a skill with missing dimensions lists them
        beneath its name. A body under the rubric's floor is named as not
        judged, and a file that cannot be read or parsed is named as such --
        an unreadable skill is not a clean one. Read from the stat cache, so
        the check costs a parse per changed file, not per invocation. It never
        refuses a skill and never changes the catalogue.
        """
        lines: list[str] = []
        for skill in sorted(skills.values(), key=lambda item: item.name):
            parsed = self._load(skill.path)
            if parsed is None:
                lines.append(f"- {skill.name}: could not be read")
                continue
            if parsed.problem:
                lines.append(f"- {skill.name}: invalid — {parsed.problem}")
                continue
            if len(parsed.body.strip()) < _RUBRIC_MIN_CHARS:
                lines.append(
                    f"- {skill.name}: not judged (under {_RUBRIC_MIN_CHARS} characters)"
                )
                continue
            if not parsed.warnings:
                lines.append(f"- {skill.name}: ok")
                continue
            lines.append(f"- {skill.name}:")
            lines.extend(f"  - {warning}" for warning in parsed.warnings)
        return "\n".join(lines)

    def _catalogue(self, skills: Iterable[_Skill]) -> str | None:
        """The entry lines joined, clipped to the configured budget.

        The budget is spent in order -- the newlines between lines count as
        spent -- and the line that crosses it is cut, its clip note inside the
        remaining budget, and the lines after it are dropped. An empty budget
        keeps everything; a budget smaller than the clip note leaves no line to
        contribute at all.
        """
        lines: list[str] = []
        used = 0
        for skill in sorted(skills, key=lambda item: item.name):
            description = skill.description
            if self._cfg.description_chars:
                description = clip(description, self._cfg.description_chars)
            line = f"- {skill.name}: {description}"
            if self._cfg.max_chars:
                lead = 1 if lines else 0
                room = self._cfg.max_chars - used - lead
                if room <= 0:
                    break
                if len(line) > room:
                    if room >= len(_CLIPPED):
                        lines.append(clip(line, room, marker=_CLIPPED))
                    break
                used += lead + len(line)
            lines.append(line)
        return "\n".join(lines) if lines else None

    def _load(self, path: Path) -> _Parsed | None:
        """One ``SKILL.md``, parsed once per ``(path, mtime_ns, size)``.

        The stat precedes the read: an unchanged file serves its cached parse,
        so a refused file is reported once per content, not once per turn.
        The cache is keyed by the path as discovered -- a symlinked skill keeps
        the link's directory name and its own entry -- while the stat and the
        read follow the link. ``None`` when the file cannot be read.
        """
        try:
            resolved = path.resolve()
            info = resolved.stat()
        except OSError:
            return None
        stat = (info.st_mtime_ns, info.st_size)
        entry = self._cache.get(path)
        if entry is None or entry.stat != stat:
            try:
                text = resolved.read_text(encoding="utf-8", errors="replace")
            except OSError:
                return None
            entry = _Entry(stat=stat, parsed=self._parsed(path, text))
            self._cache[path] = entry
        return entry.parsed

    def _parsed(self, path: Path, text: str) -> _Parsed:
        """The parse of one read: the skill, or the refusal reported."""
        try:
            return _parse(path, text)
        except _Invalid as exc:
            self._report(path, str(exc))
            return _Parsed(problem=str(exc))

    def _report(self, path: Path, problem: str) -> None:
        """One ``ERROR`` event for a refused file, as it is first found."""
        if self._ctx is not None:
            self._ctx.try_emit(
                Event(
                    kind=EventKind.ERROR,
                    detail={
                        "category": "skill",
                        "path": str(path),
                        "problem": problem,
                    },
                )
            )

    def _announce(self, skill: _Skill, session: Session | None) -> None:
        """One ``skill.loaded`` event for a body that left its file.

        ``session`` names the conversation a tool load belongs to; a body the
        operator queued with ``/skill`` carries no session, since no turn owns
        it. The event is best-effort -- a bus that refuses must never cost
        the load. Emitted inside the loop's turn its ``trace_id`` is the
        turn's, so a consumer joins it to that turn's other events.
        """
        detail: dict[str, Any] = {"name": skill.name, "path": str(skill.path)}
        if session is not None:
            detail["session"] = session.id
        if self._ctx is not None:
            self._ctx.try_emit(Event(kind="skill.loaded", detail=detail))

    def _body(self, skill: _Skill, arguments: str) -> str:
        """One skill's body with its arguments filled and its cap applied.

        ``$ARGUMENTS`` is replaced only when a non-empty argument string was
        passed; without one the placeholder stays, telling the model the skill
        expects arguments.
        """
        parsed = self._load(skill.path)
        body = parsed.body if parsed is not None else ""
        if arguments:
            body = body.replace("$ARGUMENTS", arguments)
        if self._cfg.max_body_chars:
            body = clip(body, self._cfg.max_body_chars, marker=_BODY_CLIPPED)
        return body

    def _home(self) -> Path:
        """The configuration home read in setup."""
        assert self._config_dir is not None, "the hooks run after setup held the home"
        return self._config_dir
