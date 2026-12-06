"""System context: the shipped ``system_context`` strategy.

The contract -- ``coco.api.hooks.SystemSpec.system_context`` -- is context
composition, not any one source: the loop joins every implementation's
fragment into the turn's system prompt. This plugin contributes two things:
the standing instructions that describe the agent's job, and the project's
own instructions, read from ``AGENTS.md`` and ``CLAUDE.md``.

The files are re-read every turn, so an edit between turns takes effect at
once; the cost is a few stat calls and a small read, paid once per turn and
not once per model round. Missing files contribute nothing, and a file that
cannot be read is skipped rather than failing the turn -- the system prompt
is context, never a reason the agent cannot answer.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import msgspec

from coco.api.config import Section
from coco.api.context import Context
from coco.api.hooks import SystemSpec, hookimpl
from coco.api.models import Session
from coco.api.plugin import Plugin

#: Read, in this order, from every directory from the working directory up to
#: the filesystem root; the nearest files land last, so a project's own file
#: follows any more general one above it. The ``files`` default starts here.
_DEFAULT_FILES = ("AGENTS.md", "CLAUDE.md")

#: The standing instructions. ``{root}`` is the turn's working directory.
_BASE = """\
You are coco, a coding agent. You work in {root} and act through the tools \
you are given.

Work in small, verifiable steps: read a file before changing it, run the \
project's tests when you change code, and report what the tools actually \
returned rather than what you expected. Change files with the file tools \
(write_file, edit_file); run_command is for running programs and pipelines. \
Ask before an action you cannot undo. Answer the question that was asked; \
length is not thoroughness."""

#: What precedes the project files, so the model knows how to read them.
_FILES_PREAMBLE = (
    "The files below are the project's standing instructions; where they "
    "conflict with your defaults, they win. The human may change them at any "
    "time."
)

#: The note appended to the last file when the character budget runs out.
_CLIPPED = "\n…(clipped)"

#: The ``max_chars`` default: the project files' total, not the standing
#: instructions; ``0`` removes the cap.
_DEFAULT_MAX_CHARS = 20_000


def _wrap(path: Path, text: str) -> str:
    """One file as a section: its path, then its contents, so the model can
    tell which file a rule came from."""
    return f"## {path}\n\n{text.rstrip()}"


class ContextConfig(Section, frozen=True):
    """The ``context`` section: the standing instructions' two extra sources.

    ``files`` is the list of names looked for at each directory from the
    working directory up to the filesystem root (default ``AGENTS.md`` and
    ``CLAUDE.md``). The list replaces the defaults whole and every name is a
    non-empty string; ``[]`` reads no project file. ``max_chars`` caps the
    project files' total (at least 0; default 20000): the file that crosses
    the cap is cut with a clipped note and the rest are dropped; ``0`` keeps
    everything. ``instructions`` is extra text appended to the standing
    instructions (default ""), the place for deployment-specific rules that
    do not belong in a repository file.
    """

    files: list[Annotated[str, msgspec.Meta(min_length=1)]] = msgspec.field(
        default_factory=lambda: list(_DEFAULT_FILES)
    )
    max_chars: Annotated[int, msgspec.Meta(ge=0)] = _DEFAULT_MAX_CHARS
    instructions: str = ""


class SystemContext(Plugin):
    """Provides the shipped system-context strategy.

    Provides no capability: it contributes one ``@hookimpl``. Its ``context``
    config section is ``ContextConfig``, whose docstring says what each
    field does.
    """

    config_spec = ContextConfig

    def __init__(self) -> None:
        self._cfg = ContextConfig()

    async def setup(self, ctx: Context) -> None:
        """Register the extension point and this implementation, then read the
        one section; the spec comes first or the core refuses the
        implementation."""
        ctx.register_hookspecs(SystemSpec)
        ctx.register_hooks(self)
        self._cfg = ctx.config(ContextConfig)

    @hookimpl
    def system_context(self, root: Path, session: Session) -> str:
        """The turn's fragment: the standing instructions, the configured
        extra text, and every project file found on the way up from ``root``.

        A directory's files are read when they exist; walking is bounded by
        the filesystem root and a path already read is never read twice.
        """
        parts = [_BASE.format(root=root)]
        extra = self._cfg.instructions.strip()
        if extra:
            parts.append(extra)
        found = self._discover(root)
        if found:
            parts.append(_FILES_PREAMBLE)
            parts.append(self._render(found))
        return "\n\n".join(parts)

    def _discover(self, root: Path) -> list[tuple[Path, str]]:
        """The project files above and in ``root``, each with its text.

        Outer directories first, so a file in the working directory comes
        last. A file that cannot be read is skipped: a broken document must
        not refuse the turn.
        """
        found: list[tuple[Path, str]] = []
        seen: set[Path] = set()
        for directory in reversed([root, *root.parents]):
            for name in self._cfg.files:
                path = directory / name
                try:
                    resolved = path.resolve()
                except OSError:
                    continue
                if resolved in seen or not resolved.is_file():
                    continue
                seen.add(resolved)
                try:
                    text = resolved.read_text(encoding="utf-8", errors="replace")
                except OSError:
                    continue
                if text.strip():
                    found.append((path, text))
        return found

    def _render(self, found: list[tuple[Path, str]]) -> str:
        """The files joined, clipped to the configured budget.

        The budget is spent in order; the file that crosses it is cut and the
        note says so, and the files after it are dropped. An empty budget
        keeps everything.
        """
        sections: list[str] = []
        spent = 0
        for path, text in found:
            section = _wrap(path, text)
            if self._cfg.max_chars:
                room = self._cfg.max_chars - spent
                if room <= 0:
                    break
                if len(section) > room:
                    sections.append(section[:room] + _CLIPPED)
                    spent = self._cfg.max_chars
                    break
            sections.append(section)
            spent += len(section)
        return "\n\n".join(sections)
