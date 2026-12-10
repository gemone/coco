"""The compiled project memory: four sections, merged and bounded.

``.agents/coco/memory.md`` is the durable artifact this plugin maintains. A
model distillation contributes bullets -- decisions, conventions, preferences,
facts -- and the merge keeps one normalized copy of each, newest last, within
one per-section cap and one whole-file cap. The file is plain markdown on
purpose: a person can read it, edit it, and commit it, and the plugin treats
their edits as truth on the next merge.
"""

import re

from coco.auto_learning.text import clip, folded, redact

#: The sections a distillation may fill, in render order. A heading outside
#: this set is scaffolding the model invented; its bullets are ignored.
SECTIONS = ("decisions", "conventions", "preferences", "facts")

_HEADING = re.compile(r"^##\s+(.+?)\s*$")
_BULLET = re.compile(r"^\s*[-*]\s+(.+?)\s*$")
_TOP = "# learned memory"

_PREAMBLE = (
    "<!-- maintained by auto-learning from local session records; "
    "edit freely, this file is plain markdown -->"
)

#: The registration frame's opening, which the plugin also uses to recognize
#: its own past registrations (a resumed session's history). The trailing
#: clause keeps a weak model from reading the note as the turn's request: it
#: is registered context, appended after the operator's own words.
FRAME = "[project memory · {root} · context, not a request]"
UPDATE_FRAME = "[project memory · update · context, not a request]"


def parse(text: str) -> dict[str, list[str]]:
    """The memory file's bullets by section; unknown sections are dropped.

    A bullet belongs to the section heading above it. ``#`` headings other
    than a section close the current one, so prose between sections is never
    mistaken for a note.
    """
    found: dict[str, list[str]] = {name: [] for name in SECTIONS}
    current: str | None = None
    for line in text.splitlines():
        heading = _HEADING.match(line)
        if heading is not None:
            name = heading.group(1).strip().casefold().replace(" ", "_")
            current = name if name in found else None
            continue
        if line.startswith("#"):
            current = None
            continue
        bullet = _BULLET.match(line)
        if bullet is not None and current is not None:
            found[current].append(bullet.group(1))
    return found


def _key(bullet: str) -> str:
    """The identity one bullet dedupes on: whitespace folded, case ignored,
    sentence punctuation dropped."""
    return re.sub(r"[.,;:]", "", folded(bullet)).casefold()


def render(sections: dict[str, list[str]]) -> str:
    """The memory file for these sections; empty when every section is empty."""
    parts: list[str] = []
    for name in SECTIONS:
        bullets = sections.get(name, [])
        if bullets:
            parts.append(f"## {name}\n" + "\n".join(f"- {bullet}" for bullet in bullets))
    if not parts:
        return ""
    return f"{_TOP}\n\n{_PREAMBLE}\n\n" + "\n\n".join(parts) + "\n"


def merge(
    existing: str,
    incoming: dict[str, list[str]],
    *,
    per_section: int,
    max_chars: int,
) -> tuple[str, int]:
    """Merge a distillation into the memory file.

    A bullet is cleaned (whitespace folded, credentials redacted), skipped when
    it is empty or a case-insensitive duplicate of one already kept, and
    appended to its section. Each section keeps its newest ``per_section``
    bullets (``0`` keeps all). The rendered file is then bounded to
    ``max_chars`` by dropping the oldest bullet of the longest section until it
    fits; a cap that cannot fit even the headings yields an empty file rather
    than a torn one. Returns the new text and how many bullets were added.
    """
    sections = parse(existing)
    seen = {name: {_key(bullet) for bullet in bullets} for name, bullets in sections.items()}
    added = 0
    for name in SECTIONS:
        for raw in incoming.get(name, []):
            bullet = redact(folded(raw))
            if not bullet:
                continue
            key = _key(bullet)
            if key in seen[name]:
                continue
            seen[name].add(key)
            sections[name].append(bullet)
            added += 1
    if per_section:
        sections = {
            name: bullets[-per_section:] for name, bullets in sections.items()
        }
    text = render(sections)
    while max_chars and len(text) > max_chars:
        longest = max(SECTIONS, key=lambda name: len(sections[name]))
        if not sections[longest]:
            return "", added
        sections[longest].pop(0)
        text = render(sections)
    return text, added


def registration(text: str, root: str, limit: int) -> str:
    """The history message carrying the compiled memory, or "" for no memory.

    ``root`` is the configured directory as written (relative by default), so
    the transcript names where the notes live without leaking an absolute
    home path.
    """
    if not text.strip():
        return ""
    return f"{FRAME.format(root=root)}\n{clip(text, limit)}"


def update(bullets: list[str]) -> str:
    """The history message carrying decisions recorded while the session ran;
    "" when there are none."""
    bullets = [redact(folded(bullet)) for bullet in bullets if bullet.strip()]
    if not bullets:
        return ""
    return UPDATE_FRAME + "\n" + "\n".join(f"- {bullet}" for bullet in bullets)
