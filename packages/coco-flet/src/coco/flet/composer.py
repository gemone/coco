"""Composer helpers: slash completion, continuation rules and attachments."""

from __future__ import annotations

from collections.abc import Sequence

from coco.api.models import ImagePart


def trailing_backslashes(text: str) -> int:
    """How many backslashes end the line; an odd count continues the line."""
    return len(text) - len(text.rstrip("\\"))


def completion_candidates(
    value: str, commands: Sequence[tuple[str, str]]
) -> list[tuple[str, str]]:
    """The slash candidates for a bare ``/word`` in the editor, else empty."""
    if not value.startswith("/") or any(char.isspace() for char in value):
        return []
    prefix = value[1:]
    return [(name, summary) for name, summary in commands if name.startswith(prefix)]


def mention_prefix(value: str) -> str | None:
    """The partial path after a trailing ``@`` token, or None.

    Mentions are only recognised in a message draft: a line beginning with
    ``/`` is a slash command, which never parses attachments.
    """
    if not value or value.lstrip().startswith("/"):
        return None
    start = len(value)
    while start > 0 and not value[start - 1].isspace():
        start -= 1
    token = value[start:]
    if not token.startswith("@"):
        return None
    return token[1:]


def mention_candidates(
    prefix: str, files: Sequence[str], *, limit: int = 12
) -> list[str]:
    """Project-relative files matching a mention prefix, best matches first."""
    normalized = prefix.replace("\\", "/").lower()
    matches: list[tuple[int, int, str]] = []
    show_hidden = normalized.startswith(".")
    for path in files:
        if not show_hidden and any(part.startswith(".") for part in path.split("/")):
            continue
        lowered = path.lower()
        name = lowered.rsplit("/", 1)[-1]
        if not normalized or name.startswith(normalized):
            rank = 0
        elif lowered.startswith(normalized):
            rank = 1
        elif normalized in lowered:
            rank = 2
        else:
            continue
        matches.append((rank, len(path), path))
    matches.sort(key=lambda item: (item[0], item[1], item[2].lower()))
    return [path for _rank, _length, path in matches[: max(0, limit)]]


def attachment_summary(images: Sequence[ImagePart]) -> str:
    parts = []
    for image in images:
        size = len(image.data) * 3 // 4
        if size < 1024:
            human = f"{size} B"
        elif size < 1024 * 1024:
            human = f"{size / 1024:.1f} KB"
        else:
            human = f"{size / (1024 * 1024):.1f} MB"
        parts.append(f"{image.name or 'image'} · {human}")
    return ", ".join(parts)


__all__ = [
    "attachment_summary",
    "completion_candidates",
    "mention_candidates",
    "mention_prefix",
    "trailing_backslashes",
]
