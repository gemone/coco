"""Text hygiene for learned material: redaction and clipping.

Session records are other tools' transcripts, and people paste credentials
into chats. Every piece of text this plugin stores or sends to a model passes
:func:`redact` first, so a learned note never carries a live key; the summary
a model writes passes it again before landing, because a model can quote what
it was shown.
"""

import re

from coco.api.text import clip as _clip

#: The note a redaction leaves.
_REDACTED = "[redacted]"

#: Credential shapes worth catching in a transcript: provider key prefixes, a
#: bearer header, and the common ``key = value`` spellings. Deliberately
#: broad: losing a line of prose to a false positive is cheaper than storing a
#: working token.
_SECRET = re.compile(
    r"(?:"
    r"sk-[A-Za-z0-9_-]{16,}"
    r"|gh[pousr]_[A-Za-z0-9]{20,}"
    r"|github_pat_[A-Za-z0-9_]{20,}"
    r"|AKIA[0-9A-Z]{16}"
    r"|xox[abprs]-[A-Za-z0-9-]{10,}"
    r"|Bearer\s+[A-Za-z0-9._~+/=-]{16,}"
    r"|(?:api[_-]?key|access[_-]?token|auth[_-]?token|client[_-]?secret|"
    r"password|passwd|secret)\s*[:=]\s*['\"]?[^\s'\"]{8,}"
    r")",
    re.IGNORECASE,
)

#: A private-key block, header to footer, however many lines it spans.
_KEY_BLOCK = re.compile(
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----",
    re.DOTALL,
)

#: Text a coding tool injects into a user turn: reminders, local-command
#: output, hook notes. It is scaffolding, not something the person said.
_INJECTED = re.compile(
    r"^\s*(?:"
    r"<system-reminder>"
    r"|<local-command-"
    r"|<command-name>"
    r"|<command-message>"
    r"|Caveat: The messages below"
    r")",
    re.IGNORECASE,
)


def redact(text: str) -> str:
    """``text`` with credential shapes replaced by a placeholder."""
    return _SECRET.sub(_REDACTED, _KEY_BLOCK.sub(_REDACTED, text))


def clip(text: str, limit: int) -> str:
    """``text`` shortened to at most ``limit`` characters; ``limit <= 0``
    keeps it whole, the convention this plugin's caps use."""
    if limit <= 0 or len(text) <= limit:
        return text
    return _clip(text, limit)


def injected(text: str) -> bool:
    """Whether a user turn is tool scaffolding rather than something a person
    typed."""
    return bool(_INJECTED.match(text))


def folded(text: str) -> str:
    """Whitespace folded onto one line, trimmed."""
    return " ".join(text.split())
