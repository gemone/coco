"""The record shape and the decision heuristic.

A record is one slice of the operator's own conversation, cleaned and bounded.
The decision flag is a hint for the summarizer -- a user line that reads like
a choice, a rule or a preference -- never a filter.
"""

import re
from dataclasses import dataclass

#: Bound per captured message, so one pasted document cannot dominate.
USER_CHARS = 4_000

_DECISION = re.compile(
    r"(决定|采用|不要|不用|别用|以后|今后|统一|必须|禁止|约定|偏好|默认|"
    r"改用|改成|保留|删除|就按|按这个|用这个|先这样)"
    r"|\b(?:always|never|don't|do not|prefer|instead of|from now on|"
    r"decided|decision|convention|must|should always)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Record:
    """One learned slice of a coco conversation.

    ``source`` names where it came from (``session`` for a captured turn,
    ``operator`` for an explicit decision), ``session`` the conversation id,
    ``role`` the message role, ``ts`` epoch seconds, and ``decision`` the
    heuristic flag.
    """

    source: str
    session: str
    role: str
    text: str
    ts: float
    decision: bool = False


def decision_shaped(text: str) -> bool:
    """Whether a user line reads like a decision, rule or preference."""
    return bool(_DECISION.search(text))
