"""One text shortening and one text digest for the contract's callers.

The built-in tools' views, the front's rail and the tools' own read protocol
all shorten text and fingerprint it; these two functions are the one place the
rules live. ``clip`` counts the marker inside the width, so a cut never
exceeds the caller's budget -- unless the budget is smaller than the marker,
where the marker stands alone. ``digest`` is the sha256 hex of the UTF-8
bytes, truncatable where a short handle names a file.
"""

import hashlib


def clip(text: str, width: int, *, marker: str = "…") -> str:
    """``text`` shortened to at most ``width`` characters; a cut carries ``marker``.

    A width no larger than the marker yields the marker alone, so a negative
    keep never slices from the end of the text.
    """
    if len(text) <= width:
        return text
    keep = max(width - len(marker), 0)
    return text[:keep] + marker


def digest(text: str, *, length: int | None = None) -> str:
    """The sha256 hex of ``text``'s UTF-8 bytes, truncated to ``length`` hex digits."""
    full = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return full if length is None else full[:length]
