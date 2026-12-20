"""Syntax highlighting spans for the Flet file editor (via Pygments)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import flet as ft
from pygments import lex
from pygments.lexers import get_lexer_for_filename
from pygments.token import Comment, Error, Keyword, Name, Number, Operator, Punctuation, String
from pygments.util import ClassNotFound

_MONO = "monospace"


def language_for(path: str | Path) -> str:
    """Display name of the Pygments lexer chosen for a file, or ``text``."""
    try:
        lexer = get_lexer_for_filename(Path(path).name)
    except ClassNotFound:
        return "text"
    return str(lexer.name)


def _token_color(token: Any, tokens: Any) -> Any:
    if token in Comment:
        return tokens.text_tertiary
    if token in Keyword:
        return tokens.accent
    if token in String:
        return tokens.ok
    if token in Number:
        return tokens.warn
    if token in Error:
        return tokens.error
    if token in Name.Decorator or token in Name.Attribute:
        return tokens.warn
    if token in Name.Function or token in Name.Class or token in Name.Builtin:
        return tokens.accent
    if token in Name.Tag:
        return tokens.accent
    if token in Operator or token in Punctuation:
        return tokens.text_secondary
    return tokens.text_primary


def highlight_spans(text: str, path: str | Path, tokens: Any) -> list[ft.TextSpan]:
    """Pygments-coloured spans preserving the source text verbatim."""
    try:
        lexer = get_lexer_for_filename(
            Path(path).name, text, stripnl=False, ensurenl=False
        )
    except ClassNotFound:
        return [
            ft.TextSpan(
                text=text,
                style=ft.TextStyle(font_family=_MONO, size=12.5, color=tokens.text_primary),
            )
        ]
    spans: list[ft.TextSpan] = []
    for token_type, value in lex(text, lexer):
        if not value:
            continue
        style = ft.TextStyle(
            font_family=_MONO,
            size=12.5,
            color=_token_color(token_type, tokens),
            weight=ft.FontWeight.W_600
            if token_type in Keyword or token_type in Name.Class or token_type in Name.Function
            else None,
            italic=token_type in Comment,
        )
        spans.append(ft.TextSpan(text=value, style=style))
    return spans


__all__ = ["highlight_spans", "language_for"]
