"""The text-level YAML entry point: one loader, one dumper, one error.

Every coco source that parses YAML text -- configuration, credentials,
instruction frontmatter, the history rings -- comes through here, so the same
document reads the same way wherever it is found. The loader follows the YAML
1.2 core scalar rules and refuses duplicate and non-string keys; PyYAML's own
``safe_load`` follows YAML 1.1, where ``on``/``yes`` are booleans, ``0123`` is
octal and dates become ``date`` objects -- configuration and credentials need
the written text.

Files stay the caller's business: reading and writing them, deciding what a
missing file means, wrapping failures in the caller's own error type, and the
atomic write are all outside this module. ``loads`` and ``dumps`` take and
return text.
"""

import re
from typing import Any

import yaml


class YAMLTextError(Exception):
    """A YAML text that does not parse, with the position when PyYAML has one.

    The message keeps PyYAML's problem text and position only: the offending
    line is never quoted, so a credential file's plaintext cannot land in a
    terminal or a log through an error message. ``line`` and ``column`` are
    1-based.
    """

    problem: str
    line: int | None
    column: int | None

    def __init__(
        self, problem: str, *, line: int | None = None, column: int | None = None
    ) -> None:
        super().__init__(problem)
        self.problem = problem
        self.line = line
        self.column = column

    def __str__(self) -> str:
        if self.line is None or self.column is None:
            return self.problem
        return f"{self.problem} at line {self.line}, column {self.column}"


class _Loader(yaml.SafeLoader):
    """SafeLoader with YAML 1.2 scalar rules and duplicate-key rejection.

    PyYAML's SafeLoader follows YAML 1.1: ``yes``/``no``/``on``/``off`` are
    booleans, ``0123`` is octal, ``12:34`` is sexagesimal and dates become
    date objects. Configuration and credentials need their written text:
    a secret ``yes`` must stay the string ``yes``. The implicit resolvers are
    rebuilt for the YAML 1.2 core forms; everything that does not resolve is a
    string.
    """


class _Dumper(yaml.SafeDumper):
    """The writer's counterpart: quotes exactly what ``_Loader`` would re-type."""


#: The YAML 1.1 tags replaced with the 1.2 core forms. Timestamps are dropped
#: outright: a date in a configuration file is text, not a ``date`` object.
_REPLACED_TAGS = frozenset(
    {
        "tag:yaml.org,2002:bool",
        "tag:yaml.org,2002:int",
        "tag:yaml.org,2002:float",
        "tag:yaml.org,2002:timestamp",
    }
)


def _install_yaml12_resolvers(cls: type[yaml.resolver.Resolver]) -> None:
    """Give a loader or a dumper the same scalar rules.

    Both directions must agree. PyYAML's dumper decides what to quote with the
    YAML 1.1 resolver table; left alone, it writes the string ``1e3`` unquoted
    because 1.1 calls that a string, while the loader here reads it as a float
    -- so a written value would change type on the way back. One table on both
    sides makes quoting and parsing symmetric.
    """
    cls.yaml_implicit_resolvers = {
        character: [
            (tag, regexp) for tag, regexp in resolvers if tag not in _REPLACED_TAGS
        ]
        for character, resolvers in yaml.SafeLoader.yaml_implicit_resolvers.items()
    }
    cls.add_implicit_resolver(
        "tag:yaml.org,2002:bool",
        re.compile(r"^(?:true|True|TRUE|false|False|FALSE)$"),
        list("tTfF"),
    )
    cls.add_implicit_resolver(
        "tag:yaml.org,2002:int",
        re.compile(r"^(?:[-+]?(?:0|[1-9][0-9_]*)|0x[0-9a-fA-F_]+|0o[0-7_]+|0b[01_]+)$"),
        list("-+0123456789"),
    )
    cls.add_implicit_resolver(
        "tag:yaml.org,2002:float",
        re.compile(
            r"^[-+]?(?:"
            r"[0-9][0-9_]*\.[0-9_]*(?:[eE][-+]?[0-9]+)?"
            r"|\.[0-9]+(?:[eE][-+]?[0-9]+)?"
            r"|[0-9][0-9_]*[eE][-+]?[0-9]+"
            r"|\.(?:inf|Inf|INF)|\.(?:nan|NaN|NAN)"
            r")$"
        ),
        list("-+0123456789."),
    )


_install_yaml12_resolvers(_Loader)
_install_yaml12_resolvers(_Dumper)


def _construct_mapping(loader: _Loader, node: Any, deep: bool = False) -> dict[Any, Any]:
    """Build one mapping, refusing a key the document already set."""
    loader.flatten_mapping(node)
    mapping: dict[Any, Any] = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        # Reject a non-string key here, before it is used as a dict key: an
        # unhashable key such as a list would otherwise raise TypeError out of
        # the loader instead of a YAML text error.
        if not isinstance(key, str):
            raise yaml.constructor.ConstructorError(
                None, None, f"non-string key {key!r}", key_node.start_mark
            )
        if key in mapping:
            raise yaml.constructor.ConstructorError(
                None, None, f"duplicate key {key!r}", key_node.start_mark
            )
        mapping[key] = loader.construct_object(value_node, deep=deep)
    return mapping


_Loader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _construct_mapping)


def loads(text: str) -> Any:
    """Parse one YAML document text with the YAML 1.2 core scalar rules.

    A bare ``on``/``yes``/``off`` stays a string, ``0123`` stays text rather
    than octal, and a date stays text rather than a ``date`` object; only the
    1.2 ``true``/``false`` words, integers and floats take a type. Duplicate
    keys and non-string keys anywhere in the document are refused. An empty
    document is ``None``; what a ``None`` means is the caller's choice.

    Every malformed document becomes ``YAMLTextError``, which carries
    PyYAML's problem text and, when known, the 1-based position.
    """
    try:
        return yaml.load(text, Loader=_Loader)
    except yaml.YAMLError as exc:
        problem = getattr(exc, "problem", None) or "invalid YAML"
        mark = getattr(exc, "problem_mark", None) or getattr(exc, "context_mark", None)
        line = mark.line + 1 if mark is not None else None
        column = mark.column + 1 if mark is not None else None
        raise YAMLTextError(problem, line=line, column=column) from None


def dumps(value: Any) -> str:
    """Write one value as YAML text with the same scalar rules as ``loads``.

    Quoting is symmetric with parsing: a string the loader would re-type --
    ``"true"``, ``"1e3"`` -- is quoted, so a write followed by a read keeps
    every value's type. Insertion order is kept.
    """
    return yaml.dump(
        value,
        Dumper=_Dumper,
        sort_keys=False,
        allow_unicode=True,
        default_flow_style=False,
    )
