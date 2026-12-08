"""The contract's YAML text reader: 1.2 scalar rules, refusals and symmetry."""

import pytest
import yaml
from coco.api.yaml import YAMLTextError, dumps, loads


def test_scalars_follow_the_yaml_12_core_rules():
    """Bool-like words, leading-zero numbers and dates stay the written text;
    true/false, ints and floats keep their types."""
    data = loads(
        "on_key: on\n"
        "yes_value: yes\n"
        "off_value: off\n"
        "leading: 0123\n"
        "clock: 12:34\n"
        "date: 2026-01-01\n"
        "truth: true\n"
        "count: 8192\n"
        "ratio: 0.2\n"
        "exponent: 1e3\n"
        "hex: 0x10\n"
    )
    assert data == {
        "on_key": "on",
        "yes_value": "yes",
        "off_value": "off",
        "leading": "0123",
        "clock": "12:34",
        "date": "2026-01-01",
        "truth": True,
        "count": 8192,
        "ratio": 0.2,
        "exponent": 1000.0,
        "hex": 16,
    }


def test_a_bare_on_key_stays_a_string():
    """The instruction frontmatter's ``on:`` key must arrive as written, not as
    the YAML 1.1 boolean ``true``."""
    assert loads("on:\n  tool: read_file\n") == {"on": {"tool": "read_file"}}


def test_an_empty_document_is_none():
    assert loads("") is None
    assert loads("# only a comment\n") is None


def test_duplicate_keys_are_refused_with_a_position():
    with pytest.raises(YAMLTextError) as caught:
        loads("a: 1\na: 2\n")
    assert caught.value.problem == "duplicate key 'a'"
    assert (caught.value.line, caught.value.column) == (2, 1)
    assert str(caught.value) == "duplicate key 'a' at line 2, column 1"


def test_non_string_keys_are_refused_with_a_position():
    with pytest.raises(YAMLTextError) as caught:
        loads("1: x\n")
    assert caught.value.problem == "non-string key 1"
    assert (caught.value.line, caught.value.column) == (1, 1)


def test_a_syntax_error_is_a_text_error_with_a_position():
    with pytest.raises(YAMLTextError) as caught:
        loads("core: [unclosed\n")
    assert caught.value.problem
    assert caught.value.line is not None
    assert caught.value.column is not None
    assert "line" in str(caught.value)


def test_a_string_the_loader_would_retype_is_quoted():
    """Quoting is symmetric with parsing: even YAML 1.1's own reader sees the
    written value as a string after a round trip."""
    text = dumps({"word": "true", "exponent": "1e3", "hex": "0x10"})
    assert yaml.safe_load(text) == {"word": "true", "exponent": "1e3", "hex": "0x10"}


def test_a_write_then_read_keeps_every_type_and_the_order():
    table = {
        "yes": "yes",
        "on": "on",
        "leading": "0123",
        "date": "2026-01-01",
        "exponent": "1e3",
        "truth": True,
        "count": 8192,
        "ratio": 0.2,
    }
    text = dumps(table)
    assert loads(text) == table
    assert list(loads(text)) == list(table)
