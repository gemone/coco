"""The YAML IO boundary: parsing, scalar rules and atomic writes."""

import os
import stat

import pytest
from coco.api.errors import ConfigError
from coco.core.credentials import load as load_credentials
from coco.core.paths import credentials_file
from coco.core.yaml import read_yaml, write_yaml


def test_a_missing_or_empty_document_is_an_empty_mapping(tmp_path):
    path = tmp_path / "x.yaml"
    assert read_yaml(path) == {}
    path.write_text("")
    assert read_yaml(path) == {}
    path.write_text("# only a comment\n")
    assert read_yaml(path) == {}
    path.write_text("null\n")
    assert read_yaml(path) == {}


def test_a_non_mapping_document_is_rejected(tmp_path):
    path = tmp_path / "x.yaml"
    path.write_text("- one\n- two\n")
    with pytest.raises(ConfigError, match="must be a mapping"):
        read_yaml(path)


def test_a_parse_error_keeps_the_problem_but_not_the_offending_line(tmp_path):
    """A malformed credentials file must not echo its plaintext into a log."""
    path = tmp_path / "credentials.yaml"
    path.write_text("openai_api_key: sk-live-secret: typo\n")
    with pytest.raises(ConfigError) as exc:
        read_yaml(path, what="credentials")
    message = str(exc.value)
    assert "sk-live-secret" not in message
    assert "not valid YAML" in message
    assert "line 1" in message
    assert "column" in message


def test_invalid_utf8_is_a_config_error(tmp_path):
    path = tmp_path / "x.yaml"
    path.write_bytes(b"\xff")
    with pytest.raises(ConfigError, match="not valid UTF-8"):
        read_yaml(path)


def test_non_string_keys_are_rejected_recursively(tmp_path):
    path = tmp_path / "x.yaml"
    path.write_text("a:\n  1: x\n")
    with pytest.raises(ConfigError, match="non-string key"):
        read_yaml(path)


def test_an_unhashable_key_is_a_config_error_not_a_crash(tmp_path):
    """A list key cannot be a dict key; the reader must refuse it, not raise
    TypeError from inside the loader."""
    path = tmp_path / "x.yaml"
    path.write_text("? [a, b]\n: x\n")
    with pytest.raises(ConfigError, match="non-string key"):
        read_yaml(path)


def test_duplicate_keys_are_rejected(tmp_path):
    path = tmp_path / "x.yaml"
    path.write_text("a: 1\na: 2\n")
    with pytest.raises(ConfigError, match="duplicate key"):
        read_yaml(path)


def test_scalars_follow_the_yaml_12_core_rules(tmp_path):
    """Bool-like words and leading-zero numbers stay text; true/false, ints and
    floats keep their types. A secret written ``yes`` must not become True."""
    path = tmp_path / "x.yaml"
    path.write_text(
        "yes_value: yes\n"
        "no_value: no\n"
        "on_value: on\n"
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
    raw = read_yaml(path)
    assert raw["yes_value"] == "yes"
    assert raw["no_value"] == "no"
    assert raw["on_value"] == "on"
    assert raw["off_value"] == "off"
    assert raw["leading"] == "0123"
    assert raw["clock"] == "12:34"
    assert raw["date"] == "2026-01-01"
    assert raw["truth"] is True
    assert raw["count"] == 8192
    assert raw["ratio"] == 0.2
    assert raw["exponent"] == 1000.0
    assert raw["hex"] == 16


def test_a_recursive_alias_is_a_config_error(tmp_path):
    path = tmp_path / "x.yaml"
    path.write_text("a: &x [*x]\n")
    with pytest.raises(ConfigError):
        read_yaml(path)


def test_write_round_trips_and_preserves_modes(tmp_path):
    path = tmp_path / "config.yaml"
    table = {
        "provider": {
            "glm": {
                "type": "openai",
                "model": {"glm-5.3": {"id": "glm-4.5", "params": {"max_tokens": 8192}}},
            }
        }
    }
    write_yaml(path, table)
    assert read_yaml(path) == table
    if os.name != "nt":
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
        path.chmod(0o640)
        write_yaml(path, {"provider": {}})
        assert stat.S_IMODE(path.stat().st_mode) == 0o640
    else:
        write_yaml(path, {"provider": {}})
    assert not list(tmp_path.glob(".*.tmp"))


def test_write_then_read_keeps_tricky_strings(tmp_path):
    """The writer must quote exactly what the reader would re-type. PyYAML's
    stock dumper follows YAML 1.1, who calls ``1e3`` a string, while the
    reader calls it a float; a credential written that way would come back a
    number and be rejected."""
    path = tmp_path / "x.yaml"
    values = [
        "yes",
        "no",
        "on",
        "off",
        "true",
        "null",
        "~",
        "0123",
        "12:34",
        "2026-01-01",
        "0o17",
        "0b101",
        "0x1f",
        "1e3",
        "1E3",
        "1.0",
        "1_000",
        "+1",
        "-1",
        ".inf",
        ".nan",
        "",
        "a: b",
        "#hash",
    ]
    table = {"v": {f"k{i}": value for i, value in enumerate(values)}}
    write_yaml(path, table)
    assert read_yaml(path) == table


def test_a_non_string_credential_value_is_rejected(coco_home):
    write_yaml(credentials_file(), {"openai_api_key": 123})
    with pytest.raises(ConfigError, match="must be a string"):
        load_credentials()
