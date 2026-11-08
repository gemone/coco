"""The agent's built-in slash commands, contributed through the extension
point.

The drive dispatches them like any plugin command; only the front's own
``/menu`` interception and the four drive built-ins (``menu``, ``model``,
``reload``, ``quit``) live outside this plugin.
"""

import json
from typing import Any

from coco.api.commands import CommandPlugin
from coco.api.config import AppConfig
from coco.api.context import Context
from coco.api.hooks import hookimpl
from coco.core.config import load


class ToolsCommand:
    """``/tools``: the aggregated toolset, one line per tool."""

    name = "tools"
    summary = "list the aggregated toolset"

    async def run(self, ctx: Context, arguments: str) -> str | None:
        caller = getattr(ctx.hook, "tools", None)
        contributed = caller() if caller is not None else ()
        tools = tuple(tool for batch in contributed for tool in batch)
        if not tools:
            return "(no tools)"
        return "\n".join(
            f"{tool.name}  ro" if tool.read_only else tool.name for tool in tools
        )


class ConfigCommand:
    """``/config``: the effective merged configuration snapshot.

    The output is what the configuration files state -- ``core``, ``select``
    and every plugin section verbatim; empty sections are omitted. Keys a
    section omits are not filled from plugin defaults, so a plugin's built-in
    default applies where its section is silent. Arguments are ignored: the
    whole snapshot is always the answer.
    """

    name = "config"
    summary = "show the effective configuration"

    async def run(self, ctx: Context, arguments: str) -> str | None:
        return _snapshot(load())


def _snapshot(config: AppConfig) -> str:
    """The merged config as indented YAML-ish text, empty sections omitted."""
    lines = ["core:", f"  profile: {config.core.profile}"]
    if config.select:
        lines.append("select:")
        lines.extend(
            f"  {capability}: {implementation}"
            for capability, implementation in config.select.items()
        )
    if config.plugin_config:
        for name, section in config.plugin_config.items():
            lines.extend(_field(name, section, 0))
    return "\n".join(lines)


def _field(key: str, value: Any, depth: int) -> list[str]:
    """One entry as indented lines: mappings nest, every other value sits on
    the key's line."""
    indent = "  " * depth
    if not isinstance(value, dict) or not value:
        return [f"{indent}{key}: {_scalar(value)}"]
    lines = [f"{indent}{key}:"]
    for name, item in value.items():
        lines.extend(_field(str(name), item, depth + 1))
    return lines


def _scalar(value: Any) -> str:
    """A leaf verbatim as text: strings as written, everything else in JSON's
    spelling for YAML's booleans, numbers, nulls and empty containers."""
    return value if isinstance(value, str) else json.dumps(value)


class BuiltinCommands(CommandPlugin):
    """The agent's built-in command set."""

    @hookimpl
    def commands(self) -> tuple[ToolsCommand, ConfigCommand]:
        return (ToolsCommand(), ConfigCommand())

