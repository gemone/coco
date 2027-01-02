"""The agent's built-in slash commands, contributed through the extension
point.

The drive dispatches them like any plugin command; only the front's bare
``/model`` interception and the drive built-ins (``model``, ``reload``,
``quit``) live outside this plugin.
"""

import json
from collections.abc import Mapping
from typing import Any

from coco.agent import state
from coco.agent.capabilities import Toolset
from coco.api.commands import CommandPlugin
from coco.api.config import AppConfig
from coco.api.context import Context
from coco.api.hooks import hookimpl
from coco.api.models import Session
from coco.api.provider import ModelSpec
from coco.core.config import load
from coco.core.paths import config_file, project_config_file
from coco.core.yaml import read_yaml, write_yaml

#: The listing has no turn behind it, while the tools hook requires the
#: conversation and resolved model a turn runs with. These placeholders name
#: what is true -- there is no conversation and no model selection -- so a
#: contributor that specializes on either still answers for a context.
_LISTING_SESSION = Session(id="(listing)")
_LISTING_SPEC = ModelSpec(id="(listing)")

#: The argument that clears the effort instead of setting one: levels are
#: provider-defined, so no fixed vocabulary can name "unset" safely.
_CLEAR = "-"

#: The runtime's built-in slash commands the drive and front dispatch without a
#: plugin command: projected as ``Command`` resources alongside plugin commands.
RUNTIME_COMMANDS: tuple[tuple[str, str], ...] = (
    ("model", "switch the model, or pick one"),
    ("profile", "switch the active profile"),
    ("changes", "review the files changed this turn"),
    ("reload", "reload config and credentials"),
    ("new", "start a fresh session"),
    ("sessions", "list, switch or start saved sessions"),
    ("fork", "branch the conversation into a new session"),
    ("compact", "fold old turns into a summary"),
    ("quit", "leave the session"),
)


class ToolsCommand:
    """``/tools``: the toolset the model may call, one line per tool."""

    name = "tools"
    summary = "list the toolset the model may call"

    async def run(self, ctx: Context, arguments: str) -> str | None:
        toolset = ctx.try_select(Toolset)
        if toolset is not None:
            # The loop owns the effective toolset: the aggregation with the
            # profile's exclusions applied.
            tools = toolset.tools(ctx, _LISTING_SESSION, _LISTING_SPEC)
        else:
            caller = getattr(ctx.hook, "tools", None)
            contributed = (
                caller(session=_LISTING_SESSION, spec=_LISTING_SPEC)
                if caller is not None
                else ()
            )
            tools = tuple(tool for batch in contributed for tool in batch)
        if not tools:
            return "(no tools)"
        return "\n".join(
            f"{tool.name}  ro" if tool.read_only else tool.name for tool in tools
        )


class ConfigCommand:
    """``/config``: the effective merged configuration snapshot.

    The output is what the configuration files state -- ``core`` and ``select``
    from the current app config, and the merged plugin tables of the assembly
    verbatim; empty sections are omitted. Keys a section omits are not filled
    from plugin defaults, so a plugin's built-in default applies where its
    section is silent. Arguments are ignored: the whole snapshot is always the
    answer.
    """

    name = "config"
    summary = "show the effective configuration"

    async def run(self, ctx: Context, arguments: str) -> str | None:
        config = getattr(ctx, "app_config", None)
        if config is None:
            config = load()
        return _snapshot(config, ctx.plugin_tables())


def _snapshot(config: AppConfig, tables: Mapping[str, Any]) -> str:
    """The merged config as indented YAML-ish text, empty sections omitted."""
    lines = ["core:", f"  profile: {config.core.profile}"]
    if config.select:
        lines.append("select:")
        lines.extend(
            f"  {capability}: {implementation}"
            for capability, implementation in config.select.items()
        )
    if tables:
        for name, section in tables.items():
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


class EffortCommand:
    """``/effort [provider/model] [level|-]``: the model's reasoning effort.

    Levels are provider-defined parameters, not a closed vocabulary: whatever
    the model's API accepts is written through. With no arguments the command
    reports the remembered selection's effort. One argument is a level for
    that selection, or a selection to inspect; two are a selection and a
    level; ``-`` removes the parameter. The write goes to whichever layer owns
    the provider, the same choice the model form makes, and takes effect on
    ``/reload``.
    """

    name = "effort"
    summary = "show or set the current model's reasoning effort"

    async def run(self, ctx: Context, arguments: str) -> str | None:
        parts = arguments.split()
        if len(parts) > 2:
            return "usage: /effort [provider/model] [level|-]"
        selection: str | None = None
        level: str | None = None
        if len(parts) == 1:
            if "/" in parts[0]:
                selection = parts[0]
            else:
                level = parts[0]
        elif len(parts) == 2:
            selection, level = parts
        if selection is None:
            selection = state.read_selection()
        if selection is None:
            return "no model selected; run /model <provider>/<model> first, or pass provider/model"
        provider, _, name = selection.partition("/")
        if not provider or not name:
            return f"invalid selection {selection!r}; expected provider/model"

        project_path = project_config_file()
        project_raw = read_yaml(project_path, what="project configuration")
        user_path = config_file()
        user_raw = read_yaml(user_path, what="configuration")
        if _model_entry(project_raw, provider, name) is not None:
            path, raw = project_path, project_raw
        else:
            path, raw = user_path, user_raw
        entry = _model_entry(raw, provider, name)
        if entry is None:
            return f"{selection} is not configured"
        params = entry.get("params")
        if not isinstance(params, dict):
            params = {}
        if level is None:
            current = params.get("reasoning_effort", "(unset)")
            return f"{selection}: reasoning_effort {current}"
        if level == _CLEAR:
            params.pop("reasoning_effort", None)
        else:
            params["reasoning_effort"] = level
        if params:
            entry["params"] = params
        else:
            entry.pop("params", None)
        write_yaml(path, raw)
        shown = "unset" if level == _CLEAR else level
        return f"{selection}: reasoning_effort {shown}; run /reload to apply"


def _model_entry(raw: Mapping[str, Any], provider: str, name: str) -> dict[str, Any] | None:
    """The model's configuration entry in one file, or ``None``."""
    providers = raw.get("provider")
    if not isinstance(providers, dict):
        return None
    table = providers.get(provider)
    if not isinstance(table, dict):
        return None
    models = table.get("model")
    if not isinstance(models, dict):
        return None
    entry = models.get(name)
    return entry if isinstance(entry, dict) else None


class BuiltinCommands(CommandPlugin):
    """The agent's built-in command set."""

    @hookimpl
    def commands(self) -> tuple[ToolsCommand, ConfigCommand, EffortCommand]:
        return (ToolsCommand(), ConfigCommand(), EffortCommand())

