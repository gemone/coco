"""The agent's panels: the approval bar, the session picker and the model
menu, contributed to the front.

``agent-panels`` is the plugin. The front resolves a panel by its name when
the gate asks -- a registry read it makes per request, so setup order is
nobody's problem -- and renders the view the panel returns. The panel itself
never touches a widget: its ``open`` is the first view, its ``submit`` answers
through the host. For the approval that answer is the verdict: ``allow``
approves, any other value refuses, and the front takes the bar down. For the
sessions and the model menu the answer is a line: the chosen row's
``/sessions <id>`` or ``/model <provider>/<model>`` rides the drive's own
command path, which reloads, remembers and repaints. The model menu's add rows
answer with a form view the front renders in place -- again over a rejected
save -- and a saved form sends the new selection's line and reports it.
"""

import math
from collections.abc import Mapping
from datetime import datetime
from typing import Any

from coco.agent.catalogue import CatalogueError, ModelChoice, ProviderInfo, choices, providers
from coco.agent.provider import ECHO_IMPL
from coco.api import (
    PanelAction,
    PanelField,
    PanelHost,
    PanelOption,
    PanelPlugin,
    PanelView,
    Sessions,
)
from coco.api.context import Context
from coco.api.errors import CocoError, DiscoveryError
from coco.api.hooks import hookimpl
from coco.api.provider import Model
from coco.core import registry
from coco.core.config import load
from coco.core.discovery import plugins
from coco.core.paths import config_file, project_config_file
from coco.core.yaml import read_yaml, write_yaml

#: The approval panel's address: the name the front's gate asks for.
APPROVAL = "approval"

#: The three answers the approval bar's buttons carry.
ALLOW = "allow"
DENY = "deny"
ALWAYS = "always"

#: The sessions panel's address: the name a bare ``/sessions`` opens.
SESSIONS = "sessions"

#: The picker's first row: a fresh conversation, the drive's ``/sessions new``.
NEW = "new"

#: The model panel's address: the name a bare ``/model`` opens.
MODEL = "model"

#: The profile panel's address: the name a bare ``/profile`` opens. Choosing a
#: row restarts the session under that profile -- an assembly is solved once,
#: so switching profiles is a restart, not a reload.
PROFILE = "profile"

#: The model menu's last row: the form that adds a whole new provider.
ADD = "add"

#: The prefix of the per-provider add rows' values; the provider's name follows.
ADD_MODEL = "add:"


def _turn_count(turns: int) -> str:
    """`n turns`, singular without the s."""
    return "1 turn" if turns == 1 else f"{turns} turns"


def _session_stamp(updated: str) -> str:
    """The picker row's stamp: MM-dd HH:mm out of the stored timestamp; the
    raw text when it does not parse."""
    try:
        moment = datetime.fromisoformat(updated)
    except ValueError:
        return updated
    return moment.strftime("%m-%d %H:%M")


class ApprovalPanel:
    """The gate's question as a bar view, answered through the host.

    ``open`` renders the question with its three actions -- allow, bound to
    the ``approve`` key, deny to ``refuse``, and always to ``always`` (allow
    this tool for the rest of the run). ``submit`` turns the pressed value
    into the pending ask's verdict and closes the bar: ``always`` goes through
    the host's own seam, ``allow`` approves, anything else refuses, so an
    unknown value never approves.
    """

    name = APPROVAL

    def open(self, ctx: Context, payload: str | None = None) -> PanelView:
        return PanelView(
            kind="bar",
            title=APPROVAL,
            question=str(payload or ""),
            actions=(
                PanelAction(ALLOW, "allow", "approve", tone="success"),
                PanelAction(DENY, "deny", "refuse", tone="error"),
                PanelAction(ALWAYS, "always", "always"),
            ),
        )

    async def submit(self, ctx: Context, value: str | Mapping[str, str], host: PanelHost) -> None:
        if value == ALWAYS:
            host.always()
        else:
            host.answer(value == ALLOW)


class SessionsPanel:
    """The saved sessions as a picker view, switched through the host.

    ``open`` lists what the store has, newest first as the store orders it,
    under a ``(new session)`` row; the ids stay off the rows and ride the
    options as their values. Without a store the profile persists nothing,
    and the view says so. ``submit`` sends the chosen row's ``/sessions <id>``
    -- ``/sessions new`` for the first -- the same line a typed switch takes,
    and closes. The store is read here, on the front's thread, where the
    drive touches it; the list is never carried across a thread.
    """

    name = SESSIONS

    def open(self, ctx: Context, payload: str | None = None) -> PanelView:
        store = ctx.try_select(Sessions)
        if store is None:
            return PanelView(kind="info", title=SESSIONS, body="session persistence is off")
        rows = [PanelOption("(new session)", NEW)]
        rows.extend(
            PanelOption(
                f"{_session_stamp(info.updated)}  {info.title} ({_turn_count(info.turns)})",
                info.id,
            )
            for info in store.list_sessions()
        )
        return PanelView(kind="options", title=SESSIONS, options=tuple(rows))

    async def submit(self, ctx: Context, value: str | Mapping[str, str], host: PanelHost) -> None:
        host.send(f"/sessions {value}")


def _provider_entry(raw: Any, provider: str) -> Any:
    """The provider table one configuration layer holds, or None."""
    if not isinstance(raw, dict):
        return None
    section = raw.get("provider")
    if not isinstance(section, dict):
        return None
    return section.get(provider)


def _parse_params(text: str) -> dict[str, Any]:
    """Parse the form's ``key=value,...`` field into request parameters.

    Values read as integers, floats and booleans; everything else stays a
    string. Empty entries and entries without a key are rejected: they are
    typos, not parameters.
    """
    params: dict[str, Any] = {}
    if not text.strip():
        return params
    for segment in text.split(","):
        segment = segment.strip()
        if not segment:
            raise ValueError("params: empty entry")
        key, separator, value = segment.partition("=")
        key = key.strip()
        if not separator or not key:
            raise ValueError(f"params: expected key=value, got {segment!r}")
        if key == "id":
            raise ValueError("params: 'id' is set by the model id field")
        params[key] = _parse_value(value.strip())
    return params


def _parse_value(value: str) -> Any:
    """One parameter value: boolean, integer or float when it reads as one."""
    if value in ("true", "false"):
        return value == "true"
    try:
        return int(value)
    except ValueError:
        pass
    try:
        number = float(value)
    except ValueError:
        return value
    return number if math.isfinite(number) else value


def _adapter_types() -> tuple[str, ...]:
    """The adapter names a new provider may use: every discovered plugin
    that provides ``Model``, by implementation name, sorted for display."""
    try:
        found = plugins()
    except DiscoveryError:
        return ()
    names = {
        impl
        for discovered in found.values()
        for capability, impl in discovered.cls.provides
        if capability is Model and impl != ECHO_IMPL
    }
    return tuple(sorted(names))


def _context_root(ctx: Context | None) -> Any:
    """The assembly's project root when it names one, else the process cwd."""
    if ctx is not None and getattr(ctx, "project", None) is not None:
        return getattr(ctx, "root", None)
    return None


def _catalogue(
    ctx: Context | None = None,
) -> tuple[tuple[ModelChoice, ...], tuple[ProviderInfo, ...]]:
    """The configured models and providers, read from configuration now.

    A catalogue that does not parse reads as empty: the menu still opens --
    the add form is the way out of a broken configuration -- and the front
    reports the catalogue's own error at setup.
    """
    try:
        root = _context_root(ctx)
        config = (load() if root is None else load(root)).plugin_config
        return choices(config), providers(config)
    except (CatalogueError, CocoError):
        return (), ()


def _reject(
    under: str | None,
    provider: str,
    type_name: str,
    name: str,
    model_id: str,
    found_choices: tuple[ModelChoice, ...],
    found_providers: tuple[ProviderInfo, ...],
    types: tuple[str, ...],
) -> str | None:
    """The first problem with the form's fields, or None when it can save.

    ``under`` is the provider the form adds a model under; ``None`` is the
    form that adds a whole provider, and validates the connection fields.
    """
    if under is None:
        if not provider:
            return "provider: required"
        if "/" in provider:
            return "provider: must not contain '/'"
        if any(info.name == provider for info in found_providers):
            return f"provider {provider!r} already exists"
        if not type_name:
            return "type: required"
        if type_name not in types:
            known = ", ".join(types) or "none"
            return f"type: unknown adapter {type_name!r}; available: {known}"
    if not name:
        return "model name: required"
    if "/" in name:
        return "model name: must not contain '/'"
    if any(choice.provider == provider and choice.name == name for choice in found_choices):
        return f"{provider}/{name} already exists"
    if not model_id:
        return "model id: required"
    return None


def _persist(
    provider: str,
    name: str,
    model_id: str,
    *,
    under: str | None,
    type_name: str,
    url: str,
    secret: str,
    params: dict[str, Any],
    ctx: Context | None = None,
) -> str:
    """One merged rewrite of the configuration layer that owns the provider.

    The layers merge one level deep, so the project layer's provider table
    replaces the user layer's whole table. A model added to the shadowed
    user table would never be read; the form therefore writes wherever the
    provider already lives, and puts a new provider in the user file. The
    form writes no credential: ``secret`` is only a credential's name --
    the value goes into ``credentials.yaml`` through ``coco secret set``.
    ``under`` is None for a new provider, whose table is written whole.
    """
    root = _context_root(ctx)
    project_path = project_config_file() if root is None else project_config_file(root)
    project_raw = read_yaml(project_path, what="project configuration")
    user_path = config_file()
    user_raw = read_yaml(user_path, what="configuration")
    if _provider_entry(project_raw, provider) is not None:
        path, raw = project_path, project_raw
    else:
        path, raw = user_path, user_raw
    section = raw.setdefault("provider", {})
    if not isinstance(section, dict):
        raise ValueError("provider: not a table")
    if under is None:
        if (
            _provider_entry(project_raw, provider) is not None
            or _provider_entry(user_raw, provider) is not None
        ):
            raise ValueError(f"provider {provider!r} already exists")
        section[provider] = {
            "type": type_name,
            **({"url": url} if url else {}),
            **({"secret": secret} if secret else {}),
        }
    provider_table = section.get(provider)
    if not isinstance(provider_table, dict):
        raise ValueError(f"provider {provider!r} is no longer configured")
    models = provider_table.setdefault("model", {})
    if not isinstance(models, dict):
        raise ValueError(f"provider.{provider}.model: not a table")
    if name in models:
        raise ValueError(f"{provider}/{name} already exists")
    entry: dict[str, Any] = {"id": model_id}
    if params:
        entry["params"] = params
    models[name] = entry
    write_yaml(path, raw)
    return f"{provider}/{name}"


class ModelPanel:
    """The configured models as a menu view, switched through the host; the
    add rows as a form view.

    ``open`` reads the catalogue afresh -- the configuration may have changed
    since the menu last opened -- and lists every configured model, the active
    one marked as current (``payload`` is the selection the front hands over),
    then one add-model row per configured provider and a final row that adds a
    whole new provider. Echo is a development adapter: a hand-written provider
    using it stays callable through ``/model`` but is never offered. A
    catalogue that does not parse still opens, on the add row alone.

    ``submit`` sends a model row's ``/model provider/model`` -- the same line
    a typed switch takes, so the drive reloads, remembers and repaints -- and
    closes. An add row answers a ``form`` view the front re-renders in place.
    A form comes back as a mapping of its fields: ``_save`` validates it, and
    a rejected form is the same view again with the reason; a saved one writes
    the configuration, sends the new selection's line and reports
    ``selected provider/model``. The two forms are told apart by the
    ``provider`` field, which only the new-provider form carries; the provider
    an add-model form writes under is the one its row named, kept from the
    submit that asked for the form.
    """

    name = MODEL

    def __init__(self) -> None:
        #: The provider the form the panel last rendered adds a model under;
        #: None for the form that adds a whole provider.
        self._under: str | None = None

    def open(self, ctx: Context, payload: str | None = None) -> PanelView:
        found_choices, found_providers = _catalogue(ctx)
        rows = [
            PanelOption(choice.label, choice.selection, current=choice.selection == payload)
            for choice in found_choices
            if choice.type != ECHO_IMPL
        ]
        rows.extend(
            PanelOption(f"add model · {provider.name}", f"{ADD_MODEL}{provider.name}")
            for provider in found_providers
            if provider.type != ECHO_IMPL
        )
        rows.append(PanelOption("add provider…", ADD))
        return PanelView(kind="options", title=MODEL, options=tuple(rows))

    async def submit(
        self, ctx: Context, value: str | Mapping[str, str], host: PanelHost
    ) -> str | PanelView | None:
        if isinstance(value, Mapping):
            return self._save(value, host, ctx)
        if value == ADD:
            self._under = None
        elif value.startswith(ADD_MODEL):
            self._under = value[len(ADD_MODEL) :]
        else:
            host.send(f"/model {value}")
            return None
        return self._form({})

    def _form(self, values: Mapping[str, str], error: str = "") -> PanelView:
        """The add form as a view: a model under ``self._under``, or a whole
        new provider with its connection fields first when that is None.
        ``values`` prefills the fields -- what the user typed, on a rejected
        save -- and ``error`` is the reason the save was rejected, shown
        under the fields."""
        fields: list[PanelField] = []
        if self._under is None:
            types = ", ".join(_adapter_types()) or "(no adapters discovered)"
            fields.extend(
                (
                    PanelField("provider", "provider", values.get("provider", ""), "glm"),
                    PanelField("type", "type", values.get("type", ""), types),
                    PanelField("url", "base url (optional)", values.get("url", ""), "(adapter default)"),
                    PanelField("secret", "secret name (optional)", values.get("secret", ""), "glm_api_key"),
                )
            )
        fields.extend(
            (
                PanelField("name", "model name", values.get("name", ""), "glm-5.3"),
                PanelField("model", "model id", values.get("model", ""), "glm-4.5"),
                PanelField(
                    "params",
                    "params (optional, key=value,...)",
                    values.get("params", ""),
                    "max_tokens=8192, temperature=0.7",
                ),
            )
        )
        title = "add provider" if self._under is None else f"add model · {self._under}"
        return PanelView(kind="form", title=title, fields=tuple(fields), error=error)

    def _save(
        self,
        form: Mapping[str, str],
        host: PanelHost,
        ctx: Context | None = None,
    ) -> str | PanelView:
        """Validate the form, write the configuration, then select the new
        model; the form stays up over any problem.

        The configuration is re-read whole and re-written whole, so sections
        the form knows nothing about survive. The write happens here, on the
        front's own thread, where the drive reads the same two small files.
        """
        under = self._under if "provider" not in form else None
        provider = under or ""
        type_name = ""
        url = ""
        secret = ""
        if under is None:
            provider = form.get("provider", "").strip()
            type_name = form.get("type", "").strip()
            url = form.get("url", "").strip()
            secret = form.get("secret", "").strip()
        name = form.get("name", "").strip()
        model_id = form.get("model", "").strip()
        raw_params = form.get("params", "").strip()
        found_choices, found_providers = _catalogue(ctx)
        error = _reject(
            under,
            provider,
            type_name,
            name,
            model_id,
            found_choices,
            found_providers,
            _adapter_types() if under is None else (),
        )
        params: dict[str, Any] = {}
        if error is None:
            try:
                params = _parse_params(raw_params)
            except ValueError as exc:
                error = str(exc)
        if error is not None:
            return self._form(form, error)
        try:
            selection = _persist(
                provider,
                name,
                model_id,
                under=under,
                type_name=type_name,
                url=url,
                secret=secret,
                params=params,
                ctx=ctx,
            )
        except Exception as exc:  # a broken or unwritable file must not kill the front
            return self._form(form, f"cannot save: {exc}")
        host.send(f"/model {selection}")
        return f"selected {selection}"


class ProfilePanel:
    """The installed profiles as a picker, chosen through a restart.

    ``open`` lists every visible profile -- the user's, ``core.profile_paths``'
    and the bundled ones -- and marks the active one. ``submit`` sends
    ``/profile <name>``, the same line a typed switch takes; the drive
    persists it and restarts the process, because an assembly is solved once
    and re-solving it is a restart, not a reload.
    """

    name = PROFILE

    def open(self, ctx: Context, payload: str | None = None) -> PanelView:
        try:
            root = _context_root(ctx)
            config = load() if root is None else load(root)
        except CocoError:
            config = None
        active = config.core.profile if config is not None else None
        try:
            found = registry.profile_files(config)
        except CocoError as exc:
            return PanelView(kind="info", title=PROFILE, body=f"cannot list profiles: {exc}")
        rows = tuple(
            PanelOption(name, name, current=name == active) for name in sorted(found)
        )
        if not rows:
            return PanelView(kind="info", title=PROFILE, body="no profiles are installed")
        return PanelView(kind="options", title=PROFILE, options=rows)

    async def submit(
        self, ctx: Context, value: str | Mapping[str, str], host: PanelHost
    ) -> str | PanelView | None:
        if isinstance(value, str):
            host.send(f"/profile {value}")
        return None


class AgentPanels(PanelPlugin):
    """The ``agent-panels`` plugin: the approval panel, the sessions picker,
    the model menu and the profile picker."""

    def __init__(self) -> None:
        self._approval = ApprovalPanel()
        self._sessions = SessionsPanel()
        self._model = ModelPanel()
        self._profile = ProfilePanel()

    @hookimpl
    def panels(self) -> tuple[ApprovalPanel | SessionsPanel | ModelPanel | ProfilePanel, ...]:
        return (self._approval, self._sessions, self._model, self._profile)
