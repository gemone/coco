"""Core mechanism: resolution, ownership, configuration.

Everything here runs without instantiating a runtime — the core's whole claim is
that these answers are computable and checkable on their own.
"""

import inspect
from typing import Annotated, Any, Literal

import anyio
import anyio.lowlevel
import msgspec
import pytest
from coco.api import errors
from coco.api.config import AppConfig, Section
from coco.api.errors import (
    CapabilityNotFound,
    CocoError,
    ConfigError,
    ContractViolation,
    DependencyCycle,
    DependencyMissing,
    DiscoveryError,
)
from coco.api.plugin import Plugin
from coco.core import discovery, registry, sections
from coco.core.config import load
from coco.core.context import RealContext
from coco.core.plan import plan_for
from coco.core.registry import ProfileDefinition, plugin_names
from coco.core.resolve import Plan, solve
from conftest import (
    ChatTransport,
    Loop,
    NeedsTransport,
    Transport,
    discovered,
    entry,
    plan_from,
    plan_of,
    real_ctx,
)

pytestmark = pytest.mark.anyio

# --- resolution: the static half --------------------------------------------


def test_empty_assembly_is_a_success():
    """A profile with no plugins resolves to an empty plan, not an error."""
    plan = plan_from({}, profile="empty")
    assert plan.order == () and plan.selected == {}


def test_missing_requirement_names_the_capability():
    with pytest.raises(DependencyMissing) as exc:
        plan_from(discovered(loops=NeedsTransport))
    assert "ChatTransport" in str(exc.value)


def test_cycle_is_rejected():
    """Two plugins requiring each other have no setup order; resolution says so
    instead of looping."""
    class P1(Plugin):
        provides = ((ChatTransport, "a"),)
        requires = (Loop,)

    class P2(Plugin):
        provides = ((Loop, "b"),)
        requires = (ChatTransport,)

    with pytest.raises(DependencyCycle):
        plan_from(discovered(p1=P1, p2=P2))


def test_provider_is_ordered_before_consumer():
    plan = plan_from(discovered(c=NeedsTransport, p=Transport))
    assert [e.key for e in plan.order] == ["p", "c"]


def test_two_plugins_claiming_one_implementation_name_is_rejected():
    """Implementation names are unique per capability: with two claimants,
    `select` could not say which one it meant."""

    class One(Plugin):
        provides = ((Loop, "l"),)

    class Two(Plugin):
        provides = ((Loop, "l"),)

    with pytest.raises(ContractViolation) as exc:
        plan_from(discovered(one=One, two=Two), select={"Loop": "l"})
    assert "claimed by both" in str(exc.value)


def test_select_naming_an_unknown_implementation_is_rejected():
    with pytest.raises(CapabilityNotFound) as exc:
        plan_from(discovered(a=NeedsTransport, b=Transport), select={"Loop": "nope"})
    assert "has no provider" in str(exc.value)
    assert "l" in str(exc.value), "the error must name what is available"


def test_select_for_a_capability_this_profile_does_not_use_is_ignored():
    """`select` is global. A key for a capability another profile uses must not
    fail this one -- only a key that no discovered plugin mentions is a typo."""
    found = discovered(a=NeedsTransport, b=Transport)
    plan = solve(["b"], found, AppConfig(select={"Loop": "l"}), "p")

    assert plan.selected == {ChatTransport: "t"}


def test_two_implementations_without_a_select_stay_unselected():
    """Several implementations and no `select`: the capability has no
    default. Named selection is the normal path, so nothing is forced; the
    single-provider capability is still auto-selected."""
    class Alt(Plugin):
        provides = ((Loop, "other"),)

    plan = plan_from(discovered(a=NeedsTransport, b=Transport, c=Alt))

    assert plan.selected == {ChatTransport: "t"}


def test_a_select_still_chooses_among_several_implementations():
    class Alt(Plugin):
        provides = ((Loop, "other"),)

    plan = plan_from(discovered(a=NeedsTransport, b=Transport, c=Alt), select={"Loop": "other"})

    assert plan.selected == {ChatTransport: "t", Loop: "other"}


def test_two_capabilities_with_the_same_name_are_rejected():
    """`select` addresses a capability by its class name, so two different
    protocols sharing one name could not be told apart."""
    SameName = type("ChatTransport", (), {})

    class A(Plugin):
        provides = ((ChatTransport, "a"),)

    class B(Plugin):
        provides = ((SameName, "b"),)

    with pytest.raises(ContractViolation) as exc:
        plan_from(discovered(a=A, b=B))
    assert "both named" in str(exc.value)


def test_setup_order_ties_break_on_profile_order():
    """The ready queue is kept in profile order: ``n`` becomes ready while ``t``
    is still pending, yet ``c`` -- earlier in the profile -- is set up first once
    ``t`` unblocks it. Setup order of independent plugins is observable, so the
    answer must not depend on queue arrival."""
    class L(Plugin):
        provides = ((Loop, "l"),)

    class C(Plugin):
        requires = (Loop, ChatTransport)

    class N(Plugin):
        requires = (Loop,)

    plan = plan_from(discovered(l=L, t=Transport, c=C, n=N))

    assert [e.key for e in plan.order] == ["l", "t", "c", "n"]


def test_a_plugin_declaring_one_implementation_twice_is_rejected():
    """A declaration typo -- one plugin listing the same capability and name
    twice in ``provides`` -- is refused, not silently accepted and auto-selected."""
    class Dup(Plugin):
        provides = ((Loop, "l"), (Loop, "l"))

    with pytest.raises(ContractViolation) as exc:
        plan_from(discovered(d=Dup))

    assert "more than once" in str(exc.value)


def test_a_select_key_nobody_mentions_is_rejected():
    """A `select` key no discovered plugin mentions is a typo and fails, even
    though the profile itself never uses that capability. (A key another profile
    does use is ignored -- pinned by
    `test_select_for_a_capability_this_profile_does_not_use_is_ignored`.)"""
    with pytest.raises(CapabilityNotFound) as exc:
        plan_from(discovered(p=Transport), select={"Ghost": "x"})

    assert "names no capability" in str(exc.value)


# --- capability lookup -------------------------------------------------------


def test_an_explicit_name_bypasses_the_operator_select():
    """`select(cap, name)` with an explicit name ignores the operator's
    `select`: the plugin asked for exactly that implementation. The operator's
    choice still answers the nameless form."""

    class A(Plugin):
        provides = ((Loop, "a"),)

    class B(Plugin):
        provides = ((Loop, "b"),)

    from_a, from_b = object(), object()
    ctx = RealContext(
        plan=plan_from(discovered(a=A, b=B), select={"Loop": "a"}), config=AppConfig()
    )
    with ctx.installing("a"):
        ctx.provide(Loop, "a", from_a)
    with ctx.installing("b"):
        ctx.provide(Loop, "b", from_b)

    assert ctx.select(Loop, "b") is from_b, "the explicit name won over select"
    assert ctx.select(Loop) is from_a, "the operator's selection answers the default"


def test_try_select_returns_none_before_the_provider_is_set_up():
    """`try_select` cannot tell "this capability does not exist" from "its
    plugin has not been set up yet": before any setup, both are None, not an
    error."""
    ctx = real_ctx(Transport)

    assert ctx.try_select(ChatTransport) is None
    assert ctx.try_select(ChatTransport, "t") is None


def test_select_without_a_default_names_the_registered_implementations():
    """No `select` and several implementations: the nameless form has no
    answer, and the error says so instead of guessing."""
    class A(Plugin):
        provides = ((Loop, "a"),)

    class B(Plugin):
        provides = ((Loop, "b"),)

    ctx = RealContext(plan=plan_from(discovered(a=A, b=B)), config=AppConfig())
    with ctx.installing("a"):
        ctx.provide(Loop, "a", object())
    with ctx.installing("b"):
        ctx.provide(Loop, "b", object())

    with pytest.raises(CapabilityNotFound) as exc:
        ctx.select(Loop)

    assert str(exc.value) == "no default Loop selected; name one of: a, b"


def test_select_with_nothing_registered_keeps_the_old_message():
    ctx = real_ctx()

    with pytest.raises(CapabilityNotFound) as exc:
        ctx.select(ChatTransport)

    assert str(exc.value) == "nothing registered for ChatTransport in this profile"


# --- ownership: the part core cannot delegate -------------------------------


def test_undeclared_provide_is_rejected():
    """`provides` is what makes `select` checkable before setup, so registering
    a name that was never declared has to fail loudly."""
    ctx = real_ctx()
    with ctx.installing("sneaky"), pytest.raises(ContractViolation):
        ctx.provide(ChatTransport, "x", object())


def test_double_provide_is_rejected():
    """One (capability, name) slot is one registration: a second provide of the
    same slot is refused instead of silently replacing the first owner's object."""
    ctx = real_ctx(Transport)
    first, second = object(), object()

    with ctx.installing("Transport"):
        ctx.provide(ChatTransport, "t", first)
        with pytest.raises(ContractViolation) as exc:
            ctx.provide(ChatTransport, "t", second)

    assert "already provided" in str(exc.value)
    assert ctx.select(ChatTransport, "t") is first, "the first registration survived"


def test_nested_installing_is_rejected():
    """`installing` names the owner every registration is charged to; nesting it
    would attribute the inner block's work to the wrong plugin, so the inner
    entry raises."""
    ctx = real_ctx()

    with ctx.installing("a"), pytest.raises(RuntimeError) as exc, ctx.installing("b"):
        pass

    assert "reentrant" in str(exc.value)


async def test_disposal_undoes_only_the_named_plugin():
    ctx = real_ctx(Transport, NeedsTransport)
    calls = []

    with ctx.installing("Transport"):
        ctx.provide(ChatTransport, "t", object())
        ctx.on_shutdown(lambda: calls.append("Transport"))
    with ctx.installing("NeedsTransport"):
        ctx.provide(Loop, "l", object())
        ctx.on_shutdown(lambda: calls.append("NeedsTransport"))

    problems = await ctx.dispose("Transport")

    assert problems == []
    assert calls == ["Transport"], "the named plugin's shutdown callback did not run"
    assert ctx.try_select(ChatTransport, "t") is None, "capability survived disposal"
    assert ctx.try_select(Loop, "l") is not None, "disposal reached a plugin it was not asked about"


async def test_a_failing_cleanup_does_not_abort_the_others():
    ctx = real_ctx()
    order = []

    def boom():
        raise RuntimeError("boom")

    with ctx.installing("p"):
        ctx.on_shutdown(lambda: order.append("first"))
        ctx.on_shutdown(boom)
        ctx.on_shutdown(lambda: order.append("last"))

    problems = await ctx.dispose("p")

    assert order == ["last", "first"], "callbacks run LIFO and all of them run"
    assert len(problems) == 1 and "boom" in problems[0]


async def test_an_async_shutdown_callback_is_awaited():
    """``on_shutdown`` accepts a coroutine function: dispose waits for it to
    finish before moving on."""
    done = anyio.Event()

    async def cleanup() -> None:
        await anyio.lowlevel.checkpoint()
        done.set()

    ctx = real_ctx()
    with ctx.installing("p"):
        ctx.on_shutdown(cleanup)

    problems = await ctx.dispose("p")

    assert problems == [], "the async callback ran to completion"
    assert done.is_set()


# --- configuration ----------------------------------------------------------


def test_plugin_sections_pass_through_and_typos_do_not(coco_home):
    """Unknown top-level sections are a plugin's own namespace. The config root
    is the relocated one -- the same lever a container would use. That a typo
    inside a known section fails is pinned by
    `test_an_unknown_key_inside_a_known_section_is_rejected`."""
    (coco_home / "config.yaml").write_text("myplugin:\n  option: 1\n")
    assert load().plugin_config == {"myplugin": {"option": 1}}


def test_a_user_profile_shadows_the_bundled_one(coco_home):
    # Through the environment, not a patched constant: that is how a real
    # relocation happens, so the test also covers the resolution itself.
    (coco_home / "profiles").mkdir()
    (coco_home / "profiles" / "default.yaml").write_text("plugins: [x, y]\n")

    assert plugin_names("default") == ["x", "y"]


def test_a_plugin_list_that_is_not_a_list_is_rejected(coco_home):
    """`plugins: xy` is a string, and `list("xy")` would silently mangle it
    into two plugin names: the profile is rejected instead."""
    (coco_home / "profiles").mkdir()
    (coco_home / "profiles" / "that.yaml").write_text("plugins: xy\n")

    with pytest.raises(ConfigError) as exc:
        plugin_names("that")

    assert "list of strings" in str(exc.value)

    (coco_home / "profiles" / "that.yaml").write_text("plugins: [a, 2]\n")
    with pytest.raises(ConfigError) as exc:
        plugin_names("that")

    assert "list of strings" in str(exc.value), "a non-string entry is the same mistake"


# --- layering ---------------------------------------------------------------


def test_a_project_layer_overrides_the_global_one(tmp_path, coco_home, monkeypatch):
    """Low to high: the user's config, then the project's. A later layer replaces
    the entry of the same name and merges at the section level."""
    project = tmp_path / "project"
    project.mkdir()
    (coco_home / "config.yaml").write_text("core:\n  profile: from-user\nmyplugin:\n  a: 1\n")
    (project / ".coco").mkdir()
    (project / ".coco" / "config.yaml").write_text("core:\n  profile: from-project\n")
    monkeypatch.chdir(project)

    config = load()

    assert config.core.profile == "from-project"
    assert config.plugin_config == {"myplugin": {"a": 1}}, "sections do not shadow each other"


def test_a_higher_layer_omitting_a_key_leaves_the_lower_layers_value(tmp_path, coco_home, monkeypatch):
    """Sections merge field by field: a key the higher layer does not mention
    survives, so a project override cannot erase the rest of the user's table.
    Pinned on `select` -- a novel key in `[core]` would be a typo, which the
    unknown-key test rejects."""
    project = tmp_path / "project"
    project.mkdir()
    (coco_home / "config.yaml").write_text("select:\n  Chat: a\nmyplugin:\n  a: 1\n")
    (project / ".coco").mkdir()
    (project / ".coco" / "config.yaml").write_text("select:\n  Loop: x\n")
    monkeypatch.chdir(project)

    config = load()

    assert config.select == {"Chat": "a", "Loop": "x"}, (
        "the project's key arrived, and the user's key survived the project layer omitting it"
    )
    assert config.plugin_config == {"myplugin": {"a": 1}}


# --- import ----------------------------------------------------------------------


def test_imported_documents_merge_before_the_importing_file(coco_home):
    """``import:`` pulls other documents in. Theirs merge first, a later entry
    overriding an earlier one; the importing file's own keys override all of
    them -- through the same one-level merge the layers use."""
    (coco_home / "a.yaml").write_text("core:\n  profile: from-a\nselect:\n  Chat: a\n  Loop: l\n")
    (coco_home / "b.yaml").write_text("core:\n  profile: from-b\n")
    (coco_home / "config.yaml").write_text("import: [a.yaml, b.yaml]\nselect:\n  Chat: main\n")

    config = load()

    assert config.core.profile == "from-b", "a later import overrides an earlier one"
    assert config.select == {"Chat": "main", "Loop": "l"}, (
        "the importing file's key won, and the import's other key survived"
    )


def test_a_glob_import_expands_in_sorted_order(coco_home):
    """A pattern entry expands to its matches sorted by name, so which file
    wins does not depend on the directory's order; non-matching files stay out."""
    parts = coco_home / "config.d"
    parts.mkdir()
    (parts / "c.yaml").write_text("myplugin:\n  from: c\n  only_c: 1\n")
    (parts / "a.yaml").write_text("myplugin:\n  from: a\n")
    (parts / "b.yaml").write_text("myplugin:\n  from: b\n")
    (parts / "notes.txt").write_text("not: yaml\n")
    (coco_home / "config.yaml").write_text("import: ['config.d/*.yaml']\n")

    assert load().plugin_config == {"myplugin": {"from": "c", "only_c": 1}}


def test_a_glob_import_that_matches_nothing_imports_nothing(coco_home):
    (coco_home / "config.yaml").write_text("import: ['config.d/*.yaml']\nmyplugin:\n  a: 1\n")

    assert load().plugin_config == {"myplugin": {"a": 1}}


def test_a_missing_explicit_import_is_a_config_error(coco_home):
    """A plain entry names one file: a missing one is a typo, refused -- never
    read as the empty document a missing layer is."""
    (coco_home / "config.yaml").write_text("import: [missing.yaml]\n")

    with pytest.raises(ConfigError) as exc:
        load()

    assert str(exc.value) == f"{coco_home / 'config.yaml'}: imported path does not exist: missing.yaml"


def test_an_import_cycle_names_the_chain(coco_home):
    (coco_home / "a.yaml").write_text("import: [b.yaml]\n")
    (coco_home / "b.yaml").write_text("import: [a.yaml]\n")
    (coco_home / "config.yaml").write_text("import: [a.yaml]\n")

    with pytest.raises(ConfigError) as exc:
        load()

    a, b = (coco_home / "a.yaml").resolve(), (coco_home / "b.yaml").resolve()
    assert str(exc.value) == f"import cycle: {a} -> {b} -> {a}"


def test_an_import_that_is_not_a_list_of_strings_is_rejected(coco_home):
    for bad in ("import: config.d/*.yaml\n", "import: [a.yaml, 2]\n"):
        (coco_home / "config.yaml").write_text(bad)

        with pytest.raises(ConfigError, match="import must be a list of strings"):
            load()


def test_the_import_key_never_reaches_the_result(coco_home):
    """``import`` is the reader's instruction, not a section: consumed in the
    importing file and in an imported one alike, so no plugin sees it."""
    (coco_home / "a.yaml").write_text("import: []\n")
    (coco_home / "config.yaml").write_text("import: [a.yaml]\n")

    assert "import" not in load().plugin_config


def test_an_absolute_import_is_rejected(coco_home):
    """Entries are relative to the importing file. An absolute one is refused
    in both forms alike -- a plain path would otherwise work where a pattern
    cannot, and either would escape the layer's directory. Windows spellings
    are refused on every host, since a shared config may be read there."""
    (coco_home / "a.yaml").write_text("core:\n  profile: a\n")
    entries = (
        "/etc/coco/*.yaml",
        str(coco_home / "a.yaml"),
        r"C:\config\*.yaml",
        "C:/config/a.yaml",
        r"\\server\share\a.yaml",
        r"\root\a.yaml",
        "C:a.yaml",
        r"C:\missing\*.yaml",
    )

    for entry in entries:
        (coco_home / "config.yaml").write_text(f"import: ['{entry}']\n")

        with pytest.raises(ConfigError, match="import must be relative to the importing file"):
            load()


def test_an_unsupported_glob_pattern_is_a_config_error(coco_home, monkeypatch):
    """A pattern the platform's ``glob`` cannot expand is reported as a config
    error, not an implementation exception leaking out of the loader."""
    import pathlib

    def unsupported(self, pattern):
        raise NotImplementedError("pattern not supported")

    monkeypatch.setattr(pathlib.Path, "glob", unsupported)
    (coco_home / "config.yaml").write_text("import: ['config.d/*.yaml']\n")

    with pytest.raises(ConfigError, match="unsupported import pattern"):
        load()


def test_an_imported_plugin_section_flows_into_plugin_config(coco_home):
    (coco_home / "plugins.yaml").write_text("myplugin:\n  option: 1\n")
    (coco_home / "config.yaml").write_text("import: [plugins.yaml]\n")

    assert load().plugin_config == {"myplugin": {"option": 1}}


def test_each_import_resolves_beside_its_own_file(coco_home, tmp_path, monkeypatch):
    """An imported file's imports are relative to *that* file, and the project
    layer's imports sit in the project's own directory: a nested import and a
    project-layer relative path land in the same merged document."""
    project = tmp_path / "project"
    (project / ".coco" / "deeper").mkdir(parents=True)
    (project / ".coco" / "deeper" / "leaf.yaml").write_text("myplugin:\n  b: 2\n")
    (project / ".coco" / "extra.yaml").write_text("import: [deeper/leaf.yaml]\nmyplugin:\n  a: 1\n")
    (project / ".coco" / "config.yaml").write_text("import: [./extra.yaml]\n")
    monkeypatch.chdir(project)

    assert load().plugin_config == {"myplugin": {"a": 1, "b": 2}}


def test_the_layer_merge_sits_on_top_of_the_imports(coco_home, tmp_path, monkeypatch):
    project = tmp_path / "project"
    (project / ".coco").mkdir(parents=True)
    (coco_home / "a.yaml").write_text("core:\n  profile: imported\n")
    (coco_home / "config.yaml").write_text("import: [a.yaml]\n")
    (project / ".coco" / "config.yaml").write_text("core:\n  profile: project\n")
    monkeypatch.chdir(project)

    assert load().core.profile == "project"


def test_an_imported_file_is_read_with_the_same_guards(coco_home):
    """A malformed import is a configuration error naming the imported file,
    exactly like any other file the core reads."""
    (coco_home / "a.yaml").write_text("a: 1\na: 2\n")
    (coco_home / "config.yaml").write_text("import: [a.yaml]\n")

    with pytest.raises(ConfigError, match="duplicate key") as exc:
        load()

    assert str(coco_home / "a.yaml") in str(exc.value)


def test_a_plugin_section_split_across_files_validates_as_one(coco_home):
    """A section assembled from several files is one table by the time the plan
    converts it: the declared struct sees the merged whole, not a fragment."""
    (coco_home / "nudge.yaml").write_text("Declared:\n  label: split\n")
    (coco_home / "config.yaml").write_text("import: [nudge.yaml]\nDeclared:\n  no_progress_nudge: 2\n")

    config = load()
    ctx = RealContext(plan=plan_of(Declared, config=config), config=config)
    with ctx.installing("Declared"):
        assert ctx.config(Nudge) == Nudge(no_progress_nudge=2, label="split")


def test_a_plugin_sees_only_its_own_config():
    """Config sections are namespaced by plugin key: one plugin must never read
    another's options, and a plugin with no section gets an empty mapping."""
    seen: dict[str, object] = {}

    class Reader(Plugin):
        async def setup(self, ctx):
            seen["plugin"] = ctx.plugin
            seen["config"] = dict(ctx.config())

    config = AppConfig(plugin_config={"Reader": {"opt": 1}, "other": {"secret": 2}})
    ctx = real_ctx(Reader, config=config)

    anyio.run(_setup_once, ctx, Reader)
    assert seen == {"plugin": "Reader", "config": {"opt": 1}}


async def _setup_once(ctx, cls):
    with ctx.installing("Reader"):
        await cls().setup(ctx)


def test_config_outside_setup_raises():
    """`config()` is a setup-time door: outside setup there is no plugin the
    question could be about, so asking is a ContractViolation, not a silently
    wrong answer."""
    with pytest.raises(ContractViolation):
        real_ctx().config()


def test_plugin_name_is_empty_outside_setup():
    """`plugin` answers the installing key while setup runs and is empty
    otherwise, so a stale name can never be mistaken for one's own."""
    assert real_ctx().plugin == ""


def test_a_bad_value_names_the_field(coco_home):
    """Validation runs once, after merging, so the message carries the field path."""
    (coco_home / "config.yaml").write_text("select:\n  chat: 1\n")

    with pytest.raises(ConfigError) as exc:
        load()
    assert "select" in str(exc.value)


def test_an_unknown_key_inside_a_known_section_is_rejected(coco_home):
    """Unknown top-level sections are plugin namespace, but a typo inside a
    section the core owns is a hard error naming the misspelled field."""
    (coco_home / "config.yaml").write_text("core:\n  profil: x\n")

    with pytest.raises(ConfigError) as exc:
        load()
    assert "profil" in str(exc.value)


# --- declared configuration sections ------------------------------------------


class Nudge(Section, frozen=True):
    """A declared section with one constrained field: the shape every
    rejection below is written against."""

    no_progress_nudge: Annotated[int, msgspec.Meta(ge=1)] = 10
    label: str = ""


class Declared(Plugin):
    config_spec = Nudge


def _solve(*classes: type, plugin_config: dict[str, Any]) -> Plan:
    """Solve these classes' plan against a config carrying these sections."""
    found = discovered(**{c.__name__: c for c in classes})
    return solve(list(found), found, AppConfig(plugin_config=plugin_config), "p")


def test_a_declared_section_is_validated_at_plan_time():
    """The plan converts every listed plugin's section through its declared
    struct, so a value under a constraint fails before any setup runs, naming
    the plugin and carrying msgspec's own field path."""
    with pytest.raises(ConfigError) as exc:
        _solve(Declared, plugin_config={"Declared": {"no_progress_nudge": 0}})

    assert "plugin 'Declared' configuration failed validation" in str(exc.value)
    assert "$.no_progress_nudge" in str(exc.value)


def test_every_failing_plugin_is_named_in_one_error():
    """One ConfigError names every bad section, not just the first: the
    operator fixes them in one pass."""

    class Second(Plugin):
        config_spec = Nudge

    with pytest.raises(ConfigError) as exc:
        _solve(
            Declared,
            Second,
            plugin_config={"Declared": {"no_progress_nudge": 0}, "Second": {"label": 3}},
        )

    message = str(exc.value)
    assert "plugin 'Declared'" in message and "plugin 'Second'" in message
    assert message.count("configuration failed validation") == 2


def test_a_section_that_is_not_a_table_is_a_configuration_error():
    """`Declared: yes` is a string where the section's table is expected: the
    message says so, in the same shape as any other failing section."""
    junk: dict[str, Any] = {"Declared": "yes"}

    with pytest.raises(ConfigError) as exc:
        _solve(Declared, plugin_config=junk)

    assert "plugin 'Declared'" in str(exc.value)
    assert "Expected `object`, got `str`" in str(exc.value)


def test_a_structural_error_keeps_precedence_over_a_bad_section():
    """The conversion is the plan's last step: a missing provider is reported
    even when the plugin's section is bad too."""

    class Needy(Declared):
        requires = (ChatTransport,)

    with pytest.raises(DependencyMissing):
        _solve(Needy, plugin_config={"Needy": {"no_progress_nudge": 0}})


def test_an_undeclared_plugin_passes_its_section_through_verbatim():
    """A plugin without a config_spec is the adoption path: whatever the
    operator wrote is what it reads, unconverted."""

    class Plain(Plugin):
        pass

    junk: dict[str, Any] = {"Plain": {"anything": [1, "x", None]}}
    ctx = RealContext(plan=_solve(Plain, plugin_config=junk), config=AppConfig(plugin_config=junk))

    with ctx.installing("Plain"):
        assert ctx.config() == {"anything": [1, "x", None]}


def test_the_spec_form_hands_back_the_frozen_instance():
    """`ctx.config(Spec)` is the converted section: defaults applied, a numeric
    string coerced, the instance frozen."""
    section: dict[str, Any] = {"Declared": {"no_progress_nudge": "3"}}
    ctx = RealContext(plan=_solve(Declared, plugin_config=section), config=AppConfig(plugin_config=section))

    with ctx.installing("Declared"):
        assert ctx.config(Nudge) == Nudge(no_progress_nudge=3, label="")
        with pytest.raises(AttributeError):
            ctx.config(Nudge).label = "x"  # pyright: ignore[reportAttributeAccessIssue]


def test_an_absent_section_is_the_structs_defaults():
    """A declared plugin with no section in the config reads the struct's
    defaults: the defaults are the effective values, not a missing-table error."""
    ctx = real_ctx(Declared)

    with ctx.installing("Declared"):
        assert ctx.config(Nudge) == Nudge()


def test_the_raw_door_is_closed_for_a_declared_plugin():
    """One door per plugin: a declared plugin reading the raw table would read
    past its declared types, so the call is refused and points at the struct."""
    ctx = real_ctx(Declared)

    with ctx.installing("Declared"), pytest.raises(ContractViolation, match=r"ctx\.config\(Nudge\)"):
        ctx.config()


def test_naming_a_struct_the_plugin_did_not_declare_is_a_violation():
    """The spec form has no ad-hoc conversion path: a struct the plugin did not
    declare is refused, naming both the ask and the declaration."""

    class Other(Section, frozen=True):
        x: int = 0

    ctx = real_ctx(Declared)

    with ctx.installing("Declared"), pytest.raises(ContractViolation) as exc:
        ctx.config(Other)

    assert "Other" in str(exc.value) and "Nudge" in str(exc.value)


def test_the_spec_form_is_setup_only_too():
    """Outside setup the spec form is refused for the setup-only reason, not
    for a declared-struct mismatch: the message pins which guard fired."""
    with pytest.raises(ContractViolation, match="only available during plugin setup"):
        real_ctx(Declared).config(Nudge)


def test_construction_validates_the_declared_sections():
    """The context converts the plan's tables itself, so one built against a
    plan whose tables fail validation fails at construction, with the error
    the plan raises. The plan is built by hand for it: a solved one would have
    refused the same tables first."""
    bad: dict[str, Any] = {"Declared": {"no_progress_nudge": 0}}
    solved = plan_of(Declared)
    plan = Plan(order=solved.order, selected=solved.selected, profile=solved.profile, plugin_config=bad)

    with pytest.raises(ConfigError, match="Declared"):
        RealContext(plan=plan, config=AppConfig())


def test_a_config_spec_that_is_not_a_struct_is_a_contract_violation():
    """A declaration the core cannot convert is the plugin's bug, not the
    operator's configuration: a ContractViolation naming the plugin."""

    class Broken(Plugin):
        config_spec = int  # pyright: ignore[reportAssignmentType]

    with pytest.raises(ContractViolation, match=r"Broken.*not a msgspec\.Struct"):
        plan_of(Broken)


def test_reload_converts_the_new_sections_before_swapping_them_in(coco_home):
    """Reload picks up a rewritten section; one that fails validation raises
    and leaves the old snapshot -- config and converted sections alike."""
    (coco_home / "config.yaml").write_text("Declared:\n  label: first\n")
    ctx = real_ctx(Declared)
    with ctx.installing("Declared"):
        assert ctx.config(Nudge).label == "", "the snapshot the context was built with"

    ctx.reload()
    with ctx.installing("Declared"):
        assert ctx.config(Nudge).label == "first"

    (coco_home / "config.yaml").write_text("Declared:\n  no_progress_nudge: 0\n")
    with pytest.raises(ConfigError):
        ctx.reload()
    with ctx.installing("Declared"):
        assert ctx.config(Nudge) == Nudge(label="first"), "a failed reload keeps the old snapshot"


# --- profiles carry configuration --------------------------------------------


def _profile(coco_home, name: str, text: str) -> None:
    """One user profile file under the relocated config home."""
    (coco_home / "profiles").mkdir(exist_ok=True)
    (coco_home / "profiles" / f"{name}.yaml").write_text(text)


def _plan(coco_home, profile: str) -> Plan:
    """The plan for ``profile`` with ``Declared`` discovered, over the files
    ``coco_home`` holds."""
    return plan_for(load(), profile=profile, discovered=discovered(Declared=Declared))


def test_the_profiles_section_is_a_core_section(coco_home):
    """``profiles:`` is known to the core: it is read into ``AppConfig.profiles``
    and never passes through as a plugin's table."""
    (coco_home / "config.yaml").write_text("profiles:\n  mine:\n    Declared:\n      label: x\n")

    config = load()

    assert config.profiles == {"mine": {"Declared": {"label": "x"}}}
    assert "profiles" not in config.plugin_config


def test_a_profile_file_carries_sections_into_the_plan(coco_home):
    """Every top-level key beside ``plugins`` is a section the profile carries:
    the plan's tables hold it, merged under the global ones."""
    _profile(coco_home, "mine", "plugins: [Declared]\nDeclared:\n  label: carried\n")
    (coco_home / "config.yaml").write_text("Declared:\n  no_progress_nudge: 3\n")

    plan = _plan(coco_home, "mine")

    assert plan.plugin_config == {"Declared": {"label": "carried", "no_progress_nudge": 3}}


def test_the_global_sections_beat_what_the_profile_carries(coco_home):
    _profile(coco_home, "mine", "plugins: [Declared]\nDeclared:\n  label: carried\n")
    (coco_home / "config.yaml").write_text("Declared:\n  label: global\n")

    assert _plan(coco_home, "mine").plugin_config["Declared"]["label"] == "global"


def test_a_profile_override_beats_the_global_sections_for_that_profile_alone(coco_home):
    """``profiles.<name>`` is the top layer, and only while that profile runs:
    the same section stays global for every other profile."""
    _profile(coco_home, "mine", "plugins: [Declared]\n")
    _profile(coco_home, "other", "plugins: [Declared]\n")
    (coco_home / "config.yaml").write_text(
        "Declared:\n  label: global\nprofiles:\n  mine:\n    Declared:\n      label: override\n"
    )

    assert _plan(coco_home, "mine").plugin_config["Declared"]["label"] == "override"
    assert _plan(coco_home, "other").plugin_config["Declared"]["label"] == "global"


def test_an_override_for_a_plugin_the_profile_does_not_install_is_rejected(coco_home):
    """An override nobody would read is a mistake, not a no-op: the plan names
    the plugin and the profile, before any section is converted -- the bad
    value beside it is not what gets reported."""
    _profile(coco_home, "mine", "plugins: [Declared]\n")
    (coco_home / "config.yaml").write_text(
        "profiles:\n  mine:\n    Declared:\n      no_progress_nudge: 0\n    Ghost:\n      a: 1\n"
    )

    with pytest.raises(ConfigError) as exc:
        _plan(coco_home, "mine")

    assert str(exc.value) == "profile 'mine' overrides plugin 'Ghost', which it does not install"


def test_an_override_under_a_profile_that_does_not_exist_is_rejected(coco_home):
    """The ``profiles`` section is global: a name that is no registered profile
    fails every plan, naming the ghost and the profiles that do exist."""
    _profile(coco_home, "mine", "plugins: []\n")
    (coco_home / "config.yaml").write_text("profiles:\n  ghost:\n    Declared:\n      label: x\n")

    with pytest.raises(ConfigError) as exc:
        _plan(coco_home, "mine")

    assert str(exc.value).startswith("profile 'ghost' does not exist; available: ")
    assert "default" in str(exc.value) and "mine" in str(exc.value), "the registered ones are named"


def test_a_carried_section_that_is_not_a_table_is_rejected(coco_home):
    _profile(coco_home, "mine", "plugins: [Declared]\nDeclared: yes\n")

    with pytest.raises(ConfigError) as exc:
        _plan(coco_home, "mine")

    assert str(exc.value) == "profile 'mine': section 'Declared' must be a table"


def test_plugin_names_reads_the_listing_and_profile_the_whole_file(coco_home):
    """``plugin_names`` keeps both of its spellings, over ``profile``, which
    also hands back the carried sections."""
    _profile(coco_home, "mine", "plugins: [a, b]\nDeclared:\n  label: carried\n")
    files = registry.profile_files()

    assert plugin_names("mine") == ["a", "b"]
    assert plugin_names("mine", files) == ["a", "b"]
    assert registry.profile("mine", files) == ProfileDefinition(
        plugins=["a", "b"], carried={"Declared": {"label": "carried"}}
    )


def test_profile_paths_directories_are_searched_between_user_and_bundled(
    coco_home, tmp_path
):
    """``core.profile_paths`` names extra directories, relative to the config
    home or absolute: searched after the user's own and before the bundled
    package, in the declared order. A missing one is skipped; the user's own
    profile shadows an extra one, and an earlier entry shadows a later."""
    (coco_home / "extras").mkdir()
    (coco_home / "extras" / "from-extra.yaml").write_text("plugins: [first]\n")
    (coco_home / "extras" / "dup.yaml").write_text("plugins: [first]\n")
    absolute = tmp_path / "elsewhere"
    absolute.mkdir()
    (absolute / "from-absolute.yaml").write_text("plugins: []\n")
    (absolute / "dup.yaml").write_text("plugins: [second]\n")
    _profile(coco_home, "from-extra", "plugins: [user]\n")
    (coco_home / "config.yaml").write_text(
        f"core:\n  profile_paths: [extras, {absolute}, missing-dir]\n"
    )

    config = load()
    files = registry.profile_files(config)

    assert config.core.profile_paths == ["extras", str(absolute), "missing-dir"]
    assert registry.plugin_names("from-absolute", files) == []
    assert registry.plugin_names("dup", files) == ["first"], "the first directory to ship it wins"
    assert registry.plugin_names("from-extra", files) == ["user"], "the user's own shadows an extra"
    assert "default" in files, "the bundled profiles are still there"
    plan = plan_for(config, profile="from-extra", discovered=discovered(user=Plugin))
    assert [entry.key for entry in plan.order] == ["user"]


def test_the_context_hands_out_the_plan_tables_not_the_config(coco_home):
    """The plan's tables are the single source: the context converts those, so
    the top of the chain -- the profile's own override, over the global table
    -- reaches the plugin, and a table sitting on the config beside the plan
    is not consulted."""
    _profile(coco_home, "mine", "plugins: [Declared]\n")
    (coco_home / "config.yaml").write_text(
        "Declared:\n  label: global\nprofiles:\n  mine:\n    Declared:\n      label: override\n"
    )
    beside = AppConfig(plugin_config={"Declared": {"label": "beside the plan"}})

    ctx = RealContext(plan=_plan(coco_home, "mine"), config=beside)

    assert ctx.plugin_tables() == {"Declared": {"label": "override"}}
    with pytest.raises(TypeError):
        ctx.plugin_tables()["Declared"] = {}  # type: ignore[index]

    with ctx.installing("Declared"):
        assert ctx.config(Nudge) == Nudge(label="override")


def test_reload_merges_the_chain_again_before_swapping_it_in(coco_home):
    """Reload re-reads the config and the profile file alike and merges them
    the way the plan did, before anything is swapped: a carried section the
    operator rewrote is picked up beside the global one, and a section that
    fails validation raises and leaves the old snapshot in place."""
    _profile(coco_home, "mine", "plugins: [Declared]\nDeclared:\n  label: first\n")
    ctx = RealContext(plan=_plan(coco_home, "mine"), config=load())
    with ctx.installing("Declared"):
        assert ctx.config(Nudge).label == "first"

    _profile(coco_home, "mine", "plugins: [Declared]\nDeclared:\n  label: second\n")
    (coco_home / "config.yaml").write_text("Declared:\n  no_progress_nudge: 2\n")
    ctx.reload()
    assert ctx.plugin_tables()["Declared"] == {"label": "second", "no_progress_nudge": 2}
    with ctx.installing("Declared"):
        assert ctx.config(Nudge) == Nudge(no_progress_nudge=2, label="second"), "both files re-read"

    (coco_home / "config.yaml").write_text("Declared:\n  no_progress_nudge: 0\n")
    with pytest.raises(ConfigError):
        ctx.reload()
    assert ctx.plugin_tables()["Declared"] == {"label": "second", "no_progress_nudge": 2}
    with ctx.installing("Declared"):
        assert ctx.config(Nudge) == Nudge(no_progress_nudge=2, label="second"), (
            "a failed reload keeps the old snapshot"
        )


# --- exclusive profiles -------------------------------------------------------


class CodePrompt(Plugin):
    """Bound to the ``code`` profile: any other profile that installs it fails."""

    exclusive_profiles = ("code",)


def test_a_plugin_bound_to_other_profiles_refuses_the_assembly(coco_home):
    """The binding is checked at planning, naming the plugin and both profile
    names; in a bound profile the same plugin installs. A driver's injection
    joins the listing, so it is held to the binding alike."""
    _profile(coco_home, "code", "plugins: [code-prompt]\n")
    _profile(coco_home, "agent", "plugins: [code-prompt]\n")
    found = discovered(**{"code-prompt": CodePrompt})

    plan = plan_for(load(), profile="code", discovered=found)
    assert [e.key for e in plan.order] == ["code-prompt"]

    with pytest.raises(ConfigError) as exc:
        plan_for(load(), profile="agent", discovered=found)
    assert str(exc.value) == (
        "plugin 'code-prompt' is exclusive to profile 'code'; profile 'agent' cannot install it"
    )

    _profile(coco_home, "bare", "plugins: []\n")
    with pytest.raises(ConfigError, match="profile 'bare' cannot install it"):
        plan_for(load(), profile="bare", extra={"code-prompt": entry("code-prompt", CodePrompt)})


def test_a_plugin_bound_to_several_profiles_names_them_all(coco_home):
    class Reviewer(Plugin):
        exclusive_profiles = ("code", "review")

    _profile(coco_home, "review", "plugins: [p]\n")
    _profile(coco_home, "agent", "plugins: [p]\n")
    found = discovered(p=Reviewer)

    assert [e.key for e in plan_for(load(), profile="review", discovered=found).order] == ["p"]

    with pytest.raises(ConfigError) as exc:
        plan_for(load(), profile="agent", discovered=found)
    assert str(exc.value) == (
        "plugin 'p' is exclusive to profiles 'code', 'review'; profile 'agent' cannot install it"
    )


def test_an_unbound_plugin_installs_wherever_it_is_listed(coco_home):
    _profile(coco_home, "agent", "plugins: [p]\n")

    plan = plan_for(load(), profile="agent", discovered=discovered(p=Plugin))

    assert [e.key for e in plan.order] == ["p"]


def test_a_structural_error_keeps_precedence_over_an_exclusive_binding():
    """The binding is checked once the structure is solved: a missing provider
    is reported as that, with the binding still violated beside it."""

    class Bound(CodePrompt):
        requires = (Loop,)

    with pytest.raises(DependencyMissing):
        plan_from(discovered(bound=Bound), profile="agent")


def test_an_exclusive_binding_that_is_not_a_tuple_of_names_is_a_violation():
    """A declaration the core cannot read a profile out of is the plugin's bug,
    whatever profile installs it."""

    class Bound(Plugin):
        exclusive_profiles = "code"  # pyright: ignore[reportAssignmentType]

    with pytest.raises(ContractViolation, match=r"Bound.*not a tuple of profile names"):
        plan_of(Bound)


# --- the definition surface ---------------------------------------------------


def test_definition_renders_one_row_per_field():
    """``definition`` reads the spec through ``msgspec.inspect.type_info`` --
    annotations are never re-evaluated -- and renders one row per field: type,
    default and constraints as operator-readable text."""
    class Rule(msgspec.Struct, frozen=True):
        command: str
        path: str = ""

    class Spec(Section, frozen=True):
        must: str
        enabled: bool = True
        nudge: Annotated[int, msgspec.Meta(ge=1, le=3)] = 2
        ratio: Annotated[float, msgspec.Meta(gt=0)] = 0.8
        mode: Literal["a", "b"] = "a"
        rule: str | Rule = ""
        tags: list[str] = msgspec.field(default_factory=list)
        labels: dict[str, int] = msgspec.field(default_factory=dict)
        free: dict[str, Any] = msgspec.field(default_factory=dict)
        label: str = "x"

    rows = {row.name: row for row in sections.definition(Spec)}

    assert rows["enabled"].type == "<bool>" and rows["enabled"].default == "true"
    assert rows["enabled"].constraints == ""
    assert rows["nudge"].type == "<int>"
    assert rows["nudge"].constraints == ">= 1, <= 3"
    assert rows["nudge"].default == "2"
    assert rows["ratio"].type == "<float>"
    assert rows["ratio"].constraints == "> 0"
    assert rows["ratio"].default == "0.8"
    assert rows["mode"].type == '"a" | "b"'
    assert rows["mode"].default == "a"
    assert rows["rule"].type == "str | Rule", "a struct union member keeps its class name"
    assert rows["rule"].constraints == ""
    assert rows["tags"].type == "list<str>" and rows["tags"].default == "[]"
    assert rows["labels"].type == "dict<str, int>"
    assert rows["free"].type == "dict<str, any>"
    assert rows["free"].default == "{}"
    assert rows["must"].default == "<required>"
    assert rows["label"].type == "<str>" and rows["label"].default == "x", (
        "a string default renders verbatim"
    )


# --- the plugin contract -----------------------------------------------------


def test_wants_is_soft_and_does_not_change_the_order():
    """``wants`` declares an interest, not a requirement: resolution must not
    order anything by it, so a missing wanted capability is the plugin's own
    problem to handle with ``try_select``."""

    class Soft(Plugin):
        wants = (ChatTransport,)

    plan = plan_from(discovered(s=Soft, c=NeedsTransport, p=Transport))

    assert [e.key for e in plan.order] == ["s", "p", "c"], (
        "the provider still precedes the hard consumer; the soft want changes nothing"
    )


# --- secrets -----------------------------------------------------------------


def _ctx_with_credentials(coco_home, content: str) -> RealContext:
    (coco_home / "credentials.yaml").write_text(content)
    return real_ctx()


def test_secret_reads_the_credentials_file(coco_home):
    ctx = _ctx_with_credentials(coco_home, 'api_key: sk-123\nretries: "3"\n')

    assert ctx.secret("api_key") == "sk-123"
    assert ctx.secret("retries") == "3", "credentials are strings"


def test_a_non_string_credential_is_rejected(coco_home):
    """A bare number is a configuration mistake, not a secret; the error names
    the entry and never echoes its value."""
    ctx = _ctx_with_credentials(coco_home, "retries: 3\n")
    with pytest.raises(ConfigError, match="retries"):
        ctx.secret("retries")


def test_secret_returns_none_for_missing_file_and_missing_key(coco_home):
    ctx = real_ctx()

    assert ctx.secret("anything") is None, "no credentials file at all"

    (coco_home / "credentials.yaml").write_text("other: x\n")
    ctx2 = real_ctx()
    assert ctx2.secret("anything") is None, "file exists, key does not"


def test_secret_decodes_once_per_context(coco_home):
    """The file is read on first use and kept: a second call must not re-read, so
    a later edit to the file cannot split a session's view of its own secrets."""
    ctx = _ctx_with_credentials(coco_home, "key: first\n")

    assert ctx.secret("key") == "first"

    (coco_home / "credentials.yaml").write_text("key: second\n")
    assert ctx.secret("key") == "first", "the decoded snapshot is per context"


def test_a_malformed_credentials_file_raises(coco_home):
    ctx = _ctx_with_credentials(coco_home, "key: [unclosed\n")

    with pytest.raises(ConfigError):
        ctx.secret("key")


def test_reload_re_reads_the_config_and_drops_cached_credentials(coco_home):
    """Reload refreshes data only: the same context picks up a rewritten
    config and credentials, while its plan and registrations stay in place.
    Both plugins are in the plan throughout: a raw section is served to a
    plan plugin, whichever of them the rewritten config carries a table for."""
    (coco_home / "config.yaml").write_text("one:\n  value: 1\n")
    (coco_home / "credentials.yaml").write_text("key: first\n")
    ctx = RealContext(plan=plan_from(discovered(one=Plugin, two=Plugin)), config=AppConfig())
    ctx.reload()
    with ctx.installing("one"):
        assert ctx.config() == {"value": 1}
    assert ctx.secret("key") == "first"

    (coco_home / "config.yaml").write_text("two:\n  value: 2\n")
    (coco_home / "credentials.yaml").write_text("key: second\n")
    ctx.reload()

    with ctx.installing("two"):
        assert ctx.config() == {"value": 2}
    assert ctx.secret("key") == "second"


# --- discovery ---------------------------------------------------------------


class _BrokenEntryPoint:
    """A stand-in entry point whose module fails at import."""

    def __init__(self, name: str, error: Exception) -> None:
        self.name = name
        self._error = error

    def load(self):
        raise self._error


class _PlainEntryPoint:
    """A stand-in entry point that resolves to a class, with no distribution."""

    def __init__(self, name: str, cls: type) -> None:
        self.name = name
        self._cls = cls
        self.dist = None

    def load(self):
        return self._cls


def test_a_failed_entry_point_load_is_a_discovery_error(monkeypatch):
    """An import-time failure inside a plugin module names the entry point,
    rather than vanishing into a stack trace inside importlib."""
    monkeypatch.setattr(
        discovery,
        "entry_points",
        lambda group: [_BrokenEntryPoint("ghost", RuntimeError("module exploded"))],
    )

    with pytest.raises(DiscoveryError) as exc:
        discovery.plugins()

    assert "ghost" in str(exc.value)


def test_two_distributions_claiming_one_plugin_name_is_a_discovery_error(monkeypatch):
    """The plugin key doubles as identity: profiles and the ownership ledger
    both key on it, so two distributions claiming one name stop discovery."""
    monkeypatch.setattr(
        discovery,
        "entry_points",
        lambda group: [_PlainEntryPoint("p", Transport), _PlainEntryPoint("p", Transport)],
    )

    with pytest.raises(DiscoveryError) as exc:
        discovery.plugins()

    assert "p" in str(exc.value)


def test_an_entry_point_loading_a_non_plugin_is_rejected(monkeypatch):
    """An entry point resolving to a plain class is a discovery error naming the
    entry point, not an opaque TypeError later at instantiation."""
    class NotAPlugin:
        pass

    def not_even_a_type() -> None:
        pass

    monkeypatch.setattr(
        discovery,
        "entry_points",
        lambda group: [
            _PlainEntryPoint("bad", NotAPlugin),
            # not a type at all -- the non-type conjunct is the test
            _PlainEntryPoint("worse", not_even_a_type),  # pyright: ignore[reportArgumentType]
        ],
    )

    with pytest.raises(DiscoveryError) as exc:
        discovery.plugins()

    assert "bad" in str(exc.value)
    assert "not a Plugin" in str(exc.value)


def test_the_web_fetch_entry_point_resolves_from_coco_tools():
    """The web toolset rides the merged distribution: the entry point keeps its
    ``web-fetch`` key -- profiles and ``[web-fetch]`` config sections key on it
    -- and the distribution behind it in the listing is coco-tools."""
    from coco.tools.web import WebFetchPlugin

    found = discovery.plugins()

    assert found["web-fetch"].key == "web-fetch"
    assert found["web-fetch"].dist == "coco-tools"
    assert found["web-fetch"].cls is WebFetchPlugin


# --- the error hierarchy -----------------------------------------------------


def test_every_coco_error_descends_from_cocoerror():
    """A driver reports every startup failure in one `except CocoError` -- the
    CLI leans on this at every command -- so no error class may sit outside the
    hierarchy."""
    classes = [obj for obj in vars(errors).values() if inspect.isclass(obj)]

    assert classes, "the scan found no classes; has the errors module moved?"
    for cls in classes:
        assert issubclass(cls, CocoError), cls


def test_secret_decrypts_enc_values(coco_home):
    """An enc:v1 value decrypts transparently against the machine keyfile."""
    from coco.core.crypto import encrypt, load_or_create_keyfile
    from coco.core.paths import keyfile

    key = load_or_create_keyfile(keyfile())
    (coco_home / "credentials.yaml").write_text(f'api_key: "{encrypt("sk-enc", key)}"\n')
    ctx = real_ctx()

    assert ctx.secret("api_key") == "sk-enc"


def test_a_tampered_enc_value_is_a_config_error(coco_home):
    from coco.core.crypto import encrypt, load_or_create_keyfile
    from coco.core.paths import keyfile

    key = load_or_create_keyfile(keyfile())
    value = encrypt("sk-enc", key)
    (coco_home / "credentials.yaml").write_text(f'api_key: "{value[:-4]}AAAA"\n')
    ctx = real_ctx()

    with pytest.raises(ConfigError):
        ctx.secret("api_key")
