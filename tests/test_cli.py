"""The CLI and the run path, end to end.

The other test modules exercise the core and the runtime directly. These drive
the commands a user types, because the acceptance claim -- "an empty profile
starts and exits 0" -- is only true if the command does that.
"""

import os
import subprocess
import sys
import textwrap
from typing import Annotated, Literal

import msgspec
import pytest
from coco.api.config import Section
from coco.api.errors import DiscoveryError
from coco.api.plugin import Plugin
from coco.cli import app
from coco.core import discovery
from conftest import entry
from typer.testing import CliRunner

runner = CliRunner()


@pytest.fixture(autouse=True)
def _isolated_home(coco_home, monkeypatch):
    """No host config, profiles or credentials leaking into a CLI test. The
    state and data homes follow: doctor probes the homes with a mkdir, and the
    probe must not create directories in the developer's real home."""
    monkeypatch.setenv("COCO_STATE_HOME", str(coco_home / "state"))
    monkeypatch.setenv("COCO_DATA_HOME", str(coco_home / "data"))


def test_cli_imports_without_coco_agent():
    """The core distribution declares no coco-agent dependency: importing
    ``coco.cli`` must succeed when ``coco.agent`` cannot be imported."""
    script = textwrap.dedent(
        """
        import importlib.abc
        import sys

        class BlockAgent(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname == "coco.agent" or fullname.startswith("coco.agent."):
                    raise ModuleNotFoundError(f"No module named {fullname!r}", name=fullname)
                return None

        sys.meta_path.insert(0, BlockAgent())
        import coco.cli
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr


def test_ls_says_so_when_nothing_is_discovered(monkeypatch):
    monkeypatch.setattr(discovery, "plugins", dict)

    result = runner.invoke(app, ["ls"])

    assert result.exit_code == 0
    assert "no plugins discovered" in result.output


def test_ls_lists_every_discovered_plugin(monkeypatch):
    """The listing is not the empty-profile shortcut: each key, its distribution
    and its version must appear."""
    monkeypatch.setattr(
        discovery,
        "plugins",
        lambda: {
            "a.plugin": entry("a.plugin", Plugin, "dista", "1.0"),
            "b.plugin": entry("b.plugin", Plugin, "distb", "2.0"),
        },
    )

    result = runner.invoke(app, ["ls"])

    assert result.exit_code == 0
    assert "a.plugin" in result.output and "dista 1.0" in result.output
    assert "b.plugin" in result.output and "distb 2.0" in result.output


def test_doctor_solves_the_bundled_profile():
    """The one acceptance row everything else leans on: an empty assembly is a
    success, not an error."""
    result = runner.invoke(app, ["doctor"])

    assert result.exit_code == 0, result.output
    assert "default: ok (0 plugin(s))" in result.output


def test_doctor_exits_nonzero_when_a_profile_fails(coco_home):
    """A profile naming a plugin nobody provides must fail the sweep loudly."""
    (coco_home / "profiles").mkdir()
    (coco_home / "profiles" / "broken.yaml").write_text("plugins: [ghost]\n")

    result = runner.invoke(app, ["doctor"])

    assert result.exit_code == 1
    assert "broken: FAIL" in result.output
    assert "ghost" in result.output


def test_explain_reports_an_empty_plan():
    result = runner.invoke(app, ["explain", "-p", "default"])

    assert result.exit_code == 0
    assert "profile: default" in result.output
    assert "order: 0 plugin(s)" in result.output


def test_a_bad_profile_is_reported_not_raised():
    """`explain` answers "what would run"; a broken name belongs in its output
    with a nonzero exit, not as a traceback."""
    result = runner.invoke(app, ["explain", "-p", "does-not-exist"])

    assert result.exit_code == 2
    assert "does-not-exist" in result.output


def test_explain_without_p_flag_uses_the_default_profile():
    """The profile default lives on the config, not on the flag: a bare
    `explain` falls back to the bundled empty profile."""
    result = runner.invoke(app, ["explain"])

    assert result.exit_code == 0, result.output
    assert "profile: default" in result.output


def test_a_configured_paths_section_leaves_the_plan_commands_alone(coco_home):
    """`core.paths` is a core section like any other: declared homes change
    where storage lands, not what the plan commands answer."""
    (coco_home / "config.yaml").write_text("core:\n  paths:\n    state: ~/state\n    data: ~/data\n")

    explained = runner.invoke(app, ["explain"])
    assert explained.exit_code == 0, explained.output
    assert "profile: default" in explained.output

    doctored = runner.invoke(app, ["doctor"])
    assert doctored.exit_code == 0, doctored.output
    assert "default: ok" in doctored.output


def test_explain_prints_the_selected_capabilities(monkeypatch, coco_home):
    """`explain` answers "which implementation was picked": with two providers
    of one capability and a `select`, the chosen one is in the output."""
    (coco_home / "config.yaml").write_text("select:\n  SomeCap: impl-a\n")
    (coco_home / "profiles").mkdir()
    (coco_home / "profiles" / "default.yaml").write_text("plugins: [p, q]\n")

    class SomeCap:
        pass

    class P1(Plugin):
        provides = ((SomeCap, "impl-a"),)

    class P2(Plugin):
        provides = ((SomeCap, "impl-b"),)

    monkeypatch.setattr(
        discovery,
        "plugins",
        lambda: {"p": entry("p", P1), "q": entry("q", P2)},
    )

    result = runner.invoke(app, ["explain"])

    assert result.exit_code == 0, result.output
    assert "SomeCap -> impl-a" in result.output


def test_run_assembles_an_empty_profile_and_exits_cleanly():
    result = runner.invoke(app, ["run", "-p", "default"])

    assert result.exit_code == 0, result.output


# --- the CocoError guard: a startup failure is a report, not a traceback ------


def test_ls_reports_a_discovery_failure_and_exits_two(monkeypatch):
    """A CocoError out of discovery reaches the guard: the message is printed
    and the command exits 2, instead of dying with a traceback."""

    def broken() -> dict:
        raise DiscoveryError("discovery went boom")

    monkeypatch.setattr(discovery, "plugins", broken)

    result = runner.invoke(app, ["ls"])

    assert result.exit_code == 2
    assert "discovery went boom" in result.output
    assert isinstance(result.exception, SystemExit), (
        "the command must exit, not crash with the error uncaught"
    )


def test_doctor_reports_an_unreadable_config_and_exits_two(coco_home):
    """`doctor` sweeps profiles, but the config layers are read first: a file
    that is not valid YAML is a startup failure, reported like one."""
    (coco_home / "config.yaml").write_text("core: [unclosed\n")

    result = runner.invoke(app, ["doctor"])

    assert result.exit_code == 2
    assert "not valid YAML" in result.output


def test_run_reports_an_unreadable_config_and_exits_two(coco_home):
    """`run` fails before any loop starts or plugin code executes: the bad
    config is a CocoError out of `load`, not a crash inside the runtime."""
    (coco_home / "config.yaml").write_text("core: [unclosed\n")

    result = runner.invoke(app, ["run"])

    assert result.exit_code == 2
    assert "not valid YAML" in result.output


# --- a declared section that fails validation: every command reports it -------


class Nudge(Section, frozen=True):
    no_progress_nudge: Annotated[int, msgspec.Meta(ge=1)] = 10


class Declared(Plugin):
    config_spec = Nudge


@pytest.fixture
def failing_section(coco_home, monkeypatch):
    """A plugin with a declared section, listed by one profile, whose section
    in the config fails validation. The bundled default profile lists nothing
    and keeps passing: the verdict is the profile's, not the config's alone."""
    monkeypatch.setattr(discovery, "plugins", lambda: {"x": entry("x", Declared)})
    (coco_home / "profiles").mkdir()
    (coco_home / "profiles" / "bad.yaml").write_text("plugins: [x]\n")
    (coco_home / "config.yaml").write_text("x:\n  no_progress_nudge: 0\n")


def test_doctor_names_the_failing_section_and_still_sweeps_the_rest(failing_section):
    """`doctor` prints what solve raises: the profile listing the plugin fails
    with the plugin and the field named; a profile that does not list it is ok."""
    result = runner.invoke(app, ["doctor"])

    assert result.exit_code == 1
    assert "bad: FAIL — plugin 'x' configuration failed validation:" in result.output
    assert "$.no_progress_nudge" in result.output
    assert "default: ok" in result.output


def test_explain_reports_a_failing_section_and_exits_two(failing_section):
    result = runner.invoke(app, ["explain", "-p", "bad"])

    assert result.exit_code == 2
    assert "plugin 'x' configuration failed validation" in result.output


def test_run_reports_a_failing_section_and_exits_two(failing_section):
    """The failure is the plan's, so it surfaces before any setup runs."""
    result = runner.invoke(app, ["run", "-p", "bad"])

    assert result.exit_code == 2
    assert "plugin 'x' configuration failed validation" in result.output


# --- profiles carry configuration: every plan command reads the chain ---------


def test_a_section_the_profile_carries_reaches_the_plan(coco_home, monkeypatch):
    """A bad value in a profile file is the same mistake as one in config.yaml:
    the plan converts the merged table and names the plugin, whichever command
    asks for the plan."""
    monkeypatch.setattr(discovery, "plugins", lambda: {"x": entry("x", Declared)})
    (coco_home / "profiles").mkdir()
    (coco_home / "profiles" / "bad.yaml").write_text("plugins: [x]\nx:\n  no_progress_nudge: 0\n")

    explained = runner.invoke(app, ["explain", "-p", "bad"])
    assert explained.exit_code == 2
    assert "plugin 'x' configuration failed validation" in explained.output

    doctored = runner.invoke(app, ["doctor"])
    assert doctored.exit_code == 1
    assert "bad: FAIL — plugin 'x' configuration failed validation" in doctored.output


def test_an_override_of_a_plugin_the_profile_does_not_install_is_reported(coco_home):
    (coco_home / "profiles").mkdir()
    (coco_home / "profiles" / "bad.yaml").write_text("plugins: []\n")
    (coco_home / "config.yaml").write_text("profiles:\n  bad:\n    ghost:\n      a: 1\n")

    explained = runner.invoke(app, ["explain", "-p", "bad"])
    assert explained.exit_code == 2
    assert "profile 'bad' overrides plugin 'ghost', which it does not install" in explained.output

    doctored = runner.invoke(app, ["doctor"])
    assert doctored.exit_code == 1
    assert "bad: FAIL — profile 'bad' overrides plugin 'ghost'" in doctored.output
    assert "default: ok" in doctored.output, "the sweep goes on past the failing profile"


def test_an_override_under_a_profile_that_does_not_exist_fails_the_sweep(coco_home):
    """``profiles:`` is global: one ghost name fails every profile in the
    sweep, each line naming it and the profiles that do exist."""
    (coco_home / "config.yaml").write_text("profiles:\n  ghost:\n    x:\n      a: 1\n")

    result = runner.invoke(app, ["doctor"])

    assert result.exit_code == 1
    assert "default: FAIL — profile 'ghost' does not exist; available: " in result.output
    assert "agent: FAIL — profile 'ghost' does not exist" in result.output, "every profile fails alike"


def test_doctor_sweeps_a_profile_from_a_profile_paths_directory(coco_home):
    (coco_home / "extras").mkdir()
    (coco_home / "extras" / "extra.yaml").write_text("plugins: []\n")
    (coco_home / "config.yaml").write_text("core:\n  profile_paths: [extras]\n")

    result = runner.invoke(app, ["doctor"])

    assert result.exit_code == 0, result.output
    assert "extra: ok (0 plugin(s))" in result.output
    assert "default: ok" in result.output


# --- doctor probes: the homes and the secrets, never the network --------------


def test_doctor_probes_the_homes(coco_home):
    """The homes resolve through the same levers a run takes, and the one mkdir
    probe creates them: the ok lines name the resolved paths."""
    result = runner.invoke(app, ["doctor"])

    assert result.exit_code == 0, result.output
    assert f"state home {coco_home / 'state'}: ok" in result.output
    assert f"data home {coco_home / 'data'}: ok" in result.output
    assert (coco_home / "state").is_dir(), "the probe creates the state home"
    assert (coco_home / "data").is_dir(), "the probe creates the data home"


def test_doctor_fails_when_a_home_cannot_be_created(coco_home, monkeypatch):
    """A home under an existing file cannot be created: the probe fails, the
    verdict is the exit code, and the resolved path is named."""
    monkeypatch.delenv("COCO_STATE_HOME")
    blocker = coco_home / "blocker"
    blocker.write_text("not a directory\n")
    (coco_home / "config.yaml").write_text(f"core:\n  paths:\n    state: {blocker / 'under'}\n")

    result = runner.invoke(app, ["doctor"])

    assert result.exit_code == 1
    assert f"state home {blocker / 'under'}: FAIL" in result.output
    assert "data home" in result.output, "the probe continues to the second home"


def _provider_table() -> str:
    """A minimal provider entry naming one secret."""
    return "provider:\n  glm:\n    type: openai\n    secret: glm_api_key\n    url: https://example.invalid\n"


def test_doctor_warns_about_a_missing_provider_secret(coco_home):
    """A provider naming a credential the credentials file lacks draws a
    warning line; the exit stays clean because a warning is not a failure."""
    (coco_home / "config.yaml").write_text(_provider_table())

    result = runner.invoke(app, ["doctor"])

    assert result.exit_code == 0, result.output
    assert "secret 'glm_api_key' is not set (coco secret set glm_api_key)" in result.output
    assert "default: ok" in result.output


def test_doctor_is_quiet_about_a_set_provider_secret(coco_home):
    """A credential present in the credentials file draws no line at all."""
    from conftest import write_credentials

    write_credentials(coco_home, glm_api_key="sk-glm")
    (coco_home / "config.yaml").write_text(_provider_table())

    result = runner.invoke(app, ["doctor"])

    assert result.exit_code == 0, result.output
    assert "is not set" not in result.output


def test_doctor_fails_on_a_provider_table_that_cannot_be_read(coco_home):
    """An unreadable provider table is a real configuration error: FAIL line
    and exit 1, even though every profile still solves."""
    (coco_home / "config.yaml").write_text("provider:\n  glm:\n    url: https://example.invalid\n")

    result = runner.invoke(app, ["doctor"])

    assert result.exit_code == 1
    assert "providers: FAIL" in result.output
    assert "type is required" in result.output
    assert "default: ok" in result.output, "the profiles still sweep clean"


def test_doctor_fails_on_an_unreadable_credentials_file(coco_home):
    """A credentials file whose values are not strings cannot be probed: the
    doctor reports the failure instead of dying on it."""
    (coco_home / "config.yaml").write_text(_provider_table())
    (coco_home / "credentials.yaml").write_text("glm_api_key: 7\n")

    result = runner.invoke(app, ["doctor"])

    assert result.exit_code == 1
    assert "credentials: FAIL" in result.output


# --- exclusive_profiles: the binding fails every plan command ----------------


class CodePrompt(Plugin):
    """Bound to the ``code`` profile: any other profile that installs it fails."""

    exclusive_profiles = ("code",)


@pytest.fixture
def exclusive_plugin(coco_home, monkeypatch):
    """The bound plugin discovered under one key; the ``code`` profile installs
    it where it belongs, and a user ``agent`` profile shadows the bundled one
    to install it where it does not."""
    monkeypatch.setattr(
        discovery, "plugins", lambda: {"code-prompt": entry("code-prompt", CodePrompt)}
    )
    (coco_home / "profiles").mkdir()
    (coco_home / "profiles" / "code.yaml").write_text("plugins: [code-prompt]\n")
    (coco_home / "profiles" / "agent.yaml").write_text("plugins: [code-prompt]\n")


def test_doctor_names_the_profile_that_cannot_install_an_exclusive_plugin(exclusive_plugin):
    result = runner.invoke(app, ["doctor"])

    assert result.exit_code == 1
    assert (
        "agent: FAIL — plugin 'code-prompt' is exclusive to profile 'code'; "
        "profile 'agent' cannot install it"
    ) in result.output
    assert "code: ok (1 plugin(s))" in result.output
    assert "default: ok" in result.output, "the sweep goes on past the refusing profile"


def test_explain_and_run_refuse_an_exclusive_plugin_outside_its_profile(exclusive_plugin):
    explained = runner.invoke(app, ["explain", "-p", "agent"])
    assert explained.exit_code == 2
    assert "plugin 'code-prompt' is exclusive to profile 'code'; profile 'agent' cannot install it" in (
        explained.output
    )

    ran = runner.invoke(app, ["run", "-p", "agent"])
    assert ran.exit_code == 2
    assert "is exclusive to profile 'code'" in ran.output


# --- `coco explain <plugin>`: the definition surface ---------------------------

class CommandRule(msgspec.Struct, forbid_unknown_fields=True, kw_only=True, frozen=True):
    command: str
    path: str = ""


class Guard(Section, frozen=True):
    """Keep a turn moving: nudge a stalled turn once, then stop it if the
    stall persists.

    ``enabled`` turns the guard off; the nudge thresholds bound the consecutive
    rounds that count as stalled.
    """

    enabled: bool = True
    no_progress_nudge: Annotated[int, msgspec.Meta(ge=1)] = 2
    mode: Literal["guard", "off"] = "guard"
    no_progress_stop: Annotated[int, msgspec.Meta(ge=1)] = 3
    rule: str | CommandRule = ""
    notes: list[str] = msgspec.field(default_factory=list)
    labels: dict[str, int] = msgspec.field(default_factory=dict)


class Guarded(Plugin):
    config_spec = Guard


@pytest.fixture
def guard_plugin(monkeypatch):
    """The declared plugin discovered under the work-guard key with its
    distribution named like the shipped one: the definition surface is driven
    through discovery exactly like the real command."""
    monkeypatch.setattr(
        discovery,
        "plugins",
        lambda: {"work-guard": entry("work-guard", Guarded, "coco-work-guard", "0.1.0")},
    )


def test_explain_plugin_prints_the_definition(guard_plugin):
    """The definition surface answers "what does this section accept": header,
    section name, docstring re-indented, one FIELDS row per field with type,
    default and constraint text, and SET empty."""
    result = runner.invoke(app, ["explain", "work-guard"])

    assert result.exit_code == 0, result.output
    assert "work-guard  (coco-work-guard 0.1.0)" in result.output
    assert "section: work-guard" in result.output
    assert "  Keep a turn moving" in result.output, "the docstring prints re-indented"
    assert "\n\n  ``enabled`` turns" in result.output, "internal paragraph breaks survive"
    assert "FIELDS:" in result.output
    assert "<bool>" in result.output
    assert "default true" in result.output
    assert ">= 1" in result.output
    assert '"guard" | "off"' in result.output
    assert "str | CommandRule" in result.output, "a struct union member keeps its class name"
    assert "list<str>" in result.output
    assert "dict<str, int>" in result.output
    assert "SET:" in result.output
    assert "(none -- defaults apply)" in result.output


def test_explain_plugin_lists_the_set_values(guard_plugin, coco_home):
    """SET lists exactly the keys the operator's files set, in the struct's
    field order, strings verbatim and everything else as JSON."""
    (coco_home / "config.yaml").write_text("work-guard:\n  no_progress_nudge: 4\n  mode: off\n")

    result = runner.invoke(app, ["explain", "work-guard"])

    assert result.exit_code == 0, result.output
    assert "  no_progress_nudge: 4" in result.output
    assert "  mode: off" in result.output
    assert "(none -- defaults apply)" not in result.output
    assert "  enabled:" not in result.output, "keys nobody set stay out of SET"


def test_explain_plugin_ignores_the_profile_flag(guard_plugin):
    """`-p` answers the plan branch; the definition branch has no profile."""
    result = runner.invoke(app, ["explain", "-p", "default", "work-guard"])

    assert result.exit_code == 0, result.output
    assert "section: work-guard" in result.output


def test_explain_plugin_without_a_spec_says_passthrough(monkeypatch):
    """A plugin without a config_spec is the adoption path: explain says so and
    exits clean."""
    monkeypatch.setattr(discovery, "plugins", lambda: {"plain": entry("plain", Plugin)})

    result = runner.invoke(app, ["explain", "plain"])

    assert result.exit_code == 0
    assert (
        "plugin 'plain' declares no configuration; its [plain] section passes through verbatim"
        in result.output
    )


def test_explain_plugin_unknown_key_exits_two_naming_the_available_ones(guard_plugin):
    result = runner.invoke(app, ["explain", "ghost"])

    assert result.exit_code == 2
    assert "plugin 'ghost' was not discovered; available: work-guard" in result.output


def test_explain_plugin_prints_the_definition_before_the_error(coco_home, monkeypatch):
    """A bad section answers with the shape *and* the error: the definition
    prints first, then the validation failure styled like every other startup
    failure (red, stderr, exit 2)."""
    monkeypatch.setattr(discovery, "plugins", lambda: {"x": entry("x", Declared)})
    (coco_home / "config.yaml").write_text("x:\n  no_progress_nudge: 0\n")

    result = runner.invoke(app, ["explain", "x"])

    assert result.exit_code == 2
    assert "section: x" in result.output
    assert "plugin 'x' configuration failed validation" in result.output
    assert result.output.index("section: x") < result.output.index("configuration failed validation")


def test_explain_core_prints_the_core_definition(coco_home):
    result = runner.invoke(app, ["explain", "core"])

    assert result.exit_code == 0, result.output
    assert "section: core" in result.output
    assert "<str>" in result.output
    assert "PathsConfig" in result.output, "a nested section renders its class name"
    assert "(none -- defaults apply)" in result.output


def test_explain_core_lists_the_set_core_values(coco_home):
    """SET comes from the merged core section: the profile the layers merged
    in, and the paths fields the operator set."""
    (coco_home / "config.yaml").write_text("core:\n  profile: mine\n")

    result = runner.invoke(app, ["explain", "core"])

    assert result.exit_code == 0, result.output
    assert "  profile: mine" in result.output
    assert "  paths:" not in result.output, "fields left at their default stay out of SET"
    assert "(none -- defaults apply)" not in result.output


# --- SET labels: each value names the layer that set it ------------------------


def test_explain_labels_the_deepest_layer_per_set_key(guard_plugin, coco_home):
    """The labels follow the merge: a key set in all three layers names the
    ``profiles.<name>`` override, a key set in carried and global names the
    global layer, a key set in the profile file alone names it -- one label
    per key, and keys nobody set stay off SET."""
    (coco_home / "profiles").mkdir()
    (coco_home / "profiles" / "mine.yaml").write_text(
        "plugins: []\n"
        "work-guard:\n"
        "  no_progress_nudge: 1\n"
        "  mode: off\n"
        "  no_progress_stop: 5\n"
    )
    (coco_home / "config.yaml").write_text(
        "core:\n"
        "  profile: mine\n"
        "work-guard:\n"
        "  no_progress_nudge: 4\n"
        "  mode: guard\n"
        "profiles:\n"
        "  mine:\n"
        "    work-guard:\n"
        "      no_progress_nudge: 80\n"
    )

    result = runner.invoke(app, ["explain", "work-guard"])

    assert result.exit_code == 0, result.output
    assert "  no_progress_nudge: 80  (profiles:mine)" in result.output
    assert "  mode: guard  (config)" in result.output
    assert "  no_progress_stop: 5  (profile:mine)" in result.output
    assert "  enabled:" not in result.output, "keys nobody set stay off SET"


def test_explain_labels_a_carried_value_when_it_is_the_only_layer(guard_plugin, coco_home):
    """A profile file's section alone on the chain labels ``profile:<name>``."""
    (coco_home / "profiles").mkdir()
    (coco_home / "profiles" / "mine.yaml").write_text(
        "plugins: []\nwork-guard:\n  no_progress_nudge: 3\n"
    )
    (coco_home / "config.yaml").write_text("core:\n  profile: mine\n")

    result = runner.invoke(app, ["explain", "work-guard"])

    assert result.exit_code == 0, result.output
    assert "  no_progress_nudge: 3  (profile:mine)" in result.output
    assert "(none -- defaults apply)" not in result.output


def test_explain_labels_a_global_value_config_without_any_chain(guard_plugin, coco_home):
    """With no profile sections and no overrides the global layer is the whole
    chain, and the label names it."""
    (coco_home / "config.yaml").write_text("work-guard:\n  no_progress_nudge: 4\n")

    result = runner.invoke(app, ["explain", "work-guard"])

    assert result.exit_code == 0, result.output
    assert "  no_progress_nudge: 4  (config)" in result.output
    assert "  mode:" not in result.output


# --- the secret facade: values never sit on disk in plaintext -----------------


def test_secret_set_stores_encrypted_and_list_reports_it(coco_home):
    from coco.cli import secret_app

    result = CliRunner().invoke(secret_app, ["set", "openai_api_key", "--stdin"], input="sk-test\n")
    assert result.exit_code == 0, result.output
    assert "openai_api_key stored (encrypted)" in result.output

    raw = (coco_home / "credentials.yaml").read_text()
    assert "sk-test" not in raw, "the value must not sit on disk in plaintext"
    assert "enc:v1:" in raw

    listed = CliRunner().invoke(secret_app, ["list"])
    assert listed.exit_code == 0, listed.output
    assert "openai_api_key" in listed.output
    assert "enc" in listed.output


def test_secret_set_keeps_other_entries(coco_home):
    from coco.cli import secret_app

    (coco_home / "credentials.yaml").write_text("other: plain-value\n")
    result = CliRunner().invoke(secret_app, ["set", "openai_api_key", "--stdin"], input="sk\n")
    assert result.exit_code == 0, result.output

    raw = (coco_home / "credentials.yaml").read_text()
    assert "other: plain-value" in raw, "unrelated entries survive the rewrite"
    assert "enc:v1:" in raw


def test_store_encrypts_merges_and_keeps_the_file_owner_only(coco_home):
    """The one credential writer: the value lands encrypted, other entries
    survive the merged rewrite, and the file stays at 0600."""
    import stat

    from coco.core.credentials import store
    from coco.core.crypto import is_encrypted
    from coco.core.paths import credentials_file
    from coco.core.yaml import read_yaml

    (coco_home / "credentials.yaml").write_text("other: plain-value\n")

    store("openai_api_key", "sk-test")

    raw = (coco_home / "credentials.yaml").read_text()
    assert "sk-test" not in raw, "the value must not sit on disk in plaintext"
    assert "other: plain-value" in raw, "unrelated entries survive the rewrite"
    table = read_yaml(credentials_file(), what="credentials")
    assert is_encrypted(str(table["openai_api_key"]))
    if os.name != "nt":
        assert stat.S_IMODE(credentials_file().stat().st_mode) == 0o600


# --- command discovery: application commands attach via coco.commands --------


def test_attach_commands_discovers_and_registers(monkeypatch):
    """`_attach_commands` loads each coco.commands entry point and hands the
    typer app to its register function."""
    import typer
    from coco import cli as cli_module

    registered = []

    def fake_register(app):
        registered.append(app)

        async def noop() -> None:
            """A stand-in command."""

        app.command(name="fake")(noop)

    class EP:
        name = "fake-cmd"

        def load(self):
            return fake_register

    monkeypatch.setattr(cli_module, "entry_points", lambda group="": [EP()])

    app = typer.Typer()
    cli_module._attach_commands(app)

    assert registered == [app]
    assert "fake" in [c.name for c in app.registered_commands]


def test_a_broken_command_package_is_a_discovery_error(monkeypatch):
    import typer
    from coco import cli as cli_module
    from coco.api.errors import DiscoveryError

    class EP:
        name = "bad"

        def load(self):
            raise ImportError("boom")

    monkeypatch.setattr(cli_module, "entry_points", lambda group="": [EP()])

    with pytest.raises(DiscoveryError) as exc:
        cli_module._attach_commands(typer.Typer())

    assert "bad" in str(exc.value)
    assert "boom" in str(exc.value)
