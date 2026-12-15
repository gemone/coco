"""The storage contract: a plugin declares its slots, the core grants the directory.

The declarations are data on the class, read by the plan before any setup, and
the grant is resolved per call from the environment and the config. Everything
here runs without a runtime.
"""

import pytest
from coco.api.config import AppConfig, CoreConfig, PathsConfig
from coco.api.context import Context
from coco.api.errors import ContractViolation
from coco.api.plugin import Plugin, StoreSlot
from coco.core import paths
from coco.core.yaml import write_yaml

from conftest import real_ctx

#: The levers that move the state home; a test that declares one through the
#: config must start with none of them set.
LEVERS = ("COCO_STATE_HOME", "COCO_DATA_HOME", "COCO_CONFIG_HOME")


class Storing(Plugin):
    """One state slot and one data slot: enough to tell the two homes apart."""

    stores = (StoreSlot("history"), StoreSlot("attachments", "data"))


def test_a_slot_defaults_to_the_state_home():
    """`kind` picks the home; the default is small local state."""
    assert StoreSlot("history").kind == "state"


def test_a_slot_is_frozen():
    """A slot is a declaration, not a mutable option: a frozen dataclass keeps
    a granted address from being rewritten after the fact."""
    slot = StoreSlot("history", "data")
    with pytest.raises(AttributeError):
        slot.kind = "state"  # pyright: ignore[reportAttributeAccessIssue]


@pytest.mark.parametrize(
    "name", ["", ".", "..", "a/b", "a\\b", "..cache", "a..b"], ids=repr
)
def test_a_slot_name_is_one_bare_directory_name(name: str):
    """The name is joined under the plugin's namespace as one path segment:
    an empty name, a separator or a dot segment would address the namespace
    itself or escape it, so the declaration is refused at construction."""
    with pytest.raises(ValueError, match="bare directory names"):
        StoreSlot(name)


def test_a_dotted_name_is_accepted():
    """A single dot inside a name is an ordinary character: ``cache.v2`` is
    one directory name, only the ``..`` run and the dot segments are
    refused."""
    assert StoreSlot("cache.v2").name == "cache.v2"


def test_the_base_plugin_declares_no_storage():
    """The default is no storage: the core does not hand a plugin directories
    it did not ask for."""
    assert Plugin.stores == ()


def test_a_plugin_declares_its_slots_on_the_class():
    class Storing(Plugin):
        stores = (StoreSlot("history"), StoreSlot("attachments", "data"))

    assert Storing.stores == (StoreSlot("history"), StoreSlot("attachments", "data"))


def test_the_store_door_is_on_the_protocol():
    """`ctx.store` is a Context door like `config`: declared on the protocol
    so the contract is checkable before the core's implementation lands."""
    assert callable(getattr(Context, "store", None))


def test_store_outside_setup_raises():
    """`store` is a setup-time door: outside setup there is no plugin the slot
    could belong to."""
    with pytest.raises(ContractViolation):
        real_ctx().store("history")


def test_an_undeclared_store_name_is_refused():
    """The core stores nothing a plugin did not register, so an ask for a name
    the plugin never declared names both sides of the mismatch."""
    ctx = real_ctx(Storing)

    with ctx.installing("Storing"), pytest.raises(ContractViolation, match="declares none"):
        ctx.store("ghost")


# --- the grant ----------------------------------------------------------------


def test_a_declared_slot_is_granted_under_the_state_home(tmp_path, monkeypatch):
    """The grant is ``<state home>/<plugin key>/<slot>/`` and the core creates
    it: a plugin never computes an address of its own."""
    monkeypatch.setenv("COCO_STATE_HOME", str(tmp_path))

    ctx = real_ctx(Storing)
    with ctx.installing("Storing"):
        granted = ctx.store("history")

    assert granted == tmp_path / "Storing" / "history"
    assert granted.is_dir()


def test_a_data_slot_lands_under_the_data_home(tmp_path, monkeypatch):
    """``kind`` picks the home: state slots under the state home, a ``data``
    slot under the data home, each under the plugin's own namespace."""
    monkeypatch.setenv("COCO_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.setenv("COCO_DATA_HOME", str(tmp_path / "data"))

    ctx = real_ctx(Storing)
    with ctx.installing("Storing"):
        assert ctx.store("history") == tmp_path / "state" / "Storing" / "history"
        assert ctx.store("attachments") == tmp_path / "data" / "Storing" / "attachments"
    assert (tmp_path / "data" / "Storing" / "attachments").is_dir()


def test_the_granting_homes_are_the_configured_ones(tmp_path, monkeypatch):
    """``core.paths`` declares the homes the grants build on, and
    ``ctx.state_home()`` answers the same resolution."""
    for var in LEVERS:
        monkeypatch.delenv(var, raising=False)
    declared = PathsConfig(state=str(tmp_path / "s"), data=str(tmp_path / "d"))

    ctx = real_ctx(Storing, config=AppConfig(core=CoreConfig(paths=declared)))
    with ctx.installing("Storing"):
        assert ctx.store("history") == tmp_path / "s" / "Storing" / "history"
        assert ctx.store("attachments") == tmp_path / "d" / "Storing" / "attachments"
    assert ctx.state_home() == tmp_path / "s"


def test_the_environment_outranks_a_configured_home(tmp_path, monkeypatch):
    """``COCO_STATE_HOME`` is the outermost lever: a container pins the tree
    even when the config it reads names another home."""
    monkeypatch.delenv("COCO_CONFIG_HOME", raising=False)
    monkeypatch.setenv("COCO_STATE_HOME", str(tmp_path / "env"))
    declared = PathsConfig(state=str(tmp_path / "configured"))

    ctx = real_ctx(Storing, config=AppConfig(core=CoreConfig(paths=declared)))
    with ctx.installing("Storing"):
        assert ctx.store("history") == tmp_path / "env" / "Storing" / "history"


def test_a_tilde_in_a_configured_home_expands(tmp_path, monkeypatch):
    for var in LEVERS:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))

    ctx = real_ctx(Storing, config=AppConfig(core=CoreConfig(paths=PathsConfig(state="~/state"))))
    with ctx.installing("Storing"):
        assert ctx.store("history") == tmp_path / "state" / "Storing" / "history"


def test_a_reload_that_moves_the_home_moves_the_next_grant(coco_home, monkeypatch):
    """The homes are resolved per call from the current config: a reload that
    rewrites ``core.paths`` redirects the next grant, with nothing cached.
    Under the fixture's ``COCO_CONFIG_HOME`` the state first colocates beside
    the configuration; once the config names a home, that is where it goes."""
    monkeypatch.delenv("COCO_STATE_HOME", raising=False)
    ctx = real_ctx(Storing)
    with ctx.installing("Storing"):
        assert ctx.store("history") == coco_home / "Storing" / "history", "colocated first"

    for name in ("first", "second"):
        write_yaml(coco_home / "config.yaml", {"core": {"paths": {"state": str(coco_home / name)}}})
        ctx.reload()
        with ctx.installing("Storing"):
            assert ctx.store("history") == coco_home / name / "Storing" / "history"


# --- the config home ----------------------------------------------------------


def test_the_config_home_door_is_on_the_protocol():
    """`ctx.config_home` is a Context door like `state_home`: declared on the
    protocol so the contract is checkable before the core's implementation
    lands."""
    assert callable(getattr(Context, "config_home", None))


def test_the_config_home_is_the_root_the_core_reads_its_own_config_from(coco_home):
    """Under the fixture's ``COCO_CONFIG_HOME`` the door answers that root --
    the same resolution the core's own ``config.yaml`` is found through, so a
    plugin's deployed files sit beside the core's."""
    ctx = real_ctx(Storing)

    assert ctx.config_home() == coco_home
    assert ctx.config_home() == paths.config_home() == paths.config_file().parent


def test_the_config_home_ranks_environment_then_platform(tmp_path, monkeypatch):
    """Two tiers, first match wins: ``COCO_CONFIG_HOME``, then the platform's
    directory. ``core.paths`` has no say -- it declares the state and data
    homes, and the file that would declare a config home is the one found
    through it -- so a declared state home moves that door alone, and a
    ``COCO_CONFIG_HOME`` set after construction moves the next call's answer."""
    for var in LEVERS:
        monkeypatch.delenv(var, raising=False)
    declared = PathsConfig(state=str(tmp_path / "s"), data=str(tmp_path / "d"))
    ctx = real_ctx(Storing, config=AppConfig(core=CoreConfig(paths=declared)))

    assert ctx.config_home() == paths.config_home(), "the platform's directory"
    assert ctx.state_home() == tmp_path / "s", "while the state home follows the config"

    monkeypatch.setenv("COCO_CONFIG_HOME", str(tmp_path / "env"))
    assert ctx.config_home() == tmp_path / "env", "the environment wins, read per call"
