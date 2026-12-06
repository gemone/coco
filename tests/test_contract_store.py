"""The storage contract: a plugin declares its slots, the core grants the directory.

The declarations are data on the class, read by the plan before any setup, and
everything here runs without a runtime.
"""

import pytest
from coco.api.context import Context
from coco.api.errors import ContractViolation
from coco.api.plugin import Plugin, StoreSlot

from conftest import Transport, real_ctx


def test_a_slot_defaults_to_the_state_home():
    """`kind` picks the home; the default is small local state."""
    assert StoreSlot("history").kind == "state"


def test_a_slot_is_frozen():
    """A slot is a declaration, not a mutable option: a frozen dataclass keeps
    a granted address from being rewritten after the fact."""
    slot = StoreSlot("history", "data")
    with pytest.raises(AttributeError):
        slot.kind = "state"  # pyright: ignore[reportAttributeAccessIssue]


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
    ctx = real_ctx(Transport)

    with ctx.installing("Transport"), pytest.raises(ContractViolation, match="declares none"):
        ctx.store("ghost")


def test_a_declared_slot_is_refused_until_the_homes_exist():
    """The grant is the core's, and the homes it grants into are not declared
    yet: the core serves no storage, so even a declared ask is refused."""
    class Storing(Plugin):
        stores = (StoreSlot("history"),)

    ctx = real_ctx(Storing)

    with ctx.installing("Storing"), pytest.raises(ContractViolation, match="no storage yet"):
        ctx.store("history")
