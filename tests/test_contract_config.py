"""The configuration contract: sections are declared structs.

The struct is the definition, the plan-time conversion is the only door a
declared plugin reads its section through, and the core's own sections are the
first adopters of the same base class. Everything here runs without a runtime.
"""

import msgspec
import pytest
from coco.api.config import AppConfig, CoreConfig, JournalConfig, Section
from coco.api.plugin import Plugin


def test_a_section_refuses_unknown_keys():
    """`Section` pins the struct options, and a subclass inherits them: a typo
    in a section is a configuration error naming the field, never a key the
    conversion silently ignores."""
    class Local(Section, frozen=True):
        keep: int = 3

    with pytest.raises(msgspec.ValidationError):
        msgspec.convert({"keep": 1, "typo": 2}, Local)


def test_a_section_is_frozen():
    """`Section` is frozen; the declaration restates it for the type checker --
    its dataclass rule does not see msgspec's inherited options -- and the
    instance is immutable either way."""
    class Local(Section, frozen=True):
        keep: int = 3

    with pytest.raises(AttributeError):
        Local().keep = 5  # pyright: ignore[reportAttributeAccessIssue]


def test_the_core_sections_ride_the_same_base():
    """The core's own sections are the first adopters: same base class, same
    unknown-key refusal, same freezing."""
    for cls in (JournalConfig, CoreConfig, AppConfig):
        assert issubclass(cls, Section)

    with pytest.raises(msgspec.ValidationError):
        msgspec.convert({"enabled": True, "typo": 1}, JournalConfig)


def test_config_spec_declares_the_section_on_the_class():
    """`config_spec` sits on the class beside `provides`, so the plan can read
    the declaration before any setup runs; the base class stays undeclared."""
    class Mine(Plugin):
        config_spec = JournalConfig

    assert Mine.config_spec is JournalConfig
    assert Plugin.config_spec is None, "the default stays undeclared"


def test_exclusive_profiles_declares_the_binding_on_the_class():
    """`exclusive_profiles` sits on the class like `provides`: empty by default,
    so a plugin installs wherever a profile lists it, and a subclass binds
    itself to the profiles it names."""
    class CodeOnly(Plugin):
        exclusive_profiles = ("code",)

    assert Plugin.exclusive_profiles == (), "the default binds to no profile"
    assert CodeOnly.exclusive_profiles == ("code",)
    assert CodeOnly().exclusive_profiles == ("code",), "the attribute reads off the class"
