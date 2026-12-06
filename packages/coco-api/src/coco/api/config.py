"""Configuration model.

Layered config, low to high: built-in defaults, the user's file, then the
project's. Sections merge field by field — a key present in a higher layer wins,
and keys the higher layer omits survive. A plugin's table has two more layers
around those: the section a profile file carries sits below the user's file, and
the ``profiles.<name>`` overrides sit above everything, for that profile alone.
The result is frozen as one snapshot, though the mapping fields in it are
ordinary dicts.
"""

from typing import Any

import msgspec

#: The config is a read-only snapshot once merged, and freezing is also what
#: lets nested structs be used as defaults without a default_factory.
class Section(msgspec.Struct, forbid_unknown_fields=True, kw_only=True, frozen=True):
    """A plugin's configuration section, declared as a struct.

    The struct is the definition: field names are the section's keys, the
    annotations are the types and constraints (``Annotated[int, msgspec.Meta(ge=1)]``,
    ``Literal[...]``, nested structs, ``str | SomeStruct`` for two-shaped entries),
    the defaults are the effective values, and the docstring is the description
    ``coco explain <plugin>`` prints. Unknown keys are refused, so a typo in a
    section is a configuration error naming the field, never a silently ignored key.
    Values convert with ``strict=False``: an int lands in a float field and a numeric
    string lands in an int field, as the core's own sections do; a bool never stands
    in for a number.

    A declaration restates ``frozen=True`` -- the type checkers' dataclass rule
    does not see msgspec's inherited options -- and the instance is frozen
    either way, at the base and at every subclass.
    """


class JournalConfig(Section, frozen=True):
    """The core events journal: machine-global, off by default.

    ``enabled`` turns the journal on; ``path`` names the file, empty meaning
    the state home's ``events.jsonl``. A workspace config can still set the
    section, but the default path keeps the record machine-global.
    """

    enabled: bool = False
    path: str = ""


class PathsConfig(Section, frozen=True):
    """Where plugins' local state and bulk data live.

    ``state`` and ``data`` are the two homes the core grants storage slots
    into (``<home>/<plugin key>/<slot>/``, see ``Context.store``). Empty --
    the default -- means the platform's own directory; ``~`` expands. The
    environment variables ``COCO_STATE_HOME`` and ``COCO_DATA_HOME`` win over
    both, so a test or a container can relocate the tree without touching
    the configuration it reads.
    """

    state: str = ""
    data: str = ""


class CoreConfig(Section, frozen=True):
    profile: str = "default"
    journal: JournalConfig = JournalConfig()
    paths: PathsConfig = PathsConfig()
    #: Extra profile directories, relative to the config home or absolute,
    #: ``~`` expanded. Searched after the user's own ``profiles/`` directory
    #: and before the bundled package, so a user profile still shadows one an
    #: extra directory ships; an earlier entry shadows a later one. A directory
    #: that does not exist is skipped.
    profile_paths: list[str] = []


class AppConfig(Section, frozen=True):
    core: CoreConfig = CoreConfig()
    #: Capability name -> implementation name. The capability name is the
    #: protocol's class name, as declared by whatever layer defines that
    #: protocol. The core does not know which names exist until it has seen
    #: which plugins provide them.
    select: dict[str, str] = {}
    #: Profile name -> the plugin sections that profile alone reads on top of
    #: the global ones. Applied only when that profile is assembled; a key
    #: naming a plugin the profile does not install, or a name that is not a
    #: registered profile, fails at planning rather than never applying.
    profiles: dict[str, dict[str, Any]] = {}
    #: Sections the core does not recognize, kept verbatim for plugins to read.
    #: Unknown keys inside a *known* section are still a hard error; unknown
    #: top-level sections are how a plugin gets its own configuration without
    #: the core knowing anything about it. A misspelled capability name in
    #: ``select`` is valid here -- the config layer cannot know which
    #: capabilities exist -- and fails at resolution instead.
    plugin_config: dict[str, dict[str, Any]] = {}
