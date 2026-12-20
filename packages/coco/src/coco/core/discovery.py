"""Plugin discovery via entry points.

Built-in and third-party plugins take the same path; there is no privileged
channel. Profiles are data files, not entry points — see ``core.registry``.
"""

from importlib.metadata import entry_points

from coco.api.assembly import PluginSource
from coco.api.errors import DiscoveryError
from coco.api.plugin import Plugin

PLUGIN_GROUP = "coco.plugins"

#: Backward-compatible name for the core's discovered-plugin record.  New
#: code uses :class:`PluginSource`; external hosts can construct the same
#: record with a factory.
Discovered = PluginSource


def plugins() -> dict[str, PluginSource]:
    """Return ``{entry point key: PluginSource}``. The key doubles as identity."""
    found: dict[str, PluginSource] = {}
    for ep in entry_points(group=PLUGIN_GROUP):
        try:
            cls = ep.load()
        except Exception as exc:  # an import-time failure must name the entry point
            raise DiscoveryError(f"entry point {ep.name!r} failed to load: {exc!r}") from exc
        if not (isinstance(cls, type) and issubclass(cls, Plugin)):
            raise DiscoveryError(f"entry point {ep.name!r} resolves to {cls!r}, not a Plugin")
        dist = ep.dist
        if ep.name in found:
            raise DiscoveryError(
                f"two distributions register the plugin name {ep.name!r}: "
                f"{found[ep.name].dist!r} and {(dist.name if dist else '?')!r}"
            )
        found[ep.name] = PluginSource(
            key=ep.name,
            cls=cls,
            dist=dist.name if dist else "?",
            version=dist.version if dist else "?",
        )
    return found
