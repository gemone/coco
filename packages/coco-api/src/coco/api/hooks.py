"""Extension-point markers.

A capability is "exactly one, pick which"; an extension point is "many
contributors, layered". Keeping the two apart is what lets ``[select]`` stay
validatable: capabilities are declared, extension points are accumulated.

The core ships the mechanism and no hooks. A layer that wants an extension point
declares a class of ``@hookspec`` methods and registers it through
``ctx.register_hookspecs``; contributors then register objects of ``@hookimpl``
methods through ``ctx.register_hooks``.

Every hook is synchronous. pluggy calls implementations and gathers results on
the synchronous path; a hookimpl returning an awaitable would hand the caller a
pile of coroutines. Discovery that must await finishes in ``setup`` and is
cached, leaving the hook to read that cache.
"""

import pluggy

#: The pluggy project name. The markers and the plugin manager must agree on
#: this string or nothing is ever recognised as a hook implementation.
PLUGGY_PROJECT = "coco"

hookspec = pluggy.HookspecMarker(PLUGGY_PROJECT)
hookimpl = pluggy.HookimplMarker(PLUGGY_PROJECT)
